import sys
sys.path.append("..")
sys.path.append('./')
import os
import csv
import math
import glob
import re
import argparse
import gc
import numpy as np
import torch
import torch.utils.data
import lib.loadData
from lib.loadData import *
from lib.utils import acc
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import fcluster
import fastcluster


def _as_bool(x):
    if isinstance(x, bool):
        return x
    if x is None:
        return False
    return str(x).strip().lower() in ["1", "true", "t", "yes", "y"]


ENSEMBLE_EVAL_MAX_SAMPLES = 100000


def _subset_array_rows(arr, idx):
    if arr is None or idx is None:
        return arr
    return arr[idx]


def _subset_tensor_rows(tensor, idx):
    if tensor is None or idx is None:
        return tensor
    idx_t = torch.as_tensor(idx, device=tensor.device, dtype=torch.long)
    return tensor.index_select(0, idx_t)


def _choose_ensemble_eval_indices(n_rows, split_name, max_samples=ENSEMBLE_EVAL_MAX_SAMPLES, seed=0):
    if n_rows is None or n_rows <= max_samples:
        return None
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(n_rows, size=max_samples, replace=False))
    print(f"[Expert-Ensemble] {split_name} size={n_rows} > {max_samples}; sampling a fixed subset of {max_samples} instances for co-association clustering.")
    return idx



def _format_level(value):
    return format(float(value), '.15g')


def _parse_multi_expert_spec(spec_str):
    if spec_str is None:
        return None
    s = str(spec_str).strip()
    if s == '' or s.lower() in ['none', 'null']:
        return None
    if (s.startswith('(') and s.endswith(')')) or (s.startswith('[') and s.endswith(']')):
        s = s[1:-1].strip()
    parts = [p.strip() for p in s.replace(';', ',').split(',') if p.strip() != '']
    if len(parts) != 3:
        raise ValueError(f"Invalid --multi_expert_spec: {spec_str}. Expected something like '(3,0.01,0.0001)'.")
    n_experts = int(parts[0])
    high_expert_lv = float(parts[1])
    low_expert_lv = float(parts[2])
    if n_experts < 2:
        raise ValueError(f'Multi-expert setting requires at least 2 experts, got {n_experts}')
    return {'n_experts': n_experts, 'high_expert_lv': high_expert_lv, 'low_expert_lv': low_expert_lv}


def _build_expert_tag_single(expert_lv):
    return f"lv{_format_level(expert_lv)}"


def _build_expert_tag_multi(multi_cfg):
    return f"multi_{multi_cfg['n_experts']}_{_format_level(multi_cfg['high_expert_lv'])}_{_format_level(multi_cfg['low_expert_lv'])}"


def _build_expert_tag(args):
    multi_cfg = _parse_multi_expert_spec(args.multi_expert_spec)
    if multi_cfg is None:
        return _build_expert_tag_single(args.expert_lv)
    return _build_expert_tag_multi(multi_cfg)


def _build_alpha_tune_expert_tag(args):
    multi_cfg = _parse_multi_expert_spec(args.multi_expert_spec)
    if multi_cfg is None:
        return _build_expert_tag_single(args.expert_lv)
    return f"multi_{_format_level(multi_cfg['high_expert_lv'])}_{_format_level(multi_cfg['low_expert_lv'])}"

def _normalize_alpha_lookup_expert_tag(tag):
    if tag is None:
        return None
    s = str(tag)
    if not s.startswith("multi_"):
        return s
    parts = s.split("_")
    if len(parts) == 4:
        return f"multi_{parts[2]}_{parts[3]}"
    return s



def _alpha_to_tag(alpha):
    return f"{float(alpha):g}".replace('.', 'p')


def _resolve_sdae_pretrain_path(args, finetune_mode: bool) -> str:
    root = f"./pretrained_sdae_models/D{args.dim}/finetune" if finetune_mode else f"./pretrained_sdae_models/D{args.dim}"
    return f"{root}/{args.dataset}_aeweights.pt"


def _read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, 'r', newline='') as f:
        return list(csv.DictReader(f))


def _append_csv_row(path, header, row_dict):
    file_exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def _get_best_alpha(path, lookup_key):
    rows = _read_csv_rows(path)
    matched = []
    for r in rows:
        ok = True
        for k, v in lookup_key.items():
            if k == 'expert_tag':
                if _normalize_alpha_lookup_expert_tag(r.get(k, '')) != _normalize_alpha_lookup_expert_tag(v):
                    ok = False
                    break
            elif str(r.get(k, '')) != str(v):
                ok = False
                break
        if ok:
            matched.append(r)
    if len(matched) == 0:
        raise FileNotFoundError(f'No alpha finetune records matched key={lookup_key} in {path}')
    stats = {}
    for r in matched:
        alpha = float(r['alpha'])
        stats.setdefault(alpha, []).append(float(r['val_acc']))
    mean_map = {a: float(np.mean(v)) for a, v in stats.items()}
    best_alpha = sorted(mean_map.items(), key=lambda x: (-x[1], x[0]))[0][0]
    return best_alpha, mean_map[best_alpha], mean_map


def _labels_to_coassoc(labels_list):
    E = len(labels_list)
    N = labels_list[0].shape[0]
    S = np.zeros((N, N), dtype=np.float32)
    for lab in labels_list:
        S += (lab[:, None] == lab[None, :]).astype(np.float32)
    S /= float(E)
    np.fill_diagonal(S, 1.0)
    return S


def _hier_from_coassoc(S, n_clusters):
    D = 1.0 - S
    np.fill_diagonal(D, 0.0)
    Z = fastcluster.linkage(squareform(D, checks=False), method='average')
    return fcluster(Z, t=n_clusters, criterion='maxclust') - 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='baseline: C-IDEC (soft only)')
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--dataset', type=str, default='mnist')
    parser.add_argument('--consRule', type=str, default='soft', choices=['soft'])
    parser.add_argument('--consIndex', type=int, default=1)
    parser.add_argument('--tol', type=float, default=0.001)
    parser.add_argument('--use_pretrain', type=str, default='True')
    parser.add_argument('--use_kmeans', type=str, default='True')
    parser.add_argument('--clustering_loss_weight', type=float, default=1.0)
    parser.add_argument('--dim', type=int, default=10)
    parser.add_argument('--expName', type=str, default='anchor_issues')
    parser.add_argument('--expert_lv', type=float, default=1.0)
    parser.add_argument('--multi_expert_spec', type=str, default=None)
    parser.add_argument("--use_ensemble", type=str, default="True", help="Whether to use expert ensemble in multi-expert runs. Default True.")

    parser.add_argument('--mexp_alpha', type=float, default=None)
    parser.add_argument('--finetune_alpha', type=float, default=None)
    args = parser.parse_args()
    finetune_mode = (args.finetune_alpha is not None)

    from model.model_CIDEC_soft import CIDEC
    expert_tag = _build_expert_tag(args)
    alpha_tune_expert_tag = _build_alpha_tune_expert_tag(args)
    print(f'Using soft constraint mode with expert_tag: {expert_tag}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset_name = args.dataset
    sub_pattern = re.compile(r'^(?P<base>\w+)_sub_(?P<n_class>\d+)$')
    match = sub_pattern.match(dataset_name)
    if match:
        base_dataset = match.group('base')
        n_class = int(match.group('n_class'))
        load_function_name = f'load_{base_dataset}_sub'
        if not hasattr(lib.loadData, load_function_name):
            raise ValueError(f"Dataset loader for '{load_function_name}' not found.")
        load_function = getattr(lib.loadData, load_function_name)
        if finetune_mode:
            X, y, raw_test_X, raw_test_y, val_X, val_y = load_function(n_class, split_val=True)
            test_X, test_y = val_X, val_y
        else:
            X, y, test_X, test_y = load_function(n_class)
    else:
        load_function_name = f'load_{dataset_name}'
        if not hasattr(lib.loadData, load_function_name):
            raise ValueError(f"Dataset loader for '{dataset_name}' not found.")
        load_function = getattr(lib.loadData, load_function_name)
        if finetune_mode:
            X, y, raw_test_X, raw_test_y, val_X, val_y = load_function(split_val=True)
            test_X, test_y = val_X, val_y
        else:
            X, y, test_X, test_y, *_ = load_function()

    X, test_X = [t.float().to(device) for t in (X, test_X)]
    y, test_y = [t.to(device) for t in (y, test_y)]
    input_dim = int(np.prod(X.shape[1:]))
    n_clusters = len(np.unique(y.cpu().numpy()))
    z_dim = args.dim

    def _build_cidec_model():
        m = CIDEC(input_dim=input_dim, z_dim=z_dim, n_clusters=n_clusters,
                  encodeLayer=[500, 500, 2000], decodeLayer=[2000, 500, 500], activation='relu', dropout=0)
        return m

    model = _build_cidec_model()
    print(model)
    use_pretrain_flag = False
    pretrain_path = None
    if args.use_pretrain == 'True':
        pretrain_path = _resolve_sdae_pretrain_path(args, finetune_mode)
        model.load_model(pretrain_path)
        use_pretrain_flag = True

    lab_root = f"./exp_{args.expName}/lab_CIDEC_Pretrain" if use_pretrain_flag else f"./exp_{args.expName}/lab_CIDEC_noPretrain"
    lab_result_path = f"{lab_root}/{args.dataset}/{args.consRule}/{expert_tag}"
    os.makedirs(lab_result_path, exist_ok=True)
    record_log_dir = os.path.join(lab_result_path, f"log_{args.dataset}_{args.consRule}_{args.consIndex}.csv")

    if args.expName == 'tSNE':
        record_feature_path = lab_result_path
        prefix = f"feature_{args.dataset}_{args.consRule}_{args.consIndex}"
        pattern = os.path.join(record_feature_path, prefix + '*.pt')
        matching_files = glob.glob(pattern)
        if not matching_files:
            new_file_name = prefix + '_00.pt'
        else:
            max_num = -1
            for file_path in matching_files:
                base_name = os.path.basename(file_path)
                parts = base_name.split('_')
                if len(parts) >= 5 and parts[-1].endswith('.pt'):
                    num_part = parts[-1][:-3]
                    try:
                        num = int(num_part)
                        if num > max_num:
                            max_num = num
                    except ValueError:
                        continue
            new_file_name = prefix + f'_{max_num + 1:02d}.pt'
        record_feature_dir = os.path.join(record_feature_path, new_file_name)
    else:
        record_feature_dir = None

    cons_path = f'{lab_root}/savedCons/{args.dataset}_{args.consRule}/{expert_tag}'
    constraints_file = f'{cons_path}/constraints_{args.consIndex}.npz'
    if not os.path.exists(constraints_file):
        hint_cmd = f"python tool_createCons.py --dataset {args.dataset} --consRule soft --set train --expName {args.expName}"
        multi_cfg = _parse_multi_expert_spec(args.multi_expert_spec)
        if multi_cfg is None:
            hint_cmd += f' --expert_lv "{_format_level(args.expert_lv)}"'
        else:
            hint_cmd += f' --multi_expert_spec "({multi_cfg["n_experts"]},{_format_level(multi_cfg["high_expert_lv"])},{_format_level(multi_cfg["low_expert_lv"])})" --save_expert_id "True"'
        raise FileNotFoundError(
            'Soft constraint file not found: ' + str(constraints_file) + '\n'
            + 'Please generate soft constraints first using:\n' + hint_cmd
        )

    constraints = np.load(constraints_file, allow_pickle=True)
    soft_constraints = constraints['soft_constraints']
    cons_ind1 = soft_constraints['ind1']
    cons_ind2 = soft_constraints['ind2']
    cons_y_soft = soft_constraints['y_soft']
    cons_expert_id = soft_constraints['expert_id'] if 'expert_id' in soft_constraints.dtype.names else None

    cons_indices = np.arange(len(cons_ind1))
    np.random.shuffle(cons_indices)
    cons_ind1 = cons_ind1[cons_indices]
    cons_ind2 = cons_ind2[cons_indices]
    cons_y_soft = cons_y_soft[cons_indices]
    if cons_expert_id is not None:
        cons_expert_id = cons_expert_id[cons_indices]

    print(f'Loaded {len(cons_ind1)} soft constraints from {constraints_file}')
    print(f'Soft constraint value range: [{cons_y_soft.min():.4f}, {cons_y_soft.max():.4f}]')
    if cons_expert_id is not None:
        uniq_ids, uniq_cnt = np.unique(cons_expert_id, return_counts=True)
        print(f'Expert_id distribution: {list(zip(uniq_ids.tolist(), uniq_cnt.tolist()))}')
    ensemble_enabled_flag = _as_bool(args.use_ensemble)
    detected_multi_expert = (cons_expert_id is not None) and (len(np.unique(cons_expert_id)) > 1)
    use_expert_ensemble = detected_multi_expert and ensemble_enabled_flag
    if detected_multi_expert and (not ensemble_enabled_flag):
        print('[Expert-Ensemble] Disabled via --use_ensemble False; training a single model on all constraints.')
    if (not use_expert_ensemble) and (args.mexp_alpha is not None):
        print('[Expert-Ensemble] Ignoring --mexp_alpha because ensemble is disabled or unavailable.')

    finetune_file = './exp_finetune/finetune_CIDEC_alpha.csv'
    finetune_header = ['expName', 'dataset', 'expert_tag', 'use_pretrain', 'alpha', 'val_acc']
    effective_mexp_alpha = None if args.mexp_alpha is None else float(args.mexp_alpha)
    if use_expert_ensemble:
        print(f"[Alpha-Key] Sharing alpha across expert counts using expert_tag={alpha_tune_expert_tag}")

    if finetune_mode:
        if not use_expert_ensemble:
            raise ValueError('--finetune_alpha is only valid for soft multi-expert runs.')
        effective_mexp_alpha = float(args.finetune_alpha)
        print(f'[Alpha-Finetune] Trial alpha={effective_mexp_alpha:g}')
    elif use_expert_ensemble:
        if effective_mexp_alpha is None:
            lookup_key = {
                'dataset': args.dataset,
                'expert_tag': alpha_tune_expert_tag,
                'use_pretrain': str(int(use_pretrain_flag)),
            }
            effective_mexp_alpha, best_mean, mean_map = _get_best_alpha(finetune_file, lookup_key)
            print(f'[Alpha-AutoSelect] Loaded best alpha={effective_mexp_alpha:g} from {finetune_file} (mean val_acc={best_mean:.5f})')
            print(f'[Alpha-AutoSelect] Candidate means: {mean_map}')
        else:
            print(f'[Alpha-Override] Using explicitly provided alpha={effective_mexp_alpha:g}')


    ensemble_train_idx = ensemble_test_idx = None
    y_ens_train_np = test_y_ens_np = None
    if use_expert_ensemble:
        y_ens_train_np = y.data.cpu().numpy() if hasattr(y, 'cpu') else np.asarray(y)
        ensemble_train_idx = _choose_ensemble_eval_indices(len(y_ens_train_np), 'train', seed=0)
        y_ens_train_np = _subset_array_rows(y_ens_train_np, ensemble_train_idx)
        if test_X is not None and test_y is not None:
            test_y_ens_np = test_y.data.cpu().numpy() if hasattr(test_y, 'cpu') else np.asarray(test_y)
            ensemble_test_idx = _choose_ensemble_eval_indices(len(test_y_ens_np), 'test/val', seed=1)
            test_y_ens_np = _subset_array_rows(test_y_ens_np, ensemble_test_idx)

    def _predict_labels(model_obj, data_X):
        latent = model_obj.encodeBatch(data_X)
        q = model_obj.soft_assign(latent)
        pred = torch.argmax(q, dim=1).data.cpu().numpy()
        del latent, q
        return pred

    if not use_expert_ensemble:
        epoch, train_acc, test_acc, train_nmi, test_nmi, train_ari, test_ari = model.fit(
            record_log_dir=record_log_dir,
            cons_ind1=cons_ind1, cons_ind2=cons_ind2, cons_y_soft=cons_y_soft,
            val_cons_ind1=None, val_cons_ind2=None, val_cons_y_soft=None,
            X=X, y=y,
            test_X=test_X, test_y=test_y,
            lr=args.lr,
            batch_size=args.batch_size,
            num_epochs=args.epochs,
            tol=args.tol,
            use_kmeans=_as_bool(args.use_kmeans),
            clustering_loss_weight=args.clustering_loss_weight,
            record_feature_dir=record_feature_dir,
            cons_expert_id=None, target_expert_id=None, expert_alpha=0.1, reweight_mode=False,
        )
        final_mode = 'single'
        per_member_train_labels = None
        per_member_test_labels = None
    else:
        uniq_ids = np.sort(np.unique(cons_expert_id)).astype(int)
        E = len(uniq_ids)
        print(f'[Expert-Ensemble] Fixed per-expert down-weighting ensemble. Members=E={E}, alpha={effective_mexp_alpha:g}')
        per_member_train_labels = []
        per_member_test_labels = []
        member_epochs = []

        def _train_member(member_name, target_e):
            model_m = _build_cidec_model()
            if use_pretrain_flag and pretrain_path is not None:
                model_m.load_model(pretrain_path)
            log_m = os.path.join(lab_result_path, f'log_{args.dataset}_{args.consRule}_{args.consIndex}_{member_name}.csv')
            ep, *_ = model_m.fit(
                record_log_dir=log_m,
                cons_ind1=cons_ind1, cons_ind2=cons_ind2, cons_y_soft=cons_y_soft,
                val_cons_ind1=None, val_cons_ind2=None, val_cons_y_soft=None,
                X=X, y=y,
                test_X=None, test_y=None,
                lr=args.lr,
                batch_size=args.batch_size,
                num_epochs=args.epochs,
                tol=args.tol,
                use_kmeans=_as_bool(args.use_kmeans),
                clustering_loss_weight=args.clustering_loss_weight,
                record_feature_dir=None,
                cons_expert_id=cons_expert_id,
                target_expert_id=int(target_e),
                expert_alpha=float(effective_mexp_alpha),
                reweight_mode=True,
            )
            train_eval_X = _subset_tensor_rows(X, ensemble_train_idx)
            test_eval_X = _subset_tensor_rows(test_X, ensemble_test_idx)
            ytr = _predict_labels(model_m, train_eval_X)
            yte = _predict_labels(model_m, test_eval_X) if test_eval_X is not None else None
            del train_eval_X, test_eval_X
            del model_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return int(ep), ytr, yte

        for e in uniq_ids:
            member_name = f'expert{int(e)}_alpha'
            print(f'[Expert-Ensemble] Member {member_name}: ALL constraints (#cons={len(cons_ind1)}), keep expert_id={int(e)} at 1.0 and down-weight others to alpha={effective_mexp_alpha:g}')
            ep, ytr, yte = _train_member(member_name, e)
            member_epochs.append(ep)
            per_member_train_labels.append(ytr)
            if yte is not None:
                per_member_test_labels.append(yte)
            del ytr, yte

        epoch = int(np.max(member_epochs)) if len(member_epochs) > 0 else int(args.epochs)
        final_mode = 'coassoc'

    if final_mode == 'coassoc':
        y_pred_train_ens = _hier_from_coassoc(_labels_to_coassoc(per_member_train_labels), n_clusters)
        train_acc = acc(y_ens_train_np, y_pred_train_ens)
        train_nmi = normalized_mutual_info_score(y_ens_train_np, y_pred_train_ens)
        train_ari = adjusted_rand_score(y_ens_train_np, y_pred_train_ens)
        if (test_X is not None) and (test_y is not None) and (len(per_member_test_labels) == len(per_member_train_labels)):
            y_pred_test_ens = _hier_from_coassoc(_labels_to_coassoc(per_member_test_labels), n_clusters)
            test_acc = acc(test_y_ens_np, y_pred_test_ens)
            test_nmi = normalized_mutual_info_score(test_y_ens_np, y_pred_test_ens)
            test_ari = adjusted_rand_score(test_y_ens_np, y_pred_test_ens)
        else:
            test_acc, test_nmi, test_ari = 0, 0, 0

    if finetune_mode:
        finetune_row = {
            'expName': args.expName,
            'dataset': args.dataset,
            'expert_tag': expert_tag,
            'use_pretrain': str(int(use_pretrain_flag)),
            'alpha': f'{float(effective_mexp_alpha):g}',
            'val_acc': f'{float(test_acc):.10f}',
        }
        _append_csv_row(finetune_file, finetune_header, finetune_row)
        print(f'[Alpha-Finetune] Recorded val_acc={float(test_acc):.5f} for alpha={effective_mexp_alpha:g} -> {finetune_file}')
        sys.exit(0)

    suffix = expert_tag + (f'_A{_alpha_to_tag(effective_mexp_alpha)}' if use_expert_ensemble else '')
    if use_pretrain_flag:
        result_dir = os.path.join(lab_result_path, f'result_CIDEC_Pretrain_{args.dataset}_{args.consRule}_{expert_tag}.csv')
    else:
        result_dir = os.path.join(lab_result_path, f'result_CIDEC_noPretrain_{args.dataset}_{args.consRule}_{expert_tag}.csv')

    if not os.path.exists(result_dir):
        with open(result_dir, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['lr', 'batch_size', 'dataset', 'consRule', 'consIndex', 'expert_tag', 'epochs',
                             'train_acc', 'test_acc', 'train_nmi', 'test_nmi', 'train_ari', 'test_ari',
                             'clustering_loss_weight'])
    with open(result_dir, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([args.lr, args.batch_size, args.dataset, args.consRule, args.consIndex, suffix,
                         epoch, train_acc, test_acc, train_nmi, test_nmi, train_ari, test_ari,
                         args.clustering_loss_weight])
