import sys
sys.path.append("..")
sys.path.append('./')
import os
import csv
import torch.utils.data
import torch
import numpy as np
import argparse
import gc
import lib.loadData
from lib.loadData import *
import re
import glob
import time

from sklearn.cluster import KMeans
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import adjusted_rand_score
from lib.utils import acc
import fastcluster
from scipy.cluster.hierarchy import fcluster
from scipy.spatial.distance import squareform



# ============================ Helpers ============================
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
        raise ValueError(
            f"Invalid --multi_expert_spec: {spec_str}. Expected something like '(3,0.01,0.0001)'."
        )
    n_experts = int(parts[0])
    high_expert_lv = float(parts[1])
    low_expert_lv = float(parts[2])
    if n_experts < 2:
        raise ValueError(f'Multi-expert setting requires at least 2 experts, got {n_experts}')
    return {
        'n_experts': n_experts,
        'high_expert_lv': high_expert_lv,
        'low_expert_lv': low_expert_lv,
    }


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



def _resolve_sphere_pretrain_path(args, finetune_mode: bool) -> str:
    root = f"./pretrained_sphere_models/D{args.dim}/finetune" if finetune_mode else f"./pretrained_sphere_models/D{args.dim}"
    return f"{root}/{args.dataset}_aeweights.pt"
# ======================================================================


def _labels_to_coassoc(labels_list):
    M = len(labels_list)
    if M == 0:
        raise ValueError("Empty labels_list for co-association.")
    N = labels_list[0].shape[0]
    co = np.zeros((N, N), dtype=np.float32)
    for lab in labels_list:
        if lab.shape[0] != N:
            raise ValueError("Member label length mismatch in co-association.")
        for c in np.unique(lab):
            idxs = np.where(lab == c)[0]
            if idxs.size <= 1:
                continue
            co[np.ix_(idxs, idxs)] += 1.0
    co /= float(M)
    np.fill_diagonal(co, 1.0)
    return co


def _hier_from_coassoc(co_mat, K):
    dist = 1.0 - co_mat
    dist = (dist + dist.T) / 2.0
    np.fill_diagonal(dist, 0.0)
    dist_condensed = squareform(dist, checks=False)
    Z = fastcluster.linkage(dist_condensed, method='average')
    labels = fcluster(Z, t=K, criterion='maxclust') - 1
    return labels.astype(np.int32)


def _alpha_to_tag(alpha):
    return str(alpha).replace('.', 'p')


def _ensure_finetune_file(finetune_file, header):
    os.makedirs(os.path.dirname(finetune_file), exist_ok=True)
    if not os.path.exists(finetune_file):
        with open(finetune_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(header)
        return
    with open(finetune_file, 'r', newline='') as csvfile:
        reader = csv.reader(csvfile)
        existing_header = next(reader, [])
    if list(existing_header) != list(header):
        backup_path = finetune_file + f'.bak_{time.strftime("%Y%m%d-%H%M%S")}'
        os.replace(finetune_file, backup_path)
        print(f'[Alpha-Finetune] Existing finetune file header mismatch. Backed up old file to: {backup_path}')
        with open(finetune_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(header)

def _append_finetune_record(finetune_file, header, row_dict):
    _ensure_finetune_file(finetune_file, header)
    with open(finetune_file, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=header)
        writer.writerow(row_dict)


def _get_best_alpha(finetune_file, lookup_key):
    if not os.path.exists(finetune_file):
        raise FileNotFoundError(
            f"Finetune file not found: {finetune_file}. Please run the alpha finetuning stage first."
        )

    groups = {}
    with open(finetune_file, 'r', newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            ok = True
            for k, v in lookup_key.items():
                if k == 'expert_tag':
                    if _normalize_alpha_lookup_expert_tag(row.get(k, '')) != _normalize_alpha_lookup_expert_tag(v):
                        ok = False
                        break
                elif str(row.get(k, '')) != str(v):
                    ok = False
                    break
            if not ok:
                continue
            a = float(row['alpha'])
            groups.setdefault(a, []).append(float(row['val_acc']))

    if len(groups) == 0:
        raise ValueError(
            f"No finetune records matched lookup key: {lookup_key}. Please run the alpha finetuning stage first."
        )

    best_alpha = None
    best_mean = float('-inf')
    mean_map = {}
    for a in sorted(groups.keys()):
        m = float(np.mean(groups[a]))
        mean_map[a] = m
        if (m > best_mean + 1e-12) or (abs(m - best_mean) <= 1e-12 and (best_alpha is None or a < best_alpha)):
            best_alpha = a
            best_mean = m
    return best_alpha, best_mean, mean_map




def _baseline_name(weighted: int) -> str:
    return "WPP" if int(weighted) == 1 else "PP"


def _runner_model_version(weighted: int, use_pretrain_flag: bool) -> str:
    prefix = "Weighted_Prob_Kmeans" if int(weighted) == 1 else "Prob_Kmeans"
    suffix = "Pretrain" if use_pretrain_flag else "noPretrain"
    return f"{prefix}_{suffix}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Baseline: ProbPair/WProbPair + Kmeans')
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--weighted', type=int, default=1, choices=[0, 1],
                        help='0: PP (unweighted); 1: WPP (weighted).')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--soft_epochs', type=int, default=101)
    parser.add_argument('--dataset', type=str, default="mnist")
    parser.add_argument('--consRule', type=str, default="soft", choices=["soft"])
    parser.add_argument('--consIndex', type=int, default=1)
    parser.add_argument('--tol', type=float, default=0)
    parser.add_argument('--use_pretrain', type=str, default="True")
    parser.add_argument('--lam', type=float, default=0.02)
    parser.add_argument('--dim', type=int, default=10)
    parser.add_argument('--plot3D', type=str, default="False")
    parser.add_argument('--expName', type=str, default="anchor_issues")
    parser.add_argument('--expert_lv', type=float, default=1.0)
    parser.add_argument('--multi_expert_spec', type=str, default=None,
                        help='Multi-expert spec like "(3,0.01,0.0001)" meaning (n_experts, high_level, low_level).')
    parser.add_argument("--use_ensemble", type=str, default="True", help="Whether to use expert ensemble in multi-expert runs. Default True.")

    parser.add_argument('--mexp_alpha', type=float, default=None,
                        help='Explicit alpha override for the fixed multi-expert ensemble.')
    parser.add_argument('--finetune_alpha', type=float, default=None,
                        help='When set, run one finetune trial with this alpha and record validation ACC.')
    args = parser.parse_args()
    finetune_mode = (args.finetune_alpha is not None)

    from model.model_ProbPair import ProbPair

    baseline_name = _baseline_name(args.weighted)
    expert_tag = _build_expert_tag(args)
    alpha_tune_expert_tag = _build_alpha_tune_expert_tag(args)
    print(f"Using soft constraint mode with expert_tag: {expert_tag}")
    print(f"Baseline variant: {baseline_name} (weighted={int(args.weighted)})")

    # ====================== Load Dataset =======================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_name = args.dataset
    sub_pattern = re.compile(r'^(?P<base>\w+)_sub_(?P<n_class>\d+)$')
    match = sub_pattern.match(dataset_name)

    if match:
        base_dataset = match.group('base')
        n_class = int(match.group('n_class'))
        load_function_name = f'load_{base_dataset}_sub'
        if hasattr(lib.loadData, load_function_name):
            load_function = getattr(lib.loadData, load_function_name)
            if finetune_mode:
                X, y, raw_test_X, raw_test_y, val_X, val_y = load_function(n_class, split_val=True)
                test_X, test_y = val_X, val_y
            else:
                X, y, test_X, test_y = load_function(n_class)
        else:
            raise ValueError(f"Dataset loader for '{load_function_name}' not found.")
    else:
        load_function_name = f'load_{dataset_name}'
        if hasattr(lib.loadData, load_function_name):
            load_function = getattr(lib.loadData, load_function_name)
            if finetune_mode:
                X, y, raw_test_X, raw_test_y, val_X, val_y = load_function(split_val=True)
                test_X, test_y = val_X, val_y
            else:
                X, y, test_X, test_y, *_ = load_function()
        else:
            raise ValueError(f"Dataset loader for '{dataset_name}' not found.")

    X, test_X = [t.float().to(device) for t in (X, test_X)]
    y, test_y = [t.to(device) for t in (y, test_y)]
    input_dim = np.prod(X.shape[1:])
    n_clusters = len(np.unique(y.cpu().numpy()))
    if args.plot3D == "True":
        z_dim = 3
        args.dim = 3
    else:
        z_dim = args.dim

    # ==================== Create Model ====================
    def _build_pp_model():
        m = ProbPair(input_dim=input_dim, z_dim=z_dim, n_clusters=n_clusters,
                     encodeLayer=[500, 500, 2000], decodeLayer=[2000, 500, 500], activation="relu", dropout=0)
        if args.use_pretrain == "True":
            pretrain_path = _resolve_sphere_pretrain_path(args, finetune_mode)
            m.load_model(pretrain_path)
        return m

    model = _build_pp_model()
    print(model)
    use_pretrain_flag = (args.use_pretrain == "True")

    # ==================== Paths ====================
    model_version = _runner_model_version(args.weighted, use_pretrain_flag)
    shared_lab_root = f"./exp_{args.expName}/lab_{model_version}"
    run_lab_path = os.path.join(shared_lab_root, args.dataset, args.consRule, expert_tag)
    os.makedirs(run_lab_path, exist_ok=True)

    record_log_dir = os.path.join(run_lab_path, f"log_{args.dataset}_{args.consRule}_{args.consIndex}.csv")

    if args.expName == "tSNE":
        record_feature_path = run_lab_path
        prefix = f"feature_{args.dataset}_{args.consRule}_{args.consIndex}"
        pattern = os.path.join(record_feature_path, prefix + "*.pt")
        matching_files = glob.glob(pattern)
        if not matching_files:
            new_file_name = prefix + "_00.pt"
        else:
            max_num = -1
            for file_path in matching_files:
                base_name = os.path.basename(file_path)
                parts = base_name.split('_')
                if len(parts) >= 5 and parts[-1].endswith(".pt"):
                    num_part = parts[-1][:-3]
                    try:
                        num = int(num_part)
                        if num > max_num:
                            max_num = num
                    except ValueError:
                        continue
            new_file_name = prefix + f"_{max_num + 1:02d}.pt"
        record_feature_dir = os.path.join(record_feature_path, new_file_name)
    else:
        record_feature_dir = None

    record_feature_norm = (args.expName == "feature_norm")
    plot_3D_path = os.path.join(run_lab_path, "plot_3D/") if args.plot3D == "True" else None

    # Soft constraints are baseline-specific: PP and WPP read from different tool_createCons modelVersion roots.
    cons_path = os.path.join(shared_lab_root, "savedCons", f"{args.dataset}_{args.consRule}", expert_tag)
    constraints_file = os.path.join(cons_path, f"constraints_{args.consIndex}.npz")
    if not os.path.exists(constraints_file):
        hint_cmd = f"python tool_createCons.py --dataset {args.dataset} --consRule soft --set train --modelVersion {model_version} --expName {args.expName}"
        multi_cfg = _parse_multi_expert_spec(args.multi_expert_spec)
        if multi_cfg is None:
            hint_cmd += f' --expert_lv "{_format_level(args.expert_lv)}"'
        else:
            hint_cmd += f' --multi_expert_spec "({multi_cfg["n_experts"]},{_format_level(multi_cfg["high_expert_lv"])},{_format_level(multi_cfg["low_expert_lv"])})"'
            hint_cmd += ' --save_expert_id "True"'
        raise FileNotFoundError(
            "Soft constraint file not found: " + str(constraints_file) + "\n"
            "Please generate soft constraints first using:\n" + hint_cmd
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

    print(f"Loaded {len(cons_ind1)} soft constraints from {constraints_file}")
    print(f"Soft constraint value range: [{cons_y_soft.min():.4f}, {cons_y_soft.max():.4f}]")
    if cons_expert_id is not None:
        uniq_ids, uniq_cnt = np.unique(cons_expert_id, return_counts=True)
        print(f"(Baseline) Expert_id distribution: {list(zip(uniq_ids.tolist(), uniq_cnt.tolist()))}")
    ensemble_enabled_flag = _as_bool(args.use_ensemble)
    detected_multi_expert = (cons_expert_id is not None) and (len(np.unique(cons_expert_id)) > 1)
    use_expert_ensemble = detected_multi_expert and ensemble_enabled_flag
    if detected_multi_expert and (not ensemble_enabled_flag):
        print('[Expert-Ensemble] Disabled via --use_ensemble False; training a single model on all constraints.')
    if (not use_expert_ensemble) and (args.mexp_alpha is not None):
        print('[Expert-Ensemble] Ignoring --mexp_alpha because ensemble is disabled or unavailable.')

    # ==================== Finetune alpha bookkeeping ====================
    finetune_file = f"./exp_finetune/finetune_{baseline_name}_alpha.csv"
    finetune_header = [
        "expName", "dataset", "expert_tag", "use_pretrain",
        "weighted", "alpha", "val_acc"
    ]
    effective_mexp_alpha = None if args.mexp_alpha is None else float(args.mexp_alpha)
    if use_expert_ensemble:
        print(f"[Alpha-Key] Sharing alpha across expert counts using expert_tag={alpha_tune_expert_tag}")

    if finetune_mode:
        if not (args.consRule == "soft" and use_expert_ensemble):
            raise ValueError("--finetune_alpha is only valid for soft multi-expert runs.")
        effective_mexp_alpha = float(args.finetune_alpha)
        print(f"[Alpha-Finetune] Trial alpha={effective_mexp_alpha:g}")
    elif args.consRule == "soft" and use_expert_ensemble:
        if effective_mexp_alpha is None:
            lookup_key = {
                "dataset": args.dataset,
                "expert_tag": alpha_tune_expert_tag,
                "use_pretrain": str(int(use_pretrain_flag)),
                "weighted": str(int(args.weighted)),
            }
            effective_mexp_alpha, best_mean, mean_map = _get_best_alpha(finetune_file, lookup_key)
            print(f"[Alpha-AutoSelect] Loaded best alpha={effective_mexp_alpha:g} from {finetune_file} (mean val_acc={best_mean:.5f})")
            print(f"[Alpha-AutoSelect] Candidate means: {mean_map}")
        else:
            print(f"[Alpha-Override] Using explicitly provided alpha={effective_mexp_alpha:g}")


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

    # ==================== Train ====================
    if not use_expert_ensemble:
        epoch = model.fit(
            record_log_dir=record_log_dir,
            cons_ind1=cons_ind1,
            cons_ind2=cons_ind2,
            cons_y_soft=cons_y_soft,
            lam=args.lam,
            X=X,
            y=y,
            lr=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            soft_epochs=args.soft_epochs,
            tol=args.tol,
            plot_3D_path=plot_3D_path,
            record_feature_dir=record_feature_dir,
            record_feature_norm=record_feature_norm,
            weighted=bool(args.weighted)
        )
        final_mode = "single"
        per_expert_train_labels = None
        per_expert_test_labels = None
    else:
        uniq_ids = np.sort(np.unique(cons_expert_id))
        E = len(uniq_ids)
        print(f"[Expert-Ensemble] Fixed per-expert down-weighting ensemble. Members=E={E}, alpha={effective_mexp_alpha:g}")
        print(f"[Expert-Ensemble] Detected experts: {uniq_ids.tolist()}")

        per_expert_train_labels = []
        per_expert_test_labels = []

        def _fit_member(model_m, log_path, fit_kwargs):
            try:
                model_m.fit(
                    record_log_dir=log_path,
                    cons_ind1=fit_kwargs["cons_ind1"],
                    cons_ind2=fit_kwargs["cons_ind2"],
                    cons_y_soft=fit_kwargs["cons_y_soft"],
                    lam=args.lam,
                    X=X,
                    y=y,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    soft_epochs=args.soft_epochs,
                    tol=args.tol,
                    plot_3D_path=None,
                    record_feature_dir=None,
                    record_feature_norm=False,
                    weighted=bool(args.weighted),
                    cons_expert_id=fit_kwargs.get("cons_expert_id", None),
                    target_expert_id=fit_kwargs.get("target_expert_id", None),
                    expert_alpha=fit_kwargs.get("expert_alpha", 0.1),
                    reweight_mode=fit_kwargs.get("reweight_mode", False)
                )
            except TypeError:
                model_m.fit(
                    record_log_dir=log_path,
                    cons_ind1=fit_kwargs["cons_ind1"],
                    cons_ind2=fit_kwargs["cons_ind2"],
                    cons_y_soft=fit_kwargs["cons_y_soft"],
                    lam=args.lam,
                    X=X,
                    y=y,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    soft_epochs=args.soft_epochs,
                    tol=args.tol,
                    plot_3D_path=None,
                    record_feature_dir=None,
                    record_feature_norm=False,
                    weighted=bool(args.weighted)
                )

        def _train_member_and_kmeans(member_name, fit_kwargs):
            model_m = _build_pp_model()
            log_m = os.path.join(run_lab_path, f"log_{args.dataset}_{args.consRule}_{args.consIndex}_{member_name}.csv")
            _fit_member(model_m, log_m, fit_kwargs)
            z_train_np = model_m.encodeBatch(X).data.cpu().numpy()
            kmeans = KMeans(n_clusters=n_clusters, n_init=50)
            y_pred_train = kmeans.fit_predict(z_train_np).astype(np.int32)
            y_pred_test = None
            z_test_np = None
            if test_X is not None:
                z_test_np = model_m.encodeBatch(test_X).data.cpu().numpy()
                y_pred_test = kmeans.predict(z_test_np).astype(np.int32)
            y_pred_train_subset = _subset_array_rows(y_pred_train, ensemble_train_idx)
            y_pred_test_subset = _subset_array_rows(y_pred_test, ensemble_test_idx)
            del z_train_np, y_pred_train, kmeans
            if z_test_np is not None:
                del z_test_np
            if y_pred_test is not None:
                del y_pred_test
            del model_m
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return y_pred_train_subset, y_pred_test_subset

        for e in uniq_ids:
            member_name = f"expert{int(e)}_alpha"
            print(f"[Expert-Ensemble] Member {member_name}: ALL constraints (#cons={len(cons_ind1)}), keep expert_id={int(e)} at 1.0 and down-weight others to alpha={effective_mexp_alpha:g}")
            ytr, yte = _train_member_and_kmeans(member_name, {
                "cons_ind1": cons_ind1,
                "cons_ind2": cons_ind2,
                "cons_y_soft": cons_y_soft,
                "cons_expert_id": cons_expert_id,
                "target_expert_id": int(e),
                "expert_alpha": float(effective_mexp_alpha),
                "reweight_mode": True,
            })
            per_expert_train_labels.append(ytr)
            if yte is not None:
                per_expert_test_labels.append(yte)
            del ytr, yte

        final_mode = "coassoc"
        epoch = args.epochs

    # ========================= Assign =========================
    start_time = time.time()
    if final_mode == "single":
        train_acc, test_acc, train_nmi, test_nmi, train_ari, test_ari = model.assign_Kmeans(
            record_log_dir=record_log_dir,
            cons_ind1=cons_ind1,
            cons_ind2=cons_ind2,
            cons_y_soft=cons_y_soft,
            X=X,
            y=y,
            test_X=test_X,
            test_y=test_y,
            plot_3D_path=plot_3D_path
        )
    elif final_mode == "coassoc":
        co_train = _labels_to_coassoc(per_expert_train_labels)
        y_pred = _hier_from_coassoc(co_train, n_clusters)

        train_acc = train_nmi = train_ari = 0.0
        if y is not None:
            train_acc = acc(y_ens_train_np, y_pred)
            train_nmi = normalized_mutual_info_score(y_ens_train_np, y_pred)
            train_ari = adjusted_rand_score(y_ens_train_np, y_pred)
            print("TRAIN (coassoc): acc: %.5f, nmi: %.5f, ari:%.5f" % (train_acc, train_nmi, train_ari))

        test_acc = test_nmi = test_ari = 0.0
        if test_X is not None and test_y is not None:
            co_test = _labels_to_coassoc(per_expert_test_labels)
            y_pred_t = _hier_from_coassoc(co_test, n_clusters)
            test_acc = acc(test_y_ens_np, y_pred_t)
            test_nmi = normalized_mutual_info_score(test_y_ens_np, y_pred_t)
            test_ari = adjusted_rand_score(test_y_ens_np, y_pred_t)
            print("TEST  (coassoc): acc: %.5f, nmi: %.5f, ari:%.5f" % (test_acc, test_nmi, test_ari))
    else:
        raise RuntimeError(f"Unknown final_mode={final_mode}")

    cluster_time = time.time() - start_time
    print(f"Time for clustering: {cluster_time:.2f}s")

    if finetune_mode:
        finetune_row = {
            "expName": args.expName,
            "dataset": args.dataset,
            "expert_tag": expert_tag,
            "use_pretrain": str(int(use_pretrain_flag)),
            "weighted": str(int(args.weighted)),
            "alpha": f"{float(effective_mexp_alpha):g}",
            "val_acc": f"{float(test_acc):.10f}",
        }
        _append_finetune_record(finetune_file, finetune_header, finetune_row)
        print(f"[Alpha-Finetune] Recorded val_acc={float(test_acc):.5f} for alpha={effective_mexp_alpha:g} -> {finetune_file}")
        sys.exit(0)

    # ====================== Save Final Results ======================
    pretrain_tag = "Pretrain" if use_pretrain_flag else "noPretrain"
    result_dir = os.path.join(run_lab_path, f"result_{baseline_name}_{pretrain_tag}_{args.dataset}_{args.consRule}_{expert_tag}.csv")
    if not os.path.exists(result_dir):
        with open(result_dir, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "baseline", "weighted", "lr", "batch_size",
                "dataset", "consRule", "consIndex", "expert_tag",
                "epochs", "train_acc", "test_acc",
                "train_nmi", "test_nmi", "train_ari", "test_ari",
                "D", "lam", "cluster_time"
            ])

    row_expert_tag = expert_tag + (f"_A{_alpha_to_tag(effective_mexp_alpha)}" if use_expert_ensemble else "")
    with open(result_dir, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            baseline_name, int(args.weighted), args.lr, args.batch_size,
            args.dataset, args.consRule, args.consIndex, row_expert_tag,
            epoch, train_acc, test_acc,
            train_nmi, test_nmi, train_ari, test_ari,
            args.dim, args.lam, cluster_time
        ])
