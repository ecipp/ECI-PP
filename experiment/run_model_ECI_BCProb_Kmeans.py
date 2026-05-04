# In diagnostic outputs, fields named "user_*" refer to the Integrator component in the paper. 
# The name is kept for compatibility with the validated logging code.

import sys
sys.path.append("..")
sys.path.append('./')
import os
import csv
import torch.utils.data
import torch
import numpy as np
import argparse
import lib.loadData
from lib.loadData import *
import re
import glob
import time
import inspect
from model.model_ECI_BCProbPair import ECI_BCProbPair


# ============================ Helpers ============================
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
# ======================================================================



if __name__ == "__main__":
    def _str2bool(v):
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in {"true", "1", "yes", "y"}:
            return True
        if s in {"false", "0", "no", "n"}:
            return False
        raise ValueError(f"Cannot parse boolean value from: {v}")

    def _corr_hidden_dims(tag: str):
        tag = str(tag).strip().lower()
        mapping = {
            "standard": (500, 500, 2000),
            "compact": (512, 512),
            "small": (256, 64),
            "tiny": (64, 16),
        }
        if tag not in mapping:
            raise ValueError(f"Unknown --corr_hidden: {tag}. Must be one of {list(mapping.keys())}")
        return mapping[tag]

    def _ensure_csv_header(path, header):
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(header)
            return
        with open(path, "r", newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(header)
            return
        if rows[0] != header:
            old = rows[0]
            rows[0] = header
            extra = max(0, len(header) - len(old))
            if extra > 0:
                for i in range(1, len(rows)):
                    rows[i] = list(rows[i]) + ["nan"] * extra
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows(rows)

    parser = argparse.ArgumentParser(description='ECI_BCProbPair + Kmeans')
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch-size', type=int, default=256)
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
    parser.add_argument('--external_diagnostic', type=str, default="False")

    parser.add_argument('--k_fold', type=int, default=5)
    parser.add_argument('--corr_hidden', type=str, default='tiny', choices=['standard', 'compact', 'small', 'tiny'])    
    parser.add_argument('--corr_reg_lambda', type=float, default=0.5)
    parser.add_argument('--n0', type=float, default=10.0)                                                               
    parser.add_argument('--w_gamma_prob', type=float, default=10.0)                                                     
    parser.add_argument('--refresh_period', type=int, default=1)                                                        
    parser.add_argument('--softclip_tau', type=float, default=20.0)
    parser.add_argument('--belief_rescale', type=str, default='False', choices=['True', 'False'])                       
    parser.add_argument('--infoweight_warmup', type=str, default='True', choices=['True', 'False'])
    args = parser.parse_args()

    use_pretrain_flag = _str2bool(args.use_pretrain)
    plot3d_flag = _str2bool(args.plot3D)
    external_diagnostic_flag = _str2bool(args.external_diagnostic)
    belief_rescale_flag = _str2bool(args.belief_rescale)
    infoweight_warmup_flag = _str2bool(args.infoweight_warmup)
    corr_hidden_dims = _corr_hidden_dims(args.corr_hidden)
    expert_tag = _build_expert_tag(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        X, y, test_X, test_y = load_function(n_class)
    else:
        load_function_name = f'load_{dataset_name}'
        if not hasattr(lib.loadData, load_function_name):
            raise ValueError(f"Dataset loader for '{load_function_name}' not found.")
        load_function = getattr(lib.loadData, load_function_name)
        X, y, test_X, test_y, *_ = load_function()

    X, test_X = [t.float().to(device) for t in (X, test_X)]
    y, test_y = [t.to(device) for t in (y, test_y)]
    input_dim = np.prod(X.shape[1:])
    n_clusters = len(np.unique(y.detach().cpu().numpy()))
    z_dim = 3 if plot3d_flag else args.dim

    model = ECI_BCProbPair(
        input_dim=input_dim,
        z_dim=z_dim,
        n_clusters=n_clusters,
        encodeLayer=[500, 500, 2000],
        decodeLayer=[2000, 500, 500],
        activation="relu",
        dropout=0,
    )
    print(model)

    if use_pretrain_flag:
        pretrain_path = f'./pretrained_sphere_models/D{args.dim}/{args.dataset}_aeweights.pt'
        model.load_model(pretrain_path)

    if use_pretrain_flag:
        lab_result_path = f"./exp_{args.expName}/lab_ECI_BCProb_Kmeans_Pretrain/{args.dataset}/{args.consRule}/{expert_tag}"
    else:
        lab_result_path = f"./exp_{args.expName}/lab_ECI_BCProb_Kmeans_noPretrain/{args.dataset}/{args.consRule}/{expert_tag}"
    os.makedirs(lab_result_path, exist_ok=True)

    record_log_dir = os.path.join(lab_result_path, f"log_{args.dataset}_{args.consRule}_{args.consIndex}.csv")

    if args.expName == "tSNE":
        prefix = f"feature_{args.dataset}_{args.consRule}_{args.consIndex}"
        pattern = os.path.join(lab_result_path, prefix + "*.pt")
        matching_files = glob.glob(pattern)
        if not matching_files:
            new_file_name = prefix + "_00.pt"
        else:
            max_num = -1
            for file_path in matching_files:
                base_name = os.path.basename(file_path)
                parts = base_name.split('_')
                if len(parts) >= 5 and parts[-1].endswith('.pt'):
                    num_part = parts[-1][:-3]
                    try:
                        max_num = max(max_num, int(num_part))
                    except ValueError:
                        pass
            new_file_name = prefix + f"_{max_num + 1:02d}.pt"
        record_feature_dir = os.path.join(lab_result_path, new_file_name)
    else:
        record_feature_dir = None
    record_feature_norm = (args.expName == "feature_norm")
    plot_3D_path = os.path.join(lab_result_path, "plot_3D") if plot3d_flag else None

    if use_pretrain_flag:
        cons_path = f'./exp_{args.expName}/lab_ECI_BCProb_Kmeans_Pretrain/savedCons/{args.dataset}_{args.consRule}/{expert_tag}'
    else:
        cons_path = f'./exp_{args.expName}/lab_ECI_BCProb_Kmeans_noPretrain/savedCons/{args.dataset}_{args.consRule}/{expert_tag}'
    constraints_file = f'{cons_path}/constraints_{args.consIndex}.npz'
    if not os.path.exists(constraints_file):
        experts_hint = f'--multi_expert_spec "{args.multi_expert_spec}"' if args.multi_expert_spec is not None else f'--expert_lv {args.expert_lv}'
        raise FileNotFoundError(
            f"Soft constraint file not found: {constraints_file}\n"
            f"Please generate soft constraints first using:\n"
            f"python tool_createCons.py --dataset {args.dataset} --consRule soft {experts_hint}"
        )

    constraints = np.load(constraints_file, allow_pickle=True)
    soft_constraints = constraints['soft_constraints']
    cons_ind1 = soft_constraints['ind1']
    cons_ind2 = soft_constraints['ind2']
    cons_y_soft = soft_constraints['y_soft']
    cons_expert_id = soft_constraints['expert_id'].astype(np.int32) if 'expert_id' in soft_constraints.dtype.names else np.zeros(len(cons_ind1), dtype=np.int32)
    cons_is_special = soft_constraints['is_special'].astype(np.int32) if 'is_special' in soft_constraints.dtype.names else None

    cons_indices = np.arange(len(cons_ind1))
    np.random.shuffle(cons_indices)
    cons_ind1 = cons_ind1[cons_indices]
    cons_ind2 = cons_ind2[cons_indices]
    cons_y_soft = cons_y_soft[cons_indices]
    cons_expert_id = cons_expert_id[cons_indices]
    if cons_is_special is not None:
        cons_is_special = cons_is_special[cons_indices]

    print(f"Loaded {len(cons_ind1)} soft constraints from {constraints_file}")
    print(f"Soft constraint value range: [{cons_y_soft.min():.4f}, {cons_y_soft.max():.4f}]")
    uniq_ids, uniq_cnt = np.unique(cons_expert_id, return_counts=True)
    print(f"Expert_id distribution: {list(zip(uniq_ids.tolist(), uniq_cnt.tolist()))}")
    if cons_is_special is not None:
        print(f"  Clean constraints: {np.sum(cons_is_special == 0)}, Corrupted constraints: {np.sum(cons_is_special == 1)}")
        if (np.sum(cons_is_special == 1) > 0) and (np.sum(cons_is_special == 1) < len(cons_is_special)):
            print("  NOTE: Per-iteration corruption-detection AUROC/AP will be logged by the model to 'corruption_detect_iter_metrics.csv' under the same directory as the training log.")

    external_diagnostic_final = None
    external_log_dir = None
    external_result_dir = None
    external_cons_ind1 = external_cons_ind2 = external_cons_y_soft = None
    external_cons_is_special = external_cons_expert_id = external_h_oracle = None
    if external_diagnostic_flag:
        if use_pretrain_flag:
            external_cons_path = f'./exp_{args.expName}/lab_ECI_BCProb_Kmeans_Pretrain/savedCons_test/{args.dataset}_{args.consRule}/{expert_tag}'
        else:
            external_cons_path = f'./exp_{args.expName}/lab_ECI_BCProb_Kmeans_noPretrain/savedCons_test/{args.dataset}_{args.consRule}/{expert_tag}'
        external_constraints_file = f'{external_cons_path}/constraints_{args.consIndex}.npz'
        if not os.path.exists(external_constraints_file):
            raise FileNotFoundError(
                f"External diagnostic constraint file not found: {external_constraints_file}\n"
                f"Please generate the test-set constraints first using tool_createCons.py with --set test."
            )
        external_constraints = np.load(external_constraints_file, allow_pickle=True)
        external_soft_constraints = external_constraints['soft_constraints']
        external_cons_ind1 = external_soft_constraints['ind1']
        external_cons_ind2 = external_soft_constraints['ind2']
        external_cons_y_soft = external_soft_constraints['y_soft']
        external_cons_expert_id = external_soft_constraints['expert_id'].astype(np.int32) if 'expert_id' in external_soft_constraints.dtype.names else np.zeros(len(external_cons_ind1), dtype=np.int32)
        external_cons_is_special = external_soft_constraints['is_special'].astype(np.int32) if 'is_special' in external_soft_constraints.dtype.names else None
        test_y_np = test_y.detach().cpu().numpy()
        external_h_oracle = (test_y_np[external_cons_ind1] == test_y_np[external_cons_ind2]).astype(np.float32)
        external_log_dir = os.path.join(lab_result_path, f"log_external_diagnostic_{args.dataset}_{args.consRule}_{args.consIndex}.csv")
        suffix = f"{args.dataset}_{args.consRule}_{expert_tag}.csv"
        prefix = "result_external_diagnostic_ECI_BCProb_Kmeans_Pretrain" if use_pretrain_flag else "result_external_diagnostic_ECI_BCProb_Kmeans_noPretrain"
        external_result_dir = os.path.join(lab_result_path, f"{prefix}_{suffix}")

    fit_kwargs = dict(
        record_log_dir=record_log_dir,
        cons_ind1=cons_ind1,
        cons_ind2=cons_ind2,
        cons_y_soft=cons_y_soft,
        cons_is_special=cons_is_special,
        cons_expert_id=cons_expert_id,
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
        k_fold=args.k_fold,
        corr_hidden=corr_hidden_dims,
        corr_reg_lambda=args.corr_reg_lambda,
        n0=args.n0,
        w_gamma_prob=args.w_gamma_prob,
        refresh_period=args.refresh_period,
        softclip_tau=args.softclip_tau,
        belief_rescale=belief_rescale_flag,
        infoweight_warmup=infoweight_warmup_flag,
        external_diagnostic=external_diagnostic_flag,
        external_log_path=external_log_dir,
        external_X=test_X if external_diagnostic_flag else None,
        external_cons_ind1=external_cons_ind1,
        external_cons_ind2=external_cons_ind2,
        external_cons_y_soft=external_cons_y_soft,
        external_cons_is_special=external_cons_is_special,
        external_cons_expert_id=external_cons_expert_id,
        external_h_oracle=external_h_oracle,
    )

    fit_ret = model.fit(**fit_kwargs)
    final_corruption_auroc, final_corruption_ap = float('nan'), float('nan')
    if isinstance(fit_ret, dict):
        epoch = fit_ret.get('last_epoch', fit_ret.get('epoch', None))
        final_corruption_auroc = fit_ret.get('final_corruption_auroc', final_corruption_auroc)
        final_corruption_ap = fit_ret.get('final_corruption_ap', final_corruption_ap)
        external_diagnostic_final = fit_ret.get('external_diagnostic_final', None)
        if epoch is None:
            raise ValueError('model.fit returned a dict without last_epoch/epoch.')
    elif cons_is_special is not None:
        if isinstance(fit_ret, (tuple, list)) and len(fit_ret) >= 3:
            epoch, final_corruption_auroc, final_corruption_ap = fit_ret[0], fit_ret[1], fit_ret[2]
        else:
            epoch = fit_ret
    else:
        epoch = fit_ret

    common_cfg_cols = [
        'K_FOLD', 'CORR_HIDDEN', 'CORR_HIDDEN_DIMS', 'CORR_REG_LAMBDA', 'RECON_LAM',
        'N0', 'W_GAMMA_PROB', 'REFRESH_PERIOD', 'SOFTCLIP_TAU', 'BELIEF_RESCALE', 'INFOWEIGHT_WARMUP'
    ]
    common_cfg_vals = [
        args.k_fold, args.corr_hidden, str(corr_hidden_dims), args.corr_reg_lambda, args.lam,
        args.n0, args.w_gamma_prob, args.refresh_period, args.softclip_tau, belief_rescale_flag, infoweight_warmup_flag
    ]

    if external_diagnostic_flag and external_diagnostic_final is not None:
        external_header = [
            'lr', 'batch_size', 'dataset', 'consRule', 'consIndex', 'expert_tag', 'epochs', 'D',
            *common_cfg_cols,
            'estimator_brier', 'estimator_mean_abs', 'estimator_auroc',
            'corrector_clean_gap_mean', 'corrector_clean_brier', 'corrector_clean_mean_abs', 'corrector_clean_auroc',
            'corrector_gap_detect_auroc', 'corrector_gap_detect_ap',
            'user_brier', 'user_mean_abs', 'user_auroc',
            'n_external_all', 'n_external_clean', 'external_corruption_ratio'
        ]
        external_row = [
            args.lr, args.batch_size, args.dataset, args.consRule, args.consIndex, expert_tag, epoch, args.dim,
            *common_cfg_vals,
            external_diagnostic_final.get('estimator_brier', float('nan')),
            external_diagnostic_final.get('estimator_mean_abs', float('nan')),
            external_diagnostic_final.get('estimator_auroc', float('nan')),
            external_diagnostic_final.get('corrector_clean_gap_mean', float('nan')),
            external_diagnostic_final.get('corrector_clean_brier', float('nan')),
            external_diagnostic_final.get('corrector_clean_mean_abs', float('nan')),
            external_diagnostic_final.get('corrector_clean_auroc', float('nan')),
            external_diagnostic_final.get('corrector_gap_detect_auroc', float('nan')),
            external_diagnostic_final.get('corrector_gap_detect_ap', float('nan')),
            external_diagnostic_final.get('user_brier', float('nan')),
            external_diagnostic_final.get('user_mean_abs', float('nan')),
            external_diagnostic_final.get('user_auroc', float('nan')),
            external_diagnostic_final.get('n_external_all', len(external_cons_ind1) if external_cons_ind1 is not None else 0),
            external_diagnostic_final.get('n_external_clean', int(np.sum(external_cons_is_special == 0)) if external_cons_is_special is not None else (len(external_cons_ind1) if external_cons_ind1 is not None else 0)),
            external_diagnostic_final.get('external_corruption_ratio', float(np.mean(external_cons_is_special)) if external_cons_is_special is not None else 0.0),
        ]
        _ensure_csv_header(external_result_dir, external_header)
        with open(external_result_dir, 'a', newline='') as f:
            csv.writer(f).writerow(external_row)

    cluster_start = time.time()
    train_acc, test_acc, train_nmi, test_nmi, train_ari, test_ari = model.assign_Kmeans(
        record_log_dir=record_log_dir,
        cons_ind1=cons_ind1,
        cons_ind2=cons_ind2,
        cons_y_soft=cons_y_soft,
        X=X,
        y=y,
        test_X=test_X,
        test_y=test_y,
        plot_3D_path=plot_3D_path,
        specific_K=None,
    )
    cluster_time = time.time() - cluster_start

    result_prefix = 'result_ECI_BCProb_Kmeans_Pretrain' if use_pretrain_flag else 'result_ECI_BCProb_Kmeans_noPretrain'
    result_dir = os.path.join(lab_result_path, f"{result_prefix}_{args.dataset}_{args.consRule}_{expert_tag}.csv")
    result_header = [
        'lr', 'batch_size', 'dataset', 'consRule', 'consIndex', 'expert_tag', 'epochs',
        'train_acc', 'test_acc', 'train_nmi', 'test_nmi', 'train_ari', 'test_ari',
        'D', 'cluster_time', *common_cfg_cols
    ]
    result_row = [
        args.lr, args.batch_size, args.dataset, args.consRule, args.consIndex, expert_tag, epoch,
        train_acc, test_acc, train_nmi, test_nmi, train_ari, test_ari,
        args.dim, cluster_time, *common_cfg_vals
    ]
    if cons_is_special is not None:
        result_header += ['final_corruption_auroc', 'final_corruption_ap']
        result_row += [final_corruption_auroc, final_corruption_ap]
    _ensure_csv_header(result_dir, result_header)
    with open(result_dir, 'a', newline='') as f:
        csv.writer(f).writerow(result_row)
