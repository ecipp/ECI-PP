import sys
sys.path.append('..')
sys.path.append('./')
import argparse
import json
import os
import re
import glob
import torch
import numpy as np
import lib.loadData
from lib.loadData import *
from lib.consRules import *
from lib.expert import load_expert_model, load_temperature


def _format_level(value):
    return format(float(value), '.15g')

def _parse_float_list_from_string(s):
    if s is None:
        return None
    if isinstance(s, (list, tuple, np.ndarray)):
        return [float(x) for x in s]
    s = str(s).strip()
    if s == '' or s.lower() in ['none', 'null']:
        return None
    if (s.startswith('[') and s.endswith(']')) or (s.startswith('(') and s.endswith(')')):
        s = s[1:-1].strip()
    if ',' in s:
        parts = [p.strip() for p in s.split(',')]
    else:
        parts = [p.strip() for p in s.split()]
    parts = [p for p in parts if p != '']
    return [float(p) for p in parts]


def _parse_multi_expert_spec(spec_str):
    """
    Parse a multi-expert spec like:
        "(3,0.01,0.0001)"
        "3,0.01,0.0001"
        "[3, 0.01, 0.0001]"
    Returns a dict with keys:
        n_experts, high_expert_lv, low_expert_lv
    """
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
        raise ValueError(f"Multi-expert setting requires at least 2 experts, got {n_experts}")
    return {
        'n_experts': n_experts,
        'high_expert_lv': high_expert_lv,
        'low_expert_lv': low_expert_lv,
    }


def _parse_corruption_probs_string(corr_str):
    if corr_str is None:
        return None
    corr_str = str(corr_str).strip()
    if corr_str == '' or corr_str.lower() in ['none', 'null']:
        return None
    corr_str = corr_str.replace(';', ',')
    values = _parse_float_list_from_string(corr_str)
    if values is None:
        return None
    return [float(v) for v in values]


def _build_expert_file_suffix(expert_lv):
    return f"lv{_format_level(expert_lv)}"


def _build_multi_model_dir(dataset_name, multi_cfg):
    return os.path.join(
        './expert_models',
        f"{dataset_name}_{multi_cfg['n_experts']}_{_format_level(multi_cfg['high_expert_lv'])}_{_format_level(multi_cfg['low_expert_lv'])}"
    )


def _build_expert_tag_single(expert_lv):
    return _build_expert_file_suffix(expert_lv)


def _build_expert_tag_multi(multi_cfg):
    return f"multi_{multi_cfg['n_experts']}_{_format_level(multi_cfg['high_expert_lv'])}_{_format_level(multi_cfg['low_expert_lv'])}"


def _extract_trailing_int_for_sort(name):
    m = re.search(r'(?:expert|model|idx|id|_)(\d+)(?!.*\d)', name)
    if m:
        return int(m.group(1))
    nums = re.findall(r'\d+', name)
    if nums:
        return int(nums[-1])
    return 10**9


def _load_json_if_exists(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _resolve_single_model_and_temperature(dataset_name, expert_lv, calibrate_mode):
    expert_models_dir = './expert_models'
    compact_suffix = _build_expert_file_suffix(expert_lv)
    legacy_suffix = f"lv{float(expert_lv):.3f}"

    candidate_suffixes = []
    for s in [compact_suffix, legacy_suffix]:
        if s not in candidate_suffixes:
            candidate_suffixes.append(s)

    model_path = None
    chosen_suffix = None
    for suffix in candidate_suffixes:
        p = os.path.join(expert_models_dir, f'expert_{dataset_name}_{suffix}.pt')
        if os.path.exists(p):
            model_path = p
            chosen_suffix = suffix
            break

    if model_path is None:
        raise FileNotFoundError(
            f"Single expert model not found under ./expert_models for dataset={dataset_name}, expert_lv={expert_lv}.\n"
            f"Tried suffixes: {candidate_suffixes}"
        )

    temperature = 1.0
    temp_path = None
    if calibrate_mode == 'True':
        for suffix in candidate_suffixes:
            p = os.path.join(expert_models_dir, f'expert_{dataset_name}_{suffix}_temperature.npy')
            if os.path.exists(p):
                temp_path = p
                break
        if temp_path is None:
            raise FileNotFoundError(
                f"Temperature file not found for single expert model {model_path}."
            )
        loaded_temp = load_temperature(temp_path)
        if loaded_temp is None:
            raise FileNotFoundError(f'Failed to load temperature file: {temp_path}')
        temperature = float(loaded_temp)

    return model_path, temperature, chosen_suffix


def _discover_multi_model_files(model_dir, expected_n):
    summary_candidates = [
        os.path.join(model_dir, 'multi_expert_summary.json'),
        os.path.join(model_dir, 'summary.json'),
    ]
    summary = None
    for p in summary_candidates:
        summary = _load_json_if_exists(p)
        if summary is not None:
            break

    discovered = []
    if isinstance(summary, dict):
        experts_list = None
        for key in ['experts', 'expert_infos', 'expert_info_list', 'expert_records']:
            if isinstance(summary.get(key), list):
                experts_list = summary[key]
                break
        if experts_list is not None:
            for i, item in enumerate(experts_list):
                if not isinstance(item, dict):
                    continue
                model_filename = item.get('model_filename') or item.get('model_file') or item.get('model_name')
                temp_filename = item.get('temperature_filename') or item.get('temperature_file') or item.get('temperature_name')
                expert_index = item.get('expert_index', i + 1)
                if model_filename is not None:
                    model_path = os.path.join(model_dir, model_filename)
                    temp_path = os.path.join(model_dir, temp_filename) if temp_filename else None
                    discovered.append({
                        'expert_index': int(expert_index),
                        'model_path': model_path,
                        'temp_path': temp_path,
                        'summary_item': item,
                    })

    if len(discovered) == 0:
        pt_files = [p for p in glob.glob(os.path.join(model_dir, '*.pt')) if os.path.isfile(p)]
        pt_files = sorted(pt_files, key=lambda p: (_extract_trailing_int_for_sort(os.path.basename(p)), os.path.basename(p)))
        for i, model_path in enumerate(pt_files):
            stem = os.path.splitext(model_path)[0]
            exact_temp = stem + '_temperature.npy'
            temp_path = exact_temp if os.path.exists(exact_temp) else None
            if temp_path is None:
                same_idx_candidates = sorted(glob.glob(os.path.join(model_dir, '*temperature*.npy')))
                if len(same_idx_candidates) == len(pt_files):
                    temp_path = same_idx_candidates[i]
            discovered.append({
                'expert_index': i + 1,
                'model_path': model_path,
                'temp_path': temp_path,
                'summary_item': None,
            })

    discovered = [d for d in discovered if os.path.exists(d['model_path'])]
    discovered = sorted(discovered, key=lambda d: int(d['expert_index']))
    if len(discovered) != expected_n:
        raise FileNotFoundError(
            f"Expected {expected_n} expert model files under {model_dir}, but found {len(discovered)}."
        )
    return discovered


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create constraints based on rules')
    parser.add_argument('--dataset', type=str, default='mnist')
    parser.add_argument('--consRule', type=str, default='balance')
    parser.add_argument('--set', type=str, default='train')
    parser.add_argument('--orig_num', type=int, default=None,
                        help='For single expert: number of constraints in set 1. For multi expert: per-expert number of constraints in set 1.')
    parser.add_argument('--extra_num', type=int, default=None,
                        help='For single expert: total extra constraints budget. For multi expert: per-expert extra constraints budget.')
    parser.add_argument('--J', type=int, default=10)
    parser.add_argument('--imbCluster', type=int, default=None)
    parser.add_argument('--modelVersion', type=str, default='CIDEC_Pretrain')
    parser.add_argument('--expName', type=str, default='anchor_issues')
    parser.add_argument('--finetune', type=str, default='False')

    # single expert (backward compatible)
    parser.add_argument('--expert_lv', type=float, default=1.0,
                        help='Single-expert level for soft constraints. When --multi_expert_spec is absent, this implies single-expert mode.')

    # new multi expert
    parser.add_argument('--multi_expert_spec', type=str, default=None,
                        help='Multi-expert spec like "(3,0.01,0.0001)" meaning (n_experts, high_level, low_level).')
    parser.add_argument('--save_expert_id', type=str, default='False')
    parser.add_argument('--corruption_prob', type=float, default=0.0)
    parser.add_argument('--expert_corruption_probs', type=str, default=None)

    parser.add_argument('--calibrate', type=str, default='False')
    parser.add_argument('--overconf_temp', type=float, default=0.5)

    parser.add_argument('--cohort', type=str, default='A')
    parser.add_argument('--synthetic_rate', type=float, default=0.5)

    args = parser.parse_args()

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
        if args.finetune == 'True':
            X, y, test_X, test_y, *_ = load_function(n_class, split_val=True)
        else:
            X, y, test_X, test_y = load_function(n_class)
    else:
        load_function_name = f'load_{dataset_name}'
        if not hasattr(lib.loadData, load_function_name):
            raise ValueError(f"Dataset loader for '{dataset_name}' not found.")
        load_function = getattr(lib.loadData, load_function_name)
        if args.finetune == 'True':
            X, y, test_X, test_y, *_ = load_function(split_val=True)
        else:
            X, y, test_X, test_y, *_ = load_function()

    if args.orig_num is None and args.extra_num is None:
        orig_num = int(len(y) * 0.1)
        extra_num = int(len(y) * 0.9)
    else:
        orig_num = args.orig_num
        extra_num = args.extra_num
    J = args.J
    imbCluster = args.imbCluster

    if args.set == 'train':
        this_y = y
        this_X = X
        if args.consRule == 'soft':
            consPath_base = f'./exp_{args.expName}/lab_{args.modelVersion}/savedCons/{args.dataset}_{args.consRule}'
        else:
            consPath = f'./exp_{args.expName}/lab_{args.modelVersion}/savedCons/{args.dataset}_{args.consRule}'
    elif args.set == 'test':
        this_y = test_y
        this_X = test_X
        if args.consRule == 'soft':
            consPath_base = f'./exp_{args.expName}/lab_{args.modelVersion}/savedCons_test/{args.dataset}_{args.consRule}'
        else:
            consPath = f'./exp_{args.expName}/lab_{args.modelVersion}/savedCons_test/{args.dataset}_{args.consRule}'
    else:
        raise ValueError(f"Set '{args.set}' not found, should be train or test.")

    if args.consRule == 'extraCLs':
        generate_extraCLs(consPath, this_y, orig_num, extra_num, J, imbCluster)
    elif args.consRule == 'balance':
        generate_balance(consPath, this_y, orig_num, extra_num, J)
    elif args.consRule == 'synthetic':
        if args.dataset != 'mnistfuse':
            raise ValueError(
                f"Constraint rule 'synthetic' can only be used with 'mnistfuse' dataset, but current dataset is '{args.dataset}'."
            )
        generate_synthetic(consPath, this_y, orig_num, extra_num, J, cohort=args.cohort, synthetic_rate=args.synthetic_rate)
        print(f"\nSynthetic constraints successfully generated and saved to: {consPath}")
    elif args.consRule == 'soft':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"\nLoading expert model(s) for soft constraint generation...")
        print(f"Dataset: {dataset_name}")
        print(f"Temperature calibration mode: {args.calibrate}")

        multi_cfg = _parse_multi_expert_spec(args.multi_expert_spec)
        oracle_mode = (multi_cfg is None and float(args.expert_lv) == 0.0)

        if multi_cfg is None:
            expert_tag = _build_expert_tag_single(args.expert_lv)
            consPath = f'{consPath_base}/{expert_tag}'
            expert_specs = [{'mode': 'single', 'expert_lv': float(args.expert_lv), 'oracle_mode': bool(oracle_mode)}]
            n_experts = 1
        else:
            expert_tag = _build_expert_tag_multi(multi_cfg)
            consPath = f'{consPath_base}/{expert_tag}'
            expert_specs = [
                {
                    'mode': 'multi',
                    'n_experts': int(multi_cfg['n_experts']),
                    'high_expert_lv': float(multi_cfg['high_expert_lv']),
                    'low_expert_lv': float(multi_cfg['low_expert_lv']),
                }
            ]
            n_experts = int(multi_cfg['n_experts'])

        print(f'Expert tag: {expert_tag}')
        print(f'Constraint save path: {consPath}')

        per_expert_corr = _parse_corruption_probs_string(args.expert_corruption_probs)
        if per_expert_corr is None:
            corruption_probs = [float(args.corruption_prob)] * n_experts
        else:
            if len(per_expert_corr) != n_experts:
                raise ValueError(
                    f'--expert_corruption_probs length mismatch: got {len(per_expert_corr)} values but there are {n_experts} experts'
                )
            corruption_probs = [float(v) for v in per_expert_corr]
        for p_cor in corruption_probs:
            if not (0.0 <= p_cor <= 1.0):
                raise ValueError(f'Each corruption probability must be in [0,1], got {p_cor}')
        print(f'Soft-constraint corruption probabilities: {corruption_probs}')

        input_dim = np.prod(this_X.shape[1:])
        n_classes = len(np.unique(this_y.cpu().numpy() if isinstance(this_y, torch.Tensor) else this_y))

        expert_models = []
        temperatures = []

        if multi_cfg is None:
            if oracle_mode:
                print('Single-expert oracle mode activated because --expert_lv 0 was specified.')
                print('No expert model will be loaded; the judgement channel will generate hard 0/1 oracle constraints from ground-truth labels.')
                print('The subsequent corruption channel remains active and still uses the configured corruption probability.')
                expert_models.append(None)
                temperatures.append(1.0)
            else:
                model_path, temperature, chosen_suffix = _resolve_single_model_and_temperature(
                    dataset_name=dataset_name,
                    expert_lv=float(args.expert_lv),
                    calibrate_mode=args.calibrate,
                )
                expert_model = load_expert_model(model_path, input_dim, n_classes, device)
                expert_models.append(expert_model)
                if args.calibrate.lower() in ['overconf', 'over', 'oc']:
                    temperature = float(args.overconf_temp)
                    if temperature <= 0:
                        raise ValueError(f'--overconf_temp must be > 0, got {temperature}')
                temperatures.append(float(temperature))
                print(f'Loaded single expert model: {model_path}')
                print(f'Using temperature for {chosen_suffix}: {temperatures[0]:.4f}')
        else:
            model_dir = _build_multi_model_dir(dataset_name, multi_cfg)
            if not os.path.isdir(model_dir):
                raise FileNotFoundError(
                    f'Multi-expert model folder not found: {model_dir}.\n'
                    f'Expected folder name format: [dataset]_[n_experts]_[high_level]_[low_level]'
                )
            discovered = _discover_multi_model_files(model_dir, expected_n=n_experts)
            for item in discovered:
                model_path = item['model_path']
                temp_path = item['temp_path']
                expert_model = load_expert_model(model_path, input_dim, n_classes, device)
                expert_models.append(expert_model)

                temperature = 1.0
                if args.calibrate == 'True':
                    if temp_path is None or not os.path.exists(temp_path):
                        raise FileNotFoundError(
                            f'Temperature file not found for multi expert model: {model_path}'
                        )
                    loaded_temp = load_temperature(temp_path)
                    if loaded_temp is None:
                        raise FileNotFoundError(f'Failed to load temperature file: {temp_path}')
                    temperature = float(loaded_temp)
                elif args.calibrate.lower() in ['overconf', 'over', 'oc']:
                    temperature = float(args.overconf_temp)
                    if temperature <= 0:
                        raise ValueError(f'--overconf_temp must be > 0, got {temperature}')
                temperatures.append(float(temperature))
                print(f"Loaded multi expert[{item['expert_index']}] model: {model_path}")
                print(f"Using temperature expert[{item['expert_index']}]: {temperature:.4f}")

        save_expert_id = (len(expert_models) > 1) or (args.save_expert_id == 'True')

        generate_soft(
            consPath=consPath,
            X=this_X,
            y=this_y,
            expert_model=expert_models if len(expert_models) > 1 else expert_models[0],
            orig_num=orig_num,
            extra_num=extra_num,
            J=J,
            device=device,
            temperature=temperatures if len(expert_models) > 1 else temperatures[0],
            save_expert_id=save_expert_id,
            expert_specs=expert_specs,
            corruption_prob=corruption_probs if len(expert_models) > 1 else corruption_probs[0],
            oracle_mode=oracle_mode
        )
        print(f'\nSoft constraints successfully generated and saved to: {consPath}')
    else:
        raise ValueError(f"Constraint rule '{args.consRule}' not found.")
