import sys
sys.path.append("..")
sys.path.append('./')
import os
import re
import json
import math
import argparse
import random

import numpy as np
import torch

import lib.loadData
from lib.loadData import *
from lib.expert import train_expert_model, save_expert_model, calibrate_temperature, save_temperature


CALIBRATE = True
EXPERT_MODELS_DIR = "./expert_models"


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def format_level(value):
    """Compact float string without redundant trailing zeros."""
    return format(float(value), ".15g")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def load_dataset_with_val(dataset_name):
    sub_pattern = re.compile(r'^(?P<base>\w+)_sub_(?P<n_class>\d+)$')
    match = sub_pattern.match(dataset_name)

    if match:
        base_dataset = match.group('base')
        n_class = int(match.group('n_class'))
        load_function_name = 'load_{}_sub'.format(base_dataset)
        if not hasattr(lib.loadData, load_function_name):
            raise ValueError("Dataset loader for '{}' not found.".format(load_function_name))
        load_function = getattr(lib.loadData, load_function_name)
        X_train, y_train, X_test, y_test, X_val, y_val = load_function(n_class, split_val=True)
    else:
        load_function_name = 'load_{}'.format(dataset_name)
        if not hasattr(lib.loadData, load_function_name):
            raise ValueError("Dataset loader for '{}' not found.".format(load_function_name))
        load_function = getattr(lib.loadData, load_function_name)
        X_train, y_train, X_test, y_test, X_val, y_val = load_function(split_val=True)

    return X_train, y_train, X_test, y_test, X_val, y_val


def sorted_unique_labels(y_tensor):
    return sorted([int(v) for v in torch.unique(y_tensor.cpu()).tolist()])


def num_keep_from_level(n_total, level, min_one=True):
    level = float(level)
    if level < 0 or level > 1:
        raise ValueError("level must be in [0, 1], got {}".format(level))

    if level >= 1.0:
        return n_total

    n_keep = int(math.floor(n_total * level))
    if min_one:
        n_keep = max(1, n_keep)
    n_keep = min(n_total, n_keep)
    return n_keep


def select_indices_by_class_levels(y_train_cpu, class_levels, seed):
    rng = np.random.RandomState(seed)
    y_np = y_train_cpu.cpu().numpy()

    selected_indices = []
    selected_counts = {}
    class_totals = {}

    for cls in sorted_unique_labels(y_train_cpu):
        cls_indices = np.where(y_np == cls)[0]
        class_totals[int(cls)] = int(len(cls_indices))
        if len(cls_indices) == 0:
            selected_counts[int(cls)] = 0
            continue

        if cls not in class_levels:
            raise ValueError("Missing level for class {}.".format(cls))

        level = float(class_levels[cls])
        n_keep = num_keep_from_level(len(cls_indices), level, min_one=True)
        chosen = rng.choice(cls_indices, size=n_keep, replace=False)
        chosen = np.sort(chosen)
        selected_indices.extend(chosen.tolist())
        selected_counts[int(cls)] = int(n_keep)

    selected_indices = np.array(sorted(selected_indices), dtype=np.int64)
    return selected_indices, selected_counts, class_totals


def build_single_class_levels(labels, expert_lv):
    return {int(cls): float(expert_lv) for cls in labels}


def build_multi_assignments(labels, n_experts, seed=42):
    """Build unfamiliar-class assignments for multi-expert mode.

    Strategy:
    - If n_experts <= n_classes: keep the original complementary allocation rule.
      Each expert gets a disjoint set of unfamiliar classes, and the class counts
      are distributed as evenly as possible.
    - If n_experts > n_classes:
        1) create as many full groups of size n_classes as possible; in each full
           group, every expert is unfamiliar with exactly one distinct class;
        2) for the remaining experts, create one partial group where each expert is
           also unfamiliar with exactly one class, and these unfamiliar classes are
           sampled without replacement from the class set.

    This preserves the desired trend that, when the number of experts grows beyond
    the number of classes, each expert still has at most one blind-spot class.
    """
    n_classes = len(labels)
    if n_experts < 2:
        raise ValueError("Multi-expert setting requires at least 2 experts.")

    labels = [int(c) for c in labels]
    rng = random.Random(seed)

    def _build_balanced_group(group_size, start_expert_index, group_index):
        if group_size < 1:
            return []
        base = n_classes // group_size
        rem = n_classes % group_size
        unfamiliar_counts = [base + (1 if i < rem else 0) for i in range(group_size)]

        assignments = []
        start = 0
        for i, cnt in enumerate(unfamiliar_counts):
            unfamiliar = labels[start:start + cnt]
            familiar = [cls for cls in labels if cls not in unfamiliar]
            assignments.append({
                "expert_index": start_expert_index + i,
                "group_index": group_index,
                "unfamiliar_classes": [int(c) for c in unfamiliar],
                "familiar_classes": [int(c) for c in familiar],
            })
            start += cnt
        return assignments

    def _build_single_blind_group(group_size, start_expert_index, group_index, randomize=False):
        if group_size < 1:
            return []
        if group_size > n_classes:
            raise ValueError("single-blind group size cannot exceed number of classes")

        chosen_labels = rng.sample(labels, group_size) if randomize else labels[:group_size]
        assignments = []
        for i, blind_cls in enumerate(chosen_labels):
            unfamiliar = [int(blind_cls)]
            familiar = [cls for cls in labels if cls != blind_cls]
            assignments.append({
                "expert_index": start_expert_index + i,
                "group_index": group_index,
                "unfamiliar_classes": unfamiliar,
                "familiar_classes": [int(c) for c in familiar],
            })
        return assignments

    if n_experts <= n_classes:
        return _build_balanced_group(
            group_size=n_experts,
            start_expert_index=1,
            group_index=1,
        )

    assignments = []
    full_groups = n_experts // n_classes
    remainder = n_experts % n_classes

    expert_index = 1
    group_index = 1

    for _ in range(full_groups):
        assignments.extend(_build_single_blind_group(
            group_size=n_classes,
            start_expert_index=expert_index,
            group_index=group_index,
            randomize=False,
        ))
        expert_index += n_classes
        group_index += 1

    if remainder > 0:
        assignments.extend(_build_single_blind_group(
            group_size=remainder,
            start_expert_index=expert_index,
            group_index=group_index,
            randomize=True,
        ))

    return assignments


def build_multi_class_levels(labels, unfamiliar_classes, high_lv, low_lv):
    unfamiliar_set = set(int(c) for c in unfamiliar_classes)
    class_levels = {}
    for cls in labels:
        if int(cls) in unfamiliar_set:
            class_levels[int(cls)] = float(low_lv)
        else:
            class_levels[int(cls)] = float(high_lv)
    return class_levels


def move_to_device(X, y, device):
    return X.float().to(device), y.long().to(device)


def train_and_save_one_expert(
    dataset_name,
    mode,
    output_dir,
    file_prefix,
    X_train_cpu,
    y_train_cpu,
    X_test_cpu,
    y_test_cpu,
    X_val_cpu,
    y_val_cpu,
    n_classes,
    input_dim,
    class_levels,
    seed,
    epochs,
    batch_size,
    lr,
    patience,
    device,
    extra_info=None,
):
    set_all_seeds(seed)

    selected_idx, selected_counts, class_totals = select_indices_by_class_levels(
        y_train_cpu=y_train_cpu,
        class_levels=class_levels,
        seed=seed,
    )

    X_selected_cpu = X_train_cpu[selected_idx]
    y_selected_cpu = y_train_cpu[selected_idx]

    X_selected, y_selected = move_to_device(X_selected_cpu, y_selected_cpu, device)
    X_test, y_test = move_to_device(X_test_cpu, y_test_cpu, device)
    X_val, y_val = move_to_device(X_val_cpu, y_val_cpu, device)

    print("\n" + "=" * 60)
    print("Dataset: {}".format(dataset_name))
    print("Mode: {}".format(mode))
    print("Output prefix: {}".format(file_prefix))
    print("Selected training samples: {}".format(len(X_selected_cpu)))
    print("Test samples: {}".format(len(X_test_cpu)))
    print("Validation samples: {}".format(len(X_val_cpu)))
    print("Input dimension: {}".format(input_dim))
    print("Number of classes: {}".format(n_classes))
    print("Per-class levels: {}".format(class_levels))
    if extra_info is not None:
        print("Extra info: {}".format(extra_info))
    print("=" * 60 + "\n")

    model, train_acc = train_expert_model(
        X_train=X_selected,
        y_train=y_selected,
        expert_lv=1.0,
        n_classes=n_classes,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
        device=device
    )

    print("\nEvaluating on test set...")
    model.eval()
    with torch.no_grad():
        test_preds = model.predict(X_test)
        test_acc = (test_preds == y_test).float().mean().item()
    print("Test accuracy: {:.4f}".format(test_acc))

    ensure_dir(output_dir)
    model_path = os.path.join(output_dir, file_prefix + ".pt")
    save_expert_model(model, model_path)

    optimal_temperature = None
    if CALIBRATE:
        print("\n" + "=" * 60)
        print("Temperature Calibration")
        print("=" * 60)
        optimal_temperature = calibrate_temperature(
            model=model,
            X_val=X_val,
            y_val=y_val,
            device=device,
            max_iter=50,
            lr=0.01,
        )
        temp_path = os.path.join(output_dir, file_prefix + "_temperature.npy")
        save_temperature(optimal_temperature, temp_path)
        print("=" * 60 + "\n")

    info = {
        "dataset": dataset_name,
        "mode": mode,
        "file_prefix": file_prefix,
        "training_samples_selected": int(len(X_selected_cpu)),
        "test_samples": int(len(X_test_cpu)),
        "validation_samples": int(len(X_val_cpu)),
        "n_classes": int(n_classes),
        "input_dim": int(input_dim),
        "class_levels": {str(k): float(v) for k, v in class_levels.items()},
        "class_totals": {str(k): int(v) for k, v in class_totals.items()},
        "selected_counts": {str(k): int(v) for k, v in selected_counts.items()},
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "patience": int(patience),
        "seed": int(seed),
        "calibrate": bool(CALIBRATE),
        "train_acc": float(train_acc),
        "test_acc": float(test_acc),
        "temperature": None if optimal_temperature is None else float(optimal_temperature),
        "extra_info": extra_info,
    }

    info_txt_path = os.path.join(output_dir, file_prefix + "_info.txt")
    with open(info_txt_path, "w") as f:
        f.write("Expert Model Training Information\n")
        f.write("=" * 60 + "\n")
        for key in [
            "dataset", "mode", "file_prefix", "training_samples_selected", "test_samples",
            "validation_samples", "n_classes", "input_dim", "epochs", "batch_size",
            "lr", "patience", "seed", "calibrate", "train_acc", "test_acc", "temperature"
        ]:
            f.write("{}: {}\n".format(key, info[key]))
        f.write("class_levels: {}\n".format(info["class_levels"]))
        f.write("class_totals: {}\n".format(info["class_totals"]))
        f.write("selected_counts: {}\n".format(info["selected_counts"]))
        f.write("extra_info: {}\n".format(info["extra_info"]))
        f.write("=" * 60 + "\n")

    info_json_path = os.path.join(output_dir, file_prefix + "_info.json")
    with open(info_json_path, "w") as f:
        json.dump(info, f, indent=2)

    print("Training information saved to: {}".format(info_txt_path))
    print("Model saved to: {}".format(model_path))

    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train expert model(s) for soft constraint generation")
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name (e.g., mnist, fmnist, reuters, cifar10, mnist_sub_3, etc.)')
    parser.add_argument('--mode', type=str, required=True, choices=['single', 'multi'],
                        help='Expert setting: single or multi')

    # single mode
    parser.add_argument('--expert_lv', type=float, default=None,
                        help='Single-expert training level in (0,1]')

    # multi mode
    parser.add_argument('--n_experts', type=int, default=None,
                        help='Number of complementary experts for multi mode (must be >=2)')
    parser.add_argument('--high_expert_lv', type=float, default=None,
                        help='High level for familiar classes in multi mode')
    parser.add_argument('--low_expert_lv', type=float, default=None,
                        help='Low level for unfamiliar classes in multi mode')

    # train config
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    args = parser.parse_args()

    if args.mode == 'single':
        if args.expert_lv is None:
            raise ValueError("single mode requires --expert_lv")
        if not (0 < args.expert_lv <= 1):
            raise ValueError("--expert_lv must be in (0, 1]")
    elif args.mode == 'multi':
        if args.n_experts is None or args.high_expert_lv is None or args.low_expert_lv is None:
            raise ValueError("multi mode requires --n_experts --high_expert_lv --low_expert_lv")
        if args.n_experts < 2:
            raise ValueError("--n_experts must be >= 2 for multi mode")
        if not (0 < args.low_expert_lv <= 1):
            raise ValueError("--low_expert_lv must be in (0, 1]")
        if not (0 < args.high_expert_lv <= 1):
            raise ValueError("--high_expert_lv must be in (0, 1]")
        if args.low_expert_lv > args.high_expert_lv:
            raise ValueError("--low_expert_lv must be <= --high_expert_lv")

    set_all_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device: {}".format(device))
    print("Calibration is fixed to True by design.")

    X_train_cpu, y_train_cpu, X_test_cpu, y_test_cpu, X_val_cpu, y_val_cpu = load_dataset_with_val(args.dataset)
    labels = sorted_unique_labels(y_train_cpu)
    n_classes = len(labels)
    input_dim = np.prod(X_train_cpu.shape[1:])

    ensure_dir(EXPERT_MODELS_DIR)

    if args.mode == 'single':
        level_str = format_level(args.expert_lv)
        file_prefix = 'expert_{}_lv{}'.format(args.dataset, level_str)
        class_levels = build_single_class_levels(labels, args.expert_lv)
        train_and_save_one_expert(
            dataset_name=args.dataset,
            mode='single',
            output_dir=EXPERT_MODELS_DIR,
            file_prefix=file_prefix,
            X_train_cpu=X_train_cpu,
            y_train_cpu=y_train_cpu,
            X_test_cpu=X_test_cpu,
            y_test_cpu=y_test_cpu,
            X_val_cpu=X_val_cpu,
            y_val_cpu=y_val_cpu,
            n_classes=n_classes,
            input_dim=input_dim,
            class_levels=class_levels,
            seed=args.seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            device=device,
            extra_info={
                'expert_level': float(args.expert_lv)
            },
        )

    else:
        assignments = build_multi_assignments(labels, args.n_experts, seed=args.seed)
        high_str = format_level(args.high_expert_lv)
        low_str = format_level(args.low_expert_lv)
        group_dir_name = '{}_{}_{}_{}'.format(args.dataset, args.n_experts, high_str, low_str)
        group_dir = os.path.join(EXPERT_MODELS_DIR, group_dir_name)
        ensure_dir(group_dir)

        group_summary = {
            'dataset': args.dataset,
            'mode': 'multi',
            'n_experts': int(args.n_experts),
            'n_classes': int(n_classes),
            'labels': [int(v) for v in labels],
            'high_expert_lv': float(args.high_expert_lv),
            'low_expert_lv': float(args.low_expert_lv),
            'group_dir': group_dir_name,
            'experts': []
        }

        print("\nComplementary unfamiliar-class assignments:")
        for assignment in assignments:
            print(
                "  Expert {} -> unfamiliar classes: {} | familiar classes: {}".format(
                    assignment['expert_index'],
                    assignment['unfamiliar_classes'],
                    assignment['familiar_classes'],
                )
            )

        for assignment in assignments:
            expert_idx = assignment['expert_index']
            class_levels = build_multi_class_levels(
                labels=labels,
                unfamiliar_classes=assignment['unfamiliar_classes'],
                high_lv=args.high_expert_lv,
                low_lv=args.low_expert_lv,
            )
            file_prefix = 'expert_{}'.format(expert_idx)
            info = train_and_save_one_expert(
                dataset_name=args.dataset,
                mode='multi',
                output_dir=group_dir,
                file_prefix=file_prefix,
                X_train_cpu=X_train_cpu,
                y_train_cpu=y_train_cpu,
                X_test_cpu=X_test_cpu,
                y_test_cpu=y_test_cpu,
                X_val_cpu=X_val_cpu,
                y_val_cpu=y_val_cpu,
                n_classes=n_classes,
                input_dim=input_dim,
                class_levels=class_levels,
                seed=args.seed + expert_idx - 1,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                patience=args.patience,
                device=device,
                extra_info={
                    'expert_index': int(expert_idx),
                    'unfamiliar_classes': [int(v) for v in assignment['unfamiliar_classes']],
                    'familiar_classes': [int(v) for v in assignment['familiar_classes']],
                    'high_expert_lv': float(args.high_expert_lv),
                    'low_expert_lv': float(args.low_expert_lv),
                },
            )
            group_summary['experts'].append(info)

        summary_path = os.path.join(group_dir, 'multi_expert_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(group_summary, f, indent=2)
        print("Multi-expert summary saved to: {}".format(summary_path))

    print("\n" + "=" * 60)
    print("Expert training completed successfully!")
    print("=" * 60 + "\n")
