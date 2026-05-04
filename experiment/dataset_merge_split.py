import argparse
import hashlib
import math
from pathlib import Path

# Run this script from the "experiment" directory.
# Only large files that need splitting for GitHub are listed here.

RCV1_PART_COUNT = 16

TARGETS = {
    "cifar10": [
        ("dataset/cifar10/cifar10_pretrained_dataset.pkl", 2),
    ],
    "cifar100": [
        ("dataset/cifar100/cifar100_pretrained_dataset.pkl", 2),
    ],
    "reuters": [
        ("dataset/reuters/reutersidf10k_train.npy", 2),
        ("dataset/reuters/reutersidf10k_test.npy", 2),
    ],
    "rcv1": [
        ("dataset/rcv1/rcv1_dataset.pkl", RCV1_PART_COUNT),
    ],
}


def md5sum(path):
    if not path.exists():
        return None
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def split_file(path, part_count):
    if not path.exists():
        raise FileNotFoundError("Missing file: {}".format(path))

    file_size = path.stat().st_size
    part_size = int(math.ceil(float(file_size) / float(part_count)))

    print("Splitting {} ({:.2f} MiB) into {} parts".format(path, file_size / (1024.0 ** 2), part_count))
    with path.open("rb") as f:
        for i in range(1, part_count + 1):
            part_path = Path("{}.part{}".format(path, i))
            with part_path.open("wb") as pf:
                pf.write(f.read(part_size))
            print("  wrote {} ({:.2f} MiB)".format(part_path, part_path.stat().st_size / (1024.0 ** 2)))


def merge_file(path, part_count):
    path.parent.mkdir(parents=True, exist_ok=True)

    print("Merging {} parts into {}".format(part_count, path))
    with path.open("wb") as out:
        for i in range(1, part_count + 1):
            part_path = Path("{}.part{}".format(path, i))
            if not part_path.exists():
                raise FileNotFoundError("Missing part file: {}".format(part_path))
            with part_path.open("rb") as pf:
                out.write(pf.read())
            print("  merged {}".format(part_path))
    print("  wrote {} ({:.2f} MiB)".format(path, path.stat().st_size / (1024.0 ** 2)))


def iter_targets(dataset):
    if dataset == "all":
        for dataset_name, items in TARGETS.items():
            for rel_path, part_count in items:
                yield dataset_name, Path(rel_path), part_count
    else:
        if dataset not in TARGETS:
            valid = ", ".join(["all"] + sorted(TARGETS))
            raise ValueError("Unknown dataset '{}'. Valid choices: {}".format(dataset, valid))
        for rel_path, part_count in TARGETS[dataset]:
            yield dataset, Path(rel_path), part_count


def main():
    parser = argparse.ArgumentParser(description="Split/merge large processed dataset files.")
    parser.add_argument("action", choices=["split", "merge", "verify"])
    parser.add_argument("dataset", nargs="?", default="all", choices=["all"] + sorted(TARGETS))
    args = parser.parse_args()

    for dataset_name, path, part_count in iter_targets(args.dataset):
        print("\n[{}] {}".format(dataset_name, path))

        if args.action == "split":
            split_file(path, part_count)
        elif args.action == "merge":
            merge_file(path, part_count)
        elif args.action == "verify":
            checksum = md5sum(path)
            if checksum is None:
                print("  missing: {}".format(path))
            else:
                print("  md5: {}".format(checksum))


if __name__ == "__main__":
    main()
