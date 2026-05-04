# Uncertainty-Aware Probabilistic Constrained Clustering from Entangled Pairwise Supervision

This repository provides the implementation of **ECI-PP** for the paper _"Uncertainty-Aware Probabilistic Constrained Clustering from Entangled Pairwise Supervision"_. The code supports probabilistic pairwise constraints generated from fallible expert models, including single-expert and multi-expert settings, optional stochastic corruption, and several DCC/probabilistic-pairwise baselines.

The main method, **Estimator--Corrector--Integrator ProbPair (ECI-PP)**, builds on ProbPair and refines entangled pairwise supervision through out-of-fold belief estimation, expert-specific correction, reliability-aware screening, and Bayesian-confidence integration. The repository is intended to help users run ECI-PP or adapt the provided scripts to their own probabilistic constrained clustering experiments.

---

## Setup

Create the conda environment from the provided file:

```bash
conda env create -f environment.yml
conda activate ecipp
```

The environment name can be changed. If you use the bash scripts, update the `conda activate` line to match your local environment.

Run commands from the `experiment/` directory unless you modify the relative paths.

---

## Data preparation

The processed datasets are not stored as full files in the repository. After downloading the repository and the dataset slices, reconstruct the datasets with:

```bash
cd experiment
python dataset_merge_split.py merge
```

The reconstructed files should appear under `experiment/dataset/`. The loaders in `lib/loadData.py` expect this directory structure.

Common dataset names used by the scripts are:

```text
mnist, fmnist, reuters, cifar10, cifar100, stl10, imagenet10, rcv1
```

The default embedding dimension is `D=10` for most datasets and `D=20` for `cifar100`.

---

## Repository layout

The main folders are:

```text
experiment/   runnable scripts, data folder, pretrained weights, generated constraints, logs
lib/          data loading, constraint generation, expert models, utility functions
model/        ECI-PP and baseline model implementations
```

Important entry points in `experiment/`:

```text
tool_pretrain_sphere.py      pretrain sphere-style autoencoders for ECI-PP/ProbPair/SpherePair
tool_pretrain_sdae.py        pretrain SDAE weights for CIDEC
tool_train_expert.py         train simulated expert classifiers
tool_createCons.py           generate probabilistic pairwise constraints
run_model_ECI_BCProb_Kmeans.py
run_model_Prob_Kmeans.py
run_model_Sphere_Kmeans.py
run_model_CIDEC.py
run_model_VanillaDCC.py
run_model_VolMaxDCC.py
```

The `Adv_*` scripts are convenience scripts for preparing common resources:

```text
Adv_job_pretrain          pretrain autoencoders
Adv_job_train_experts     train simulated experts
Adv_finetunes             prepare validation-selected baseline hyperparameters
```

---

## Quick demo

A compact single-expert demo is provided:

```bash
cd experiment
bash demo_single_expert
```

By default, it runs ECI-PP on `reuters` with a single expert, `expert_lv=0.01`, corruption probability `0.3`, and `consIndex=9` corresponding to the 9k-constraint setting used in the paper-style setup. The script trains missing expert/pretrain resources, generates soft constraints, and runs ECI-PP. Selected baselines can be enabled by changing the flags near the top of the demo script.

---

## Typical workflow

A normal experiment has four steps.

### 1. Pretrain autoencoders

For all default datasets:

```bash
cd experiment
bash Adv_job_pretrain
```

For one dataset:

```bash
python tool_pretrain_sphere.py --dataset reuters --dim 10
python tool_pretrain_sdae.py    --dataset reuters --dim 10
```

ECI-PP, ProbPair, Weighted ProbPair, and SpherePair use `tool_pretrain_sphere.py`. CIDEC uses `tool_pretrain_sdae.py`.

### 2. Train simulated experts

For the default expert settings:

```bash
cd experiment
bash Adv_job_train_experts
```

For one single expert:

```bash
python tool_train_expert.py --dataset reuters --mode single --expert_lv 0.01
```

For one multi-expert setting:

```bash
python tool_train_expert.py \
  --dataset reuters \
  --mode multi \
  --n_experts 3 \
  --high_expert_lv 0.1 \
  --low_expert_lv 0.0001
```

Expert models are stored under `experiment/expert_models/`.

### 3. Prepare baseline tuning records

Some baselines use validation-selected hyperparameters. To prepare the default tuning records:

```bash
cd experiment
bash Adv_finetunes
```

The records are written under `experiment/exp_finetune/`. ECI-PP itself uses a shared default configuration and does not require this tuning step.

### 4. Generate constraints and run a model

For a single-expert ECI-PP run:

```bash
python tool_createCons.py \
  --dataset reuters \
  --consRule soft \
  --set train \
  --orig_num 1000 \
  --extra_num 9000 \
  --J 10 \
  --modelVersion ECI_BCProb_Kmeans_Pretrain \
  --expName demo-single \
  --expert_lv 0.01 \
  --corruption_prob 0.3

python run_model_ECI_BCProb_Kmeans.py \
  --dataset reuters \
  --consRule soft \
  --consIndex 9 \
  --expName demo-single \
  --expert_lv 0.01 \
  --use_pretrain True \
  --dim 10
```

The same `--expName`, `--dataset`, constraint rule, and expert setting must be used when generating constraints and when running the model. The `--modelVersion` argument controls where constraints are saved, so it must match the runner/model being used.

---

## Model runners and `modelVersion`

Use the following pairs when generating constraints and running models:

| Method | Runner | `modelVersion` |
|---|---|---|
| ECI-PP | `run_model_ECI_BCProb_Kmeans.py` | `ECI_BCProb_Kmeans_Pretrain` / `ECI_BCProb_Kmeans_noPretrain` |
| ProbPair | `run_model_Prob_Kmeans.py --weighted 0` | `Prob_Kmeans_Pretrain` / `Prob_Kmeans_noPretrain` |
| Weighted ProbPair | `run_model_Prob_Kmeans.py --weighted 1` | `Weighted_Prob_Kmeans_Pretrain` / `Weighted_Prob_Kmeans_noPretrain` |
| SpherePair | `run_model_Sphere_Kmeans.py` | `Sphere_Kmeans_Pretrain` / `Sphere_Kmeans_noPretrain` |
| CIDEC | `run_model_CIDEC.py` | `CIDEC_Pretrain` / `CIDEC_noPretrain` |
| VanillaDCC | `run_model_VanillaDCC.py` | `VanillaDCC` |
| VolMaxDCC | `run_model_VolMaxDCC.py` | `VolMaxDCC` |

For `Pretrain` variants, make sure the corresponding pretrained weights exist for the selected dataset and dimension.

---

## Multi-expert example

Use `--multi_expert_spec` instead of `--expert_lv`:

```bash
python tool_createCons.py \
  --dataset reuters \
  --consRule soft \
  --set train \
  --orig_num 1000 \
  --extra_num 9000 \
  --J 10 \
  --modelVersion ECI_BCProb_Kmeans_Pretrain \
  --expName demo-multi \
  --multi_expert_spec "(3,0.1,0.0001)" \
  --save_expert_id True \
  --corruption_prob 0.3

python run_model_ECI_BCProb_Kmeans.py \
  --dataset reuters \
  --consRule soft \
  --consIndex 3 \
  --expName demo-multi \
  --multi_expert_spec "(3,0.1,0.0001)" \
  --use_pretrain True \
  --dim 10
```

For expert-aware baseline variants, the runners read validation-selected `alpha` values from `experiment/exp_finetune/` when available.

---

## Outputs

All experiment outputs are placed under:

```text
experiment/exp_{expName}/
```

Common subdirectories are:

```text
lab_{modelVersion}/savedCons/...          generated training constraints
lab_{modelVersion}/savedCons_test/...     generated diagnostic constraints
lab_{modelVersion}/{dataset}/soft/...     logs and result CSV files
pretrained_sphere_models/                 angular SDAE pretrained weights
pretrained_sdae_models/                   SDAE pretrained weights
expert_models/                            simulated expert classifiers
exp_finetune/                             baseline tuning records
```

Final clustering metrics are written as CSV files in the corresponding `lab_{modelVersion}` result directory.

---

## Naming note

The paper names the final learner in ECI-PP the **Integrator**. Earlier development used the internal name `User` for this component. Some internal variables or diagnostic fields may still contain `user`; in this codebase, these fields refer to the Integrator component in the paper.
