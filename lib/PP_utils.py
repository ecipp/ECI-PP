# lib/PP_utils.py
# -*- coding: utf-8 -*-

import os
import math
import csv
import numpy as np

import torch
import torch.nn.functional as F
from torch.autograd import Variable

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

from lib.utils import acc

from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import fastcluster
from scipy.cluster.hierarchy import fcluster


def build_mlp(layers, activation="relu", dropout=0.0):
    net = []
    for i in range(1, len(layers)):
        net.append(torch.nn.Linear(layers[i - 1], layers[i]))
        if i < len(layers) - 1:
            if activation == "relu":
                net.append(torch.nn.ReLU())
            elif activation == "sigmoid":
                net.append(torch.nn.Sigmoid())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            if dropout and dropout > 0:
                net.append(torch.nn.Dropout(dropout))
    return torch.nn.Sequential(*net)


def compute_auroc_ap_np(y_true_np, y_score_np):
    y_true_np = np.asarray(y_true_np).astype(np.int32).reshape(-1)
    y_score_np = np.asarray(y_score_np).astype(np.float64).reshape(-1)
    mask = np.isfinite(y_score_np)
    y_true_np = y_true_np[mask]
    y_score_np = y_score_np[mask]
    n_total = int(y_true_np.shape[0])
    n_pos = int(y_true_np.sum())
    n_neg = n_total - n_pos
    if n_total == 0 or n_pos == 0 or n_neg == 0:
        return float('nan'), float('nan'), n_pos, n_total

    order = np.argsort(y_score_np, kind="mergesort")
    s_sorted = y_score_np[order]
    y_sorted = y_true_np[order]
    ranks = np.empty(n_total, dtype=np.float64)
    rank_ids = np.arange(1, n_total + 1, dtype=np.float64)
    i = 0
    while i < n_total:
        j = i
        while (j + 1 < n_total) and (s_sorted[j + 1] == s_sorted[i]):
            j += 1
        ranks[i:j + 1] = rank_ids[i:j + 1].mean()
        i = j + 1
    pos_ranks_sum = ranks[y_sorted == 1].sum()
    U = pos_ranks_sum - (n_pos * (n_pos + 1) / 2.0)
    auroc = float(U / (n_pos * n_neg))

    desc = np.argsort(-y_score_np, kind="mergesort")
    y_desc = y_true_np[desc]
    tp = np.cumsum(y_desc == 1)
    fp = np.cumsum(y_desc == 0)
    precision = tp / np.maximum(tp + fp, 1)
    ap = float(precision[y_desc == 1].sum() / max(n_pos, 1))
    return auroc, ap, n_pos, n_total


def softclip01(x, tau):
    tau = float(tau)
    return (F.softplus(tau * x) - F.softplus(tau * (x - 1.0))) / tau


def _get_latent_optional_head(model, X, normalize=True, head=None):
    """
    Compatibility helper:
      - New models may support model._get_latent(X, normalize=..., head=...)
      - Old models support model._get_latent(X, normalize=...)
    """
    if head is None:
        return model._get_latent(X, normalize=normalize)

    try:
        return model._get_latent(X, normalize=normalize, head=head)
    except TypeError:
        # old signature without head
        return model._get_latent(X, normalize=normalize)


def visualize_3d_sphere(
    model,
    X,
    y,
    epoch=None,
    train_ACC=None,
    num_samples=4000,
    num_cons=200,
    save_path="3d_sphere.png",
    stage="embedding",
    mergedCons=None,
    show_legend=True,
    head=None,   # NEW (optional), keeps backward compatibility
):
    """
    3D sphere visualization of embedding vectors, only available when z_dim=3
    Fully backward-compatible in terms of arguments (model is explicit here).

    Args:
        model: BCProbPair instance (original 'self')
        X: torch.Tensor [N, D]
        y: np.ndarray / list / torch.Tensor, labels for visualization
        epoch, train_ACC: kept for compatibility
        num_samples: number of points to sample for plotting
        num_cons: number of constraints to draw
        save_path: base save path;
        stage: "embedding" or "assign"
        mergedCons: torch.Tensor [M, 3] with (idx1, idx2, soft_label)
        show_legend: whether to show legend
        head: optional, for multi-head models (e.g., "A","B","mean")
    """
    model.eval()

    if torch.is_tensor(y):
        y_np_all = y.detach().cpu().numpy()
    else:
        y_np_all = np.asarray(y)

    indices = np.random.choice(X.size(0), min(num_samples, X.size(0)), replace=False)
    device = X.device
    subset_X = X[indices].float().to(device)

    subset_y = y_np_all[indices].astype(np.int64)

    unique_labels = np.unique(y_np_all)
    n_classes = len(unique_labels)

    has_class_999 = (999 in unique_labels)

    # Build label mapping and colormap
    if has_class_999:
        from matplotlib.colors import ListedColormap

        tab10_colors = plt.get_cmap("tab10").colors
        red_color = (1.0, 0.0, 0.0, 1.0)

        # Avoid one tab10 color index to keep red distinct
        available_colors = [tab10_colors[i] for i in range(10) if i != 3]

        color_list = []
        label_to_idx = {}
        idx = 0
        non_999_color_idx = 0
        for label in unique_labels:
            if label == 999:
                color_list.append(red_color)
                label_to_idx[label] = idx
            else:
                color_list.append(available_colors[non_999_color_idx % len(available_colors)])
                label_to_idx[label] = idx
                non_999_color_idx += 1
            idx += 1
        cmap = ListedColormap(color_list)
    else:
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        cmap = plt.get_cmap("tab10", n_classes)

    subset_y_mapped = np.array([label_to_idx[label] for label in subset_y])

    with torch.no_grad():
        z_normalized = _get_latent_optional_head(model, subset_X, normalize=True, head=head).detach().cpu().numpy()

    centroid = np.mean(z_normalized, axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-12)

    if stage == "assign":
        W = model.W
        W_normalized = F.normalize(W.clone().detach(), p=2, dim=1).cpu().numpy()

    norm = BoundaryNorm(boundaries=np.arange(-0.5, n_classes + 0.5, 1), ncolors=n_classes)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_box_aspect([1, 1, 1])

    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x_sphere, y_sphere, z_sphere, color="cyan", alpha=0.1, rstride=5, cstride=5)
    ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color="gray", alpha=0.3, linewidth=0.5)

    # camera view based on centroid
    azim = np.degrees(np.arctan2(centroid[1], centroid[0]))
    elev = np.degrees(np.arcsin(centroid[2]))
    ax.view_init(elev=elev, azim=azim)

    azim_rad = np.radians(azim)
    elev_rad = np.radians(elev)

    view_direction = np.array(
        [
            np.cos(elev_rad) * np.cos(azim_rad),
            np.cos(elev_rad) * np.sin(azim_rad),
            np.sin(elev_rad),
        ]
    )

    dot_products = np.dot(z_normalized, view_direction)
    front_mask = dot_products >= 0
    back_mask = ~front_mask

    ax.scatter(
        z_normalized[front_mask, 0],
        z_normalized[front_mask, 1],
        z_normalized[front_mask, 2],
        c=subset_y_mapped[front_mask],
        cmap=cmap,
        norm=norm,
        s=10,
        alpha=1,
        marker=".",
    )
    ax.scatter(
        z_normalized[back_mask, 0],
        z_normalized[back_mask, 1],
        z_normalized[back_mask, 2],
        c=subset_y_mapped[back_mask],
        cmap=cmap,
        norm=norm,
        s=10,
        alpha=0.2,
        marker=".",
    )

    # draw constraints
    if mergedCons is not None:
        if torch.is_tensor(mergedCons):
            mergedCons_local = mergedCons
        else:
            mergedCons_local = torch.as_tensor(mergedCons)

        indices1 = mergedCons_local[:, 0].long()
        indices2 = mergedCons_local[:, 1].long()
        soft_values = mergedCons_local[:, 2]

        px1 = X[indices1].float().to(device)
        px2 = X[indices2].float().to(device)

        with torch.no_grad():
            z1_normalized = _get_latent_optional_head(model, px1, normalize=True, head=head).detach().cpu().numpy()
            z2_normalized = _get_latent_optional_head(model, px2, normalize=True, head=head).detach().cpu().numpy()

        num_constraints = min(num_cons, mergedCons_local.shape[0])

        from matplotlib.colors import LinearSegmentedColormap
        cmap_constraint = LinearSegmentedColormap.from_list("blue_red", ["blue", "red"])

        for i in range(num_constraints):
            point1 = z1_normalized[i]
            point2 = z2_normalized[i]
            soft_label = float(soft_values[i].item()) if torch.is_tensor(soft_values) else float(soft_values[i])
            color = cmap_constraint(float(1 - soft_label))
            ax.plot(
                [point1[0], point2[0]],
                [point1[1], point2[1]],
                [point1[2], point2[2]],
                color=color,
                linestyle="--",
                linewidth=1,
                alpha=0.3,
            )

    # draw cluster centers
    if stage == "assign":
        for i in range(W_normalized.shape[0]):
            wx, wy, wz = W_normalized[i]
            ax.plot([0, wx], [0, wy], [0, wz], color="black", linewidth=2, linestyle="--")
            ax.scatter(wx, wy, wz, color="black", s=50, marker="o")

    if show_legend:
        from matplotlib.patches import Patch

        legend_elements = []
        for idx, label in enumerate(unique_labels):
            color = cmap(idx)
            legend_elements.append(Patch(facecolor=color, edgecolor="black", label=f"Class {label}"))
        ax.legend(
            handles=legend_elements,
            loc="upper left",
            bbox_to_anchor=(1.05, 1),
            frameon=True,
            fancybox=True,
            shadow=True,
            fontsize=10,
            title="True Labels",
        )

    ax.grid(False)
    ax.set_axis_off()

    if stage == "embedding":
        save_file = save_path.replace(".png", f"_embedding_epoch_{epoch}.png")
    elif stage == "assign":
        save_file = save_path.replace(".png", f"_assign.png")
    else:
        save_file = save_path

    save_file = save_file.replace(".png", ".pdf")
    if show_legend:
        plt.tight_layout()
    plt.savefig(save_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"3D embeddings visualization saved to {save_file}")

    model.train()


def assign_Kmeans(
    model,
    record_log_dir,
    cons_ind1,
    cons_ind2,
    cons_y_soft,
    X,
    y=None,
    test_X=None,
    test_y=None,
    plot_3D_path=None,
    specific_K=None,
    n_init=50,
):
    """
    Same behavior as the original BCProbPair.assign_Kmeans, but as a standalone util.
    Key fix: no hard-coded .to("cuda"); always follow X.device.

    Returns:
        if specific_K is not None:
            final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari, silhouette_score_avg, silhouette_score_std
        else:
            final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari
    """
    list_log = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    print("====================== Use Kmeans to find W for assignments (Soft Constraints) ======================")

    if specific_K is not None:
        model.n_clusters = specific_K
        model.W = torch.nn.Parameter(torch.Tensor(model.n_clusters, model.z_dim))

    device = X.device

    if y is not None and torch.is_tensor(y):
        y_np = y.detach().cpu().numpy()
    elif y is not None:
        y_np = np.asarray(y)
    else:
        y_np = None

    if test_y is not None and torch.is_tensor(test_y):
        test_y_np = test_y.detach().cpu().numpy()
    elif test_y is not None:
        test_y_np = np.asarray(test_y)
    else:
        test_y_np = None

    mergedCons = torch.from_numpy(np.column_stack((cons_ind1, cons_ind2, cons_y_soft)))
    mergedCons = mergedCons.float().to(device)

    silhouette_score_avg = None
    silhouette_score_std = None

    # ============================ try different K ============================ #
    if specific_K is not None:
        print(f"Finding cluster center W with Kmeans for specific_K={specific_K}")
        data = model.encodeBatch(X)
        data_np = data.detach().cpu().numpy()

        sample_size = 5000
        W = model.W

        best_kmeans = None
        best_inertia = float("inf")
        silhouette_scores = []

        sc_n_init = 5
        for i in range(sc_n_init):
            kmeans = KMeans(model.n_clusters, n_init=1)
            y_pred_tmp = kmeans.fit_predict(data_np)
            score = silhouette_score(data_np, y_pred_tmp, sample_size=sample_size)
            silhouette_scores.append(score)

            if kmeans.inertia_ < best_inertia:
                best_inertia = kmeans.inertia_
                best_kmeans = kmeans

            print(
                f"Kmeans run {i+1}/{sc_n_init} for specific_K={specific_K}, inertia: {kmeans.inertia_}, silhouette score: {score:.5f}"
            )

        silhouette_score_avg = float(np.mean(silhouette_scores))
        silhouette_score_std = float(np.std(silhouette_scores))
        print(f"Average Silhouette Score for specific_K={specific_K}: {silhouette_score_avg:.5f}")

        W.data.copy_(torch.Tensor(best_kmeans.cluster_centers_).to(device))
    else:
        # ============================= ground truth K ============================ #
        print("Finding cluster center W with Kmeans")
        data = model.encodeBatch(X)
        data_np = data.detach().cpu().numpy()

        W = model.W
        kmeans = KMeans(model.n_clusters, n_init=n_init)
        y_pred_tmp = kmeans.fit_predict(data_np)
        W.data.copy_(torch.Tensor(kmeans.cluster_centers_).to(device))

    # ============================ Predicting with W ============================ #
    latent = model.encodeBatch(X)
    _, y_pred = model.hard_assign(latent, model.W)
    y_pred = y_pred.detach().cpu().numpy()

    y_soft = cons_y_soft
    # satisfied_cons = model.satisfied_constraints(cons_ind1, cons_ind2, y_soft, y_pred)

    if test_X is not None:
        test_latent = model.encodeBatch(test_X)
        _, test_y_pred = model.hard_assign(test_latent, model.W)
        test_y_pred = test_y_pred.detach().cpu().numpy()
    else:
        test_y_pred = None

    # =============================== record performance ============================== #
    final_acc, final_nmi, final_ari = 0, 0, 0
    if y_np is not None:
        final_acc = acc(y_np, y_pred)
        final_nmi = normalized_mutual_info_score(y_np, y_pred)
        final_ari = adjusted_rand_score(y_np, y_pred)
        print("acc: %.5f, nmi: %.5f, ari:%.5f" % (final_acc, final_nmi, final_ari))
        # print("satisfied constraints: %.5f" % satisfied_cons)
        list_log[4] = final_acc
        list_log[6] = final_nmi
        list_log[8] = final_ari

    test_acc, test_nmi, test_ari = 0, 0, 0
    if test_y_pred is not None and test_y_np is not None:
        test_acc = acc(test_y_np, test_y_pred)
        test_nmi = normalized_mutual_info_score(test_y_np, test_y_pred)
        test_ari = adjusted_rand_score(test_y_np, test_y_pred)
        list_log[5] = test_acc
        list_log[7] = test_nmi
        list_log[9] = test_ari

    # ============================== 3D visual ============================== #
    if plot_3D_path is not None:
        os.makedirs(plot_3D_path, exist_ok=True)
        save_path = os.path.join(plot_3D_path, "3d_sphere.png")
        visualize_3d_sphere(
            model,
            X,
            y_np if y_np is not None else (test_y_np if test_y_np is not None else np.zeros(X.size(0), dtype=int)),
            epoch=None,
            train_ACC=final_acc,
            num_samples=3000,
            num_cons=400,
            save_path=save_path,
            stage="assign",
            mergedCons=mergedCons,
        )

    # ================================ record log ================================ #
    if not os.path.exists(record_log_dir):
        with open(record_log_dir, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                [
                    "epoch",
                    "loss_pairwise_train",
                    "loss_recon_train",
                    "loss_pair_recon_train",
                    "acc_train",
                    "acc_test",
                    "nmi_train",
                    "nmi_test",
                    "ari_train",
                    "ari_test",
                ]
            )

    with open(record_log_dir, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(list_log)

    if specific_K is not None:
        return final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari, silhouette_score_avg, silhouette_score_std
    else:
        return final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari


def assign_Hierarchical(
    model,
    record_log_dir,
    cons_ind1,
    cons_ind2,
    cons_y_soft,
    X,
    y=None,
    test_X=None,
    test_y=None,
    plot_3D_path=None,
    specific_K=None,
    method="ward",
):
    """
    Same behavior as the original BCProbPair.assign_Hierarchical, but as a standalone util.
    Key fix: no hard-coded .to("cuda"); always follow X.device.

    Returns:
        if specific_K is not None:
            final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari, silhouette_score_value
        else:
            final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari
    """
    list_log = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    print("====================== Use Hierarchical Clustering to find W for assignments (Soft Constraints) ======================")

    if specific_K is not None:
        model.n_clusters = specific_K
        model.W = torch.nn.Parameter(torch.Tensor(model.n_clusters, model.z_dim))

    device = X.device

    if y is not None and torch.is_tensor(y):
        y_np = y.detach().cpu().numpy()
    elif y is not None:
        y_np = np.asarray(y)
    else:
        y_np = None

    if test_y is not None and torch.is_tensor(test_y):
        test_y_np = test_y.detach().cpu().numpy()
    elif test_y is not None:
        test_y_np = np.asarray(test_y)
    else:
        test_y_np = None

    mergedCons = torch.from_numpy(np.column_stack((cons_ind1, cons_ind2, cons_y_soft))).float().to(device)

    silhouette_score_value = None

    data = model.encodeBatch(X)
    data_np = data.detach().cpu().numpy()

    print(f"Finding cluster center W with Hierarchical Clustering (method='{method}')...")

    Z = fastcluster.linkage(data_np, method=method)
    labels = fcluster(Z, t=model.n_clusters, criterion="maxclust")

    centers = np.zeros((model.n_clusters, data_np.shape[1]))
    for c in range(model.n_clusters):
        cluster_points = data_np[labels == (c + 1)]
        if len(cluster_points) > 0:
            centers[c] = cluster_points.mean(axis=0)
        else:
            centers[c] = 0

    model.W.data.copy_(torch.Tensor(centers).to(device))

    if specific_K is not None:
        sample_size = min(5000, len(data_np))
        silhouette_score_value = float(silhouette_score(data_np, labels, sample_size=sample_size, random_state=42))
        print(f"Silhouette Score for Hierarchical Clustering (K={specific_K}): {silhouette_score_value:.5f}")

    final_acc, final_nmi, final_ari = 0, 0, 0
    if y_np is not None:
        labels_zero_based = labels - 1
        final_acc = acc(y_np, labels_zero_based)
        final_nmi = normalized_mutual_info_score(y_np, labels_zero_based)
        final_ari = adjusted_rand_score(y_np, labels_zero_based)

        # satisfied_cons = model.satisfied_constraints(cons_ind1, cons_ind2, cons_y_soft, labels_zero_based)
        print("acc: %.5f, nmi: %.5f, ari: %.5f" % (final_acc, final_nmi, final_ari))
        # print("satisfied constraints: %.5f" % satisfied_cons)

        list_log[4] = final_acc
        list_log[6] = final_nmi
        list_log[8] = final_ari

    test_acc, test_nmi, test_ari = 0, 0, 0
    if test_X is not None and test_y_np is not None:
        test_latent = model.encodeBatch(test_X)
        _, test_y_pred = model.hard_assign(test_latent, model.W)
        test_y_pred = test_y_pred.detach().cpu().numpy()

        test_acc = acc(test_y_np, test_y_pred)
        test_nmi = normalized_mutual_info_score(test_y_np, test_y_pred)
        test_ari = adjusted_rand_score(test_y_np, test_y_pred)

        list_log[5] = test_acc
        list_log[7] = test_nmi
        list_log[9] = test_ari

    # ============================== 3D visual ============================== #
    if plot_3D_path is not None:
        os.makedirs(plot_3D_path, exist_ok=True)
        save_path = os.path.join(plot_3D_path, "3d_sphere.png")
        visualize_3d_sphere(
            model,
            X,
            y_np if y_np is not None else (test_y_np if test_y_np is not None else np.zeros(X.size(0), dtype=int)),
            epoch=None,
            train_ACC=final_acc,
            num_samples=2000,
            num_cons=200,
            save_path=save_path,
            stage="assign",
            mergedCons=mergedCons,
        )

    # ================================ record log ================================ #
    if not os.path.exists(record_log_dir):
        with open(record_log_dir, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(
                [
                    "epoch",
                    "loss_pairwise_train",
                    "loss_recon_train",
                    "loss_pair_recon_train",
                    "acc_train",
                    "acc_test",
                    "nmi_train",
                    "nmi_test",
                    "ari_train",
                    "ari_test",
                ]
            )

    with open(record_log_dir, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(list_log)

    if specific_K is not None:
        return final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari, silhouette_score_value
    else:
        return final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari
