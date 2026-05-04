import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import torch.optim as optim
from torch.autograd import Variable
import numpy as np
import os
import math
import csv
from lib.utils import acc
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from torch.nn.utils import clip_grad_norm_
from matplotlib.colors import BoundaryNorm
from sklearn.metrics import silhouette_score
import fastcluster
from scipy.cluster.hierarchy import fcluster


def buildNetwork(layers, activation="relu", dropout=0):
    net = []
    for i in range(1, len(layers)):
        net.append(nn.Linear(layers[i-1], layers[i]))
        if activation == "relu":
            net.append(nn.ReLU())
        elif activation == "sigmoid":
            net.append(nn.Sigmoid())
        if dropout > 0:
            net.append(nn.Dropout(dropout))
    return nn.Sequential(*net)


class ProbPair(nn.Module):
    def __init__(self, input_dim=784, z_dim=10, n_clusters=10,
                 encodeLayer=[400], decodeLayer=[400],
                 activation="relu", dropout=0):
        """
        Args:
            input_dim (int): input dimensionality
            z_dim (int): latent dimensionality
            n_clusters (int): number of clusters
            encodeLayer, decodeLayer: layer sizes
            activation (str): activation for encoder/decoder hidden layers
            dropout (float): dropout rate
        """
        super(self.__class__, self).__init__()
        self.z_dim = z_dim
        self.layers = [input_dim] + encodeLayer + [z_dim]
        self.activation = activation
        self.dropout = dropout
        self.encoder = buildNetwork([input_dim] + encodeLayer, activation=activation, dropout=dropout)
        self.decoder = buildNetwork([z_dim] + decodeLayer, activation=activation, dropout=dropout)
        self._enc_mu = nn.Linear(encodeLayer[-1], z_dim)
        self._dec = nn.Linear(decodeLayer[-1], input_dim)
        self.n_clusters = n_clusters
        self.W = Parameter(torch.Tensor(n_clusters, z_dim))   # just placeholder for cluster centers

        # -----------------------------
        # SigmoidLink params: m in [-1, 1], T > 0
        # We learn unconstrained params and map them to constrained space.
        # -----------------------------
        self.sigmoidlink_min_T = 1e-3  # avoid T->0 causing saturation / exploding gradients

        # init suggestion:
        # m_init = 0.0  (neutral threshold in cos space)
        # T_init = 0.5  (moderate temperature; keeps sigmoid output away from hard 0/1 early)
        m_init = 0.0
        T_init = 0.1

        # unconstrained parameter for m, mapped by tanh -> [-1, 1]
        # atanh(0)=0, so simplest init is 0
        self.m_unconstrained = nn.Parameter(torch.tensor(m_init, dtype=torch.float32))

        # unconstrained parameter for T, mapped by softplus -> (0, +inf)
        # we want: T = softplus(T_unconstrained) + min_T  ~= T_init
        # so set T_unconstrained = softplus^{-1}(T_init - min_T) = log(exp(x)-1)
        x = max(T_init - self.sigmoidlink_min_T, 1e-6)
        T_unconstrained_init = math.log(math.exp(x) - 1.0)
        self.T_unconstrained = nn.Parameter(torch.tensor(T_unconstrained_init, dtype=torch.float32))
    

    def _get_sigmoidlink_mT(self):
        # m in [-1, 1]
        m = torch.tanh(self.m_unconstrained)
        # T > 0
        T = F.softplus(self.T_unconstrained) + self.sigmoidlink_min_T
        return m, T


    # -----------------------------
    # orig latent (normalized)
    # -----------------------------
    def _get_latent(self, x, normalize=False, eps=1e-12):
        h = self.encoder(x)
        z = self._enc_mu(h)
        if normalize:
            z = F.normalize(z, p=2, dim=1, eps=eps)
        return z

    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        pretrained_dict = torch.load(path, map_location=lambda storage, loc: storage)
        model_dict = self.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

    def forward(self, x):
        z = self._get_latent(x, normalize=False)
        z_normalized = F.normalize(z, p=2, dim=1, eps=1e-12)
        h = self.decoder(z_normalized)
        xrecon = self._dec(h)   # decoded vector
        W = self.W  # using W for hard assignment (cluster centers)
        _, y_pred = self.hard_assign(z, W)   # hard assignment 
        return z, xrecon, y_pred

    def hard_assign(self, z, W):
        cosine = F.linear(F.normalize(z), F.normalize(W))
        y_pred = torch.argmax(cosine, dim=1)
        return cosine, y_pred

    # soft constraint pairwise loss: PP
    def pairwise_loss(self, z1, z2, soft_labels, eps=1e-7, weighted=True, mode="cos2_ste_loss", pair_mult=None):
        # 1)
        z1_normalized = F.normalize(z1, p=2, dim=1, eps=eps)
        z2_normalized = F.normalize(z2, p=2, dim=1, eps=eps)

        # 2)
        c_ab = torch.sum(z1_normalized * z2_normalized, dim=1)
        c_ab = c_ab.clamp(-1.0 + eps, 1.0 - eps)

        # =================================================================== #
        # orig ProbPair
        # =================================================================== #
        if mode == "orig":
            # c_ab^+ = max(c_ab, 0)
            c_ab_pos = torch.clamp(c_ab, min=0.0)
            c_ab_pos_sq = c_ab_pos ** 2

            # term1: y * log((c_ab^+)^2 + eps)
            term1 = soft_labels * torch.log(c_ab_pos_sq + eps)

            # term2: (1 - y) * log(1 - (c_ab^+)^2 + eps)
            term2 = (1.0 - soft_labels) * torch.log(1.0 - c_ab_pos_sq + eps)

            constraint_loss = term1 + term2  # no barrier

            if weighted:
                weights = self._compute_confidence_weights(soft_labels, eps)
                per_pair_loss = weights * constraint_loss
                if pair_mult is not None:
                    pair_mult = pair_mult.to(per_pair_loss.device).float()
                    per_pair_loss = per_pair_loss * pair_mult
            else:
                per_pair_loss = constraint_loss
                if pair_mult is not None:
                    pair_mult = pair_mult.to(per_pair_loss.device).float()
                    per_pair_loss = per_pair_loss * pair_mult

            loss = -per_pair_loss.mean()
        
        # =================================================================== #
        # sigmoidlink —— s = sigmoid((cos - m)/T)
        # no dead zone，no STE
        # =================================================================== #
        elif mode == "sigmoidlink":
            m, T = self._get_sigmoidlink_mT()

            # s in (0,1)
            # note: c_ab shape [B], m/T are scalars (broadcast ok)
            logits = (c_ab - m) / T
            s = torch.sigmoid(logits).clamp(eps, 1.0 - eps)

            term1 = soft_labels * torch.log(s)
            term2 = (1.0 - soft_labels) * torch.log(1.0 - s)
            constraint_loss = term1 + term2

            if weighted:
                weights = self._compute_confidence_weights(soft_labels, eps)
                per_pair_loss = weights * constraint_loss
                if pair_mult is not None:
                    pair_mult = pair_mult.to(per_pair_loss.device).float()
                    per_pair_loss = per_pair_loss * pair_mult
            else:
                per_pair_loss = constraint_loss
                if pair_mult is not None:
                    pair_mult = pair_mult.to(per_pair_loss.device).float()
                    per_pair_loss = per_pair_loss * pair_mult

            loss = -per_pair_loss.mean()


        # =================================================================== #
        # cos2_ste_loss
        # =================================================================== #
        elif mode == "cos2_ste_loss":
            # ---- Step 1
            c_ab_pos = torch.clamp(c_ab, min=0.0)
            s_fwd = c_ab_pos ** 2
            s_used = s_fwd.clamp(eps, 1.0 - eps)
            # ---- Step 2
            term1 = soft_labels * torch.log(s_used)
            term2 = (1.0 - soft_labels) * torch.log(1.0 - s_used)
            constraint_bce = term1 + term2 
            # ---- Step 3
            pos_mask = (c_ab >= 0)
            neg_mask = ~pos_mask
            constraint_sur = torch.empty_like(constraint_bce)

            if pos_mask.any():
                constraint_sur[pos_mask] = constraint_bce[pos_mask]
            if neg_mask.any():
                c_neg = c_ab[neg_mask]            # c ∈ (-1, 0)
                y_neg = soft_labels[neg_mask]     # y ∈ [0, 1]
                p = 1                              
                q = 1                              
                constraint_sur[neg_mask] = - y_neg * ((-c_neg) ** (p + 1)) / (p + 1)
                # constraint_sur[neg_mask] = - y_neg * ( (-c_neg) - ((-c_neg)**(p+1))/(p+1) )
                # s_neg = eps + (1 - eps) * (1 - (-c_neg)**q)
                # constraint_sur[neg_mask] = - y_neg * torch.log(s_neg)
            # ---- Step 4: Loss-level STE ----
            constraint_ste = constraint_bce.detach() + (constraint_sur - constraint_sur.detach())
            # ---- Step 5: weighted / unweighted ----
            if weighted:
                weights = self._compute_confidence_weights(soft_labels, eps)
                per_pair_loss = weights * constraint_ste
                if pair_mult is not None:
                    pair_mult = pair_mult.to(per_pair_loss.device).float()
                    per_pair_loss = per_pair_loss * pair_mult
            else:
                per_pair_loss = constraint_ste
                if pair_mult is not None:
                    pair_mult = pair_mult.to(per_pair_loss.device).float()
                    per_pair_loss = per_pair_loss * pair_mult
            # ---- Step 6: Final scalar loss ----
            loss = - per_pair_loss.mean()
        else:
            raise ValueError(f"Unknown pairwise_loss mode: {mode}")

        # NaN check
        if torch.isnan(loss).any():
            print("NaNs detected in pairwise_loss")
            print(f"  mode: {mode}")
            print(f"  c_ab range: [{c_ab.min().item():.4f}, {c_ab.max().item():.4f}]")
            if mode == "orig":
                print(f"  c_ab_pos^2 range: [{c_ab_pos_sq.min().item():.4f}, {c_ab_pos_sq.max().item():.4f}]")

        return loss


    # KL
    def _compute_confidence_weights(self, soft_labels, eps=1e-5, gamma=1.0):
        """
        Compute symmetric confidence weights for soft constraints based on
        normalized Bernoulli KL divergence (numerically stable version).

        Ensures:
            w(0) = 1, w(1) = 1, w(μ) = 0
            0 <= w <= 1
            Robust against NaN/Inf in training.
        """
        # ---- Step 1: baseline μ ----
        mu = torch.mean(soft_labels)
        mu = mu.clamp(1e-3, 1.0 - 1e-3)  # slightly stronger clamp for stability

        # ---- Step 2: clamp y safely ----
        y = soft_labels.clamp(eps, 1.0 - eps)

        # ---- Step 3: compute Bernoulli KL divergence safely ----
        # Use log1p(-x) for numerical stability when x≈0
        kl_div = y * (torch.log(y) - torch.log(mu)) + \
                 (1 - y) * (torch.log1p(-y) - torch.log1p(-mu))

        # ---- Step 4: compute D0, D1, and denominator ----
        D0 = -torch.log1p(-mu)   # == -log(1 - mu)
        D1 = -torch.log(mu)      # == -log(mu)
        denom = (1 - y) * D0 + y * D1

        # ---- Step 5: compute normalized weights ----
        weights = kl_div / (denom + eps)

        # ---- Step 6: remove any NaN / Inf values (replace torch.nan_to_num) ----
        weights = torch.where(torch.isnan(weights), torch.zeros_like(weights), weights)
        weights = torch.where(torch.isinf(weights) & (weights > 0), torch.ones_like(weights), weights)
        weights = torch.where(torch.isinf(weights) & (weights < 0), torch.zeros_like(weights), weights)

        # ---- Step 7: clip to [0,1] range ----
        weights = weights.clamp(0.0, 1.0)

        # gamma = 0.5
        weights = weights ** gamma

        return weights

    # reconstruction loss
    def recon_loss(self, x, xrecon):
        recon_loss = torch.mean((xrecon - x) ** 2)
        return recon_loss

    def encodeBatch(self, X, batch_size=256):
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()
        encoded = []
        was_training = self.training
        self.eval()
        num = X.shape[0]
        num_batch = int(math.ceil(1.0 * X.shape[0] / batch_size))
        for batch_idx in range(num_batch):
            xbatch = X[batch_idx * batch_size: min((batch_idx + 1) * batch_size, num)]
            inputs = Variable(xbatch)
            z = self._get_latent(inputs, normalize=True)
            encoded.append(z.data)
        encoded = torch.cat(encoded, dim=0)
        self.train(was_training)
        return encoded

    def satisfied_constraints(self, cons_ind1, cons_ind2, cons_y_soft, y_pred, threshold=0.5):
        """
        Calculate the satisfaction rate of soft constraints.

        Args:
            cons_ind1, cons_ind2: indices of paired samples in constraints
            cons_y_soft: soft constraint labels (numpy array or tensor)
            y_pred: cluster assignments (numpy array)
            threshold: threshold to determine hard labels from soft labels (default 0.5)

        Returns:
            Satisfaction rate (float)
        """
        if cons_ind1.size == 0 or cons_ind2.size == 0:
            return 1.1  # No constraints to satisfy

        # Convert cons_y_soft to numpy if it's a tensor
        if isinstance(cons_y_soft, torch.Tensor):
            cons_y_soft = cons_y_soft.cpu().numpy()

        count = 0
        satisfied = 0

        for i, (idx1, idx2, soft_label) in enumerate(zip(cons_ind1, cons_ind2, cons_y_soft)):
            count += 1
            # Determine if it's ML or CL based on threshold
            if soft_label >= threshold:  # Must-link
                if y_pred[idx1] == y_pred[idx2]:
                    satisfied += 1
            else:  # Cannot-link
                if y_pred[idx1] != y_pred[idx2]:
                    satisfied += 1

        return float(satisfied) / count

    def predict(self, X, y):
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()
        latent = self.encodeBatch(X)
        W = self.W
        _, y_pred = self.hard_assign(latent, W)
        y_pred = y_pred.data.cpu().numpy()
        y = y.data.cpu().numpy()
        if y is not None:
            final_acc = acc(y, y_pred)
            final_nmi = normalized_mutual_info_score(y, y_pred)
            final_ari = adjusted_rand_score(y, y_pred)
        return final_acc, final_nmi, final_ari

    def merge_constraints(self, cons_ind1, cons_ind2, cons_y_soft):
        """
        Merge constraint triplets and shuffle them.

        Args:
            cons_ind1: first indices
            cons_ind2: second indices
            cons_y_soft: soft constraint labels

        Returns:
            Shuffled constraint triplets as numpy array
        """
        # Stack triplets: (index1, index2, soft_label)
        mergedCons = np.column_stack((cons_ind1, cons_ind2, cons_y_soft))

        # Shuffle
        indices = np.random.permutation(np.arange(mergedCons.shape[0]))
        shuffledMergedCons = mergedCons[indices]

        return shuffledMergedCons

    # draw 3D sphere visualization of embedding vectors, only available when z_dim=3
    def visualize_3d_sphere(self, X, y, epoch=None, train_ACC=None, num_samples=2000, num_cons=200,
                            save_path='3d_sphere.png', stage="embedding", mergedCons=None):
        self.eval()
        indices = np.random.choice(X.size(0), num_samples, replace=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        subset_X = X[indices].float().to(device)
        subset_y = torch.tensor(y[indices], dtype=torch.long).to(device)
        subset_y = subset_y.cpu().numpy()
        n_classes = np.max(y) + 1

        # Get normalized latent representations for the subset
        with torch.no_grad():
            z_normalized = self._get_latent(subset_X, normalize=True).cpu().numpy()

        # Calculate the centroid of all sample points
        centroid = np.mean(z_normalized, axis=0)
        centroid = centroid / np.linalg.norm(centroid)  # Normalize to unit sphere

        # only draw z in embedding stage, draw z and W in assign stage
        if stage == "assign":
            W = self.W
            W_normalized = F.normalize(W.clone().detach().cpu(), p=2, dim=1).numpy()
        cmap = plt.get_cmap('tab10', n_classes)
        norm = BoundaryNorm(boundaries=np.arange(-0.5, n_classes + 0.5, 1), ncolors=n_classes)
        # 3D visualization
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_box_aspect([1, 1, 1])
        u = np.linspace(0, 2 * np.pi, 100)
        v = np.linspace(0, np.pi, 100)
        x_sphere = np.outer(np.cos(u), np.sin(v))
        y_sphere = np.outer(np.sin(u), np.sin(v))
        z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x_sphere, y_sphere, z_sphere, color='cyan', alpha=0.1, rstride=5, cstride=5)
        ax.plot_wireframe(x_sphere, y_sphere, z_sphere, color='gray', alpha=0.3, linewidth=0.5)

        # Rotate view so centroid faces the observer
        azim = np.degrees(np.arctan2(centroid[1], centroid[0]))
        elev = np.degrees(np.arcsin(centroid[2]))
        ax.view_init(elev=elev, azim=azim)

        # Determine front/back based on the rotated view
        z_values = z_normalized[:, 2]
        front_mask = z_values >= 0
        back_mask = z_values < 0
        ax.scatter(z_normalized[front_mask, 0], z_normalized[front_mask, 1], z_normalized[front_mask, 2],
                   c=subset_y[front_mask], cmap=cmap, norm=norm, s=10, alpha=1, marker=".", label='Front')
        ax.scatter(z_normalized[back_mask, 0], z_normalized[back_mask, 1], z_normalized[back_mask, 2],
                   c=subset_y[back_mask], cmap=cmap, norm=norm, s=10, alpha=0.2, marker=".", label='Back')

        # draw constraints - color gradient based on soft constraint strength
        if mergedCons is not None:
            # Convert indices to long type for indexing
            indices1 = mergedCons[:, 0].long()
            indices2 = mergedCons[:, 1].long()
            soft_values = mergedCons[:, 2]

            px1 = X[indices1].float().to(device)
            px2 = X[indices2].float().to(device)

            with torch.no_grad():
                z1_normalized = self._get_latent(px1, normalize=True).cpu().numpy()
                z2_normalized = self._get_latent(px2, normalize=True).cpu().numpy()

            num_constraints = min(num_cons, mergedCons.shape[0])

            from matplotlib.colors import LinearSegmentedColormap
            cmap_constraint = LinearSegmentedColormap.from_list('blue_red', ['blue', 'red'])

            for i in range(num_constraints):
                point1 = z1_normalized[i]
                point2 = z2_normalized[i]
                soft_label = soft_values[i]

                color = cmap_constraint(float(1 - soft_label))
                linestyle = '--'
                alpha = 0.3

                ax.plot([point1[0], point2[0]], [point1[1], point2[1]], [point1[2], point2[2]],
                        color=color, linestyle=linestyle, linewidth=1, alpha=alpha)

        # draw W vectors in assign stage
        if stage == "assign":
            for i in range(W_normalized.shape[0]):
                wx, wy, wz = W_normalized[i]
                ax.plot([0, wx], [0, wy], [0, wz], color='black', linewidth=2, linestyle='--')
                ax.scatter(wx, wy, wz, color='black', s=50, marker='o')

        ax.grid(False)
        ax.set_axis_off()
        # PNG
        if stage == "embedding":
            save_file = save_path.replace('.png', f'_embedding_epoch_{epoch}.png')
        elif stage == "assign":
            save_file = save_path.replace('.png', f'_assign.png')
        # PDF
        save_file = save_file.replace('.png', '.pdf')
        plt.savefig(save_file, dpi=300)
        plt.close()
        print(f'3D embeddings visualization saved to {save_file}')

    def fit(self,
            record_log_dir,
            cons_ind1, cons_ind2, cons_y_soft,  # Use soft constraint triplets
            lam,
            X, y=None,
            lr=0.001,
            batch_size=256,
            epochs=500,
            soft_epochs=100,
            tol=0,
            plot_3D_path=None,
            record_feature_dir=None,
            record_feature_norm=False,
            weighted=True,
            cons_expert_id=None,
            target_expert_id=None,
            expert_alpha=0.1,
            reweight_mode=False,
            pairwise_mode="sigmoidlink"):

        """
        Train the embedding network with soft pairwise constraints on the sphere.
        """
        print("===================== Train a SDAE for clustering-friendly embedding space on Sphere (Soft Constraints) ===================")
        

        # optimizer = optim.Adam(self.parameters(), lr=lr, weight_decay=0)
        
        # -----------------------
        # Optimizer with param groups
        # -----------------------
        link_params = [self.m_unconstrained, self.T_unconstrained]

        # base params: all except link_params
        link_param_ids = {id(p) for p in link_params}
        base_params = [p for p in self.parameters() if id(p) not in link_param_ids]

        lr_link = lr * 10  
        optimizer = optim.Adam(
            [
                {"params": base_params, "lr": lr},
                {"params": link_params, "lr": lr_link},
            ],
            weight_decay=0
        )


        mergedCons = torch.from_numpy(self.merge_constraints(cons_ind1, cons_ind2, cons_y_soft))

        # === Optional: expert-aware reweighting (for multi-expert scheme=3 in runner) ===
        # If reweight_mode=True and cons_expert_id is provided, keep target_expert_id at weight 1.0
        # and down-weight all non-target experts to expert_alpha.
        mergedMult = None
        if reweight_mode and (cons_expert_id is not None) and (target_expert_id is not None):
            cons_expert_id_np = cons_expert_id
            if isinstance(cons_expert_id_np, torch.Tensor):
                cons_expert_id_np = cons_expert_id_np.detach().cpu().numpy()
            cons_expert_id_np = np.asarray(cons_expert_id_np)
            if not (0.0 <= float(expert_alpha) <= 1.0):
                raise ValueError(f"expert_alpha must be in [0, 1], got {expert_alpha}")
            mult_np = np.full((cons_expert_id_np.shape[0],), float(expert_alpha), dtype=np.float32)
            mult_np[cons_expert_id_np == target_expert_id] = 1.0
            mergedMult = torch.from_numpy(mult_np)

        mergedCons = mergedCons.float().to("cuda")  # Note: use float for soft labels
        if mergedMult is not None:
            mergedMult = mergedMult.float().to("cuda")

        mergedCons_num = mergedCons.shape[0]
        mergedCons_num_batch = int(math.ceil(1.0 * mergedCons_num / batch_size))
        X_num = X.shape[0]
        X_batchsize = int(X_num / mergedCons_num_batch)
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()
        if y is not None:
            y = y.cpu().numpy()
        min_loss = 1e10
        last_loss = 1e10
        count_stop = 0

        self.train()

        for epoch in range(epochs):
            final_epoch = epoch
            """
            record log list:
                [   epoch,
                    loss_pairwise_train, loss_recon_train, loss_pair_recon_train,
                    acc_train, acc_test,
                    nmi_train, nmi_test,
                    ari_train, ari_test ]
            """
            list_log = [0,          # epoch
                        0, 0, 0,    # loss_pairwise_train, loss_recon_train, loss_pair_recon_train
                        0, 0,       # acc_train, acc_test
                        0, 0,       # nmi_train, nmi_test
                        0, 0]       # ari_train, ari_test
            if record_feature_norm:
                list_log = [0,          # epoch
                            0, 0, 0,    # loss_pairwise_train, loss_recon_train, loss_pair_recon_train
                            0, 0,       # acc_train, acc_test
                            0, 0,       # nmi_train, nmi_test
                            0, 0,       # ari_train, ari_test
                            0, 0]       # norm_avg, norm_std
            """ record log"""
            list_log[0] = epoch

            # ============================== 3D visualization ============================== #
            if plot_3D_path is not None:
                plot_3D_path = plot_3D_path
                if not os.path.exists(plot_3D_path):
                    os.makedirs(plot_3D_path)
                save_path = os.path.join(plot_3D_path, '3d_sphere.png')
                if epoch in [0, 1, 2, 3, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200, 300, 400, 500, 1000, 1500, 2000]:
                    self.visualize_3d_sphere(X, y, epoch=epoch, train_ACC=None, num_samples=2000, num_cons=200,
                                             save_path=save_path, stage="embedding", mergedCons=mergedCons)

            # ============= lossY train, no batch, record log, check stop training condition, no update ============== #
            self.eval()
            with torch.no_grad():
                px1 = X[mergedCons[:, 0].long()]
                px2 = X[mergedCons[:, 1].long()]
                soft_values = mergedCons[:, 2]
                inputs1 = Variable(px1)
                inputs2 = Variable(px2)
                z1, _, _ = self.forward(inputs1)
                z2, _, _ = self.forward(inputs2)
                px = X
                inputs = Variable(px)
                _, xr, _ = self.forward(inputs)
                # losses (no omega parameter in soft constraint version)
                loss_pairwise_train = self.pairwise_loss(z1, z2, soft_values, weighted=weighted, mode=pairwise_mode, pair_mult=mergedMult)
                loss_recon_train = self.recon_loss(inputs, xr)
                loss_pair_recon_train = loss_pairwise_train + lam * loss_recon_train
                # logs
                list_log[1] = loss_pairwise_train.item()
                list_log[2] = loss_recon_train.item()
                list_log[3] = loss_pair_recon_train.item()
                try:
                    delta_loss = loss_pair_recon_train.item() - min_loss
                    delta = delta_loss / min_loss
                    if loss_pair_recon_train.item() < min_loss:
                        min_loss = loss_pair_recon_train.item()
                    if epoch > soft_epochs and delta < tol:
                        break
                except Exception:
                    pass
            self.train()

            # ============= record norm ============= #
            if record_feature_norm:
                self.eval()
                with torch.no_grad():
                    inputs = Variable(X)
                    z, _, _ = self.forward(inputs)
                    z_norm = torch.norm(z, p=2, dim=1)
                    norm_avg = torch.mean(z_norm).item()
                    norm_std = torch.std(z_norm).item()
                    list_log[10] = norm_avg
                    list_log[11] = norm_std
                self.train()

            # ============================ update network =============================== #
            total_loss_pairwise = 0.0
            total_loss_recon = 0.0

            # shuffle mergedCons
            shuffled_indices = np.random.permutation(mergedCons.shape[0])
            mergedCons = mergedCons[shuffled_indices]
            if mergedMult is not None:
                mergedMult = mergedMult[shuffled_indices]
            shuffled_indices_X = np.random.permutation(X.shape[0])
            X_shuff = X[shuffled_indices_X]

            for cons_batch_idx in range(mergedCons_num_batch):
                px1 = X[mergedCons[cons_batch_idx * batch_size: min(mergedCons_num, (cons_batch_idx + 1) * batch_size), 0].long()]
                px2 = X[mergedCons[cons_batch_idx * batch_size: min(mergedCons_num, (cons_batch_idx + 1) * batch_size), 1].long()]
                soft_values = mergedCons[cons_batch_idx * batch_size: min(mergedCons_num, (cons_batch_idx + 1) * batch_size), 2]
                batch_mult = None
                if mergedMult is not None:
                    batch_mult = mergedMult[cons_batch_idx * batch_size: min(mergedCons_num, (cons_batch_idx + 1) * batch_size)]

                optimizer.zero_grad()
                
                inputs1 = Variable(px1)
                inputs2 = Variable(px2)
                z1, _, _ = self.forward(inputs1)
                z2, _, _ = self.forward(inputs2)
                # pairwise loss (no omega parameter)
                loss_pairwise = self.pairwise_loss(z1, z2, soft_values, weighted=weighted, mode=pairwise_mode, pair_mult=batch_mult)
                if torch.isnan(loss_pairwise):
                    print("loss_pairwise contains NaN")
                # recon loss
                px = X_shuff[cons_batch_idx * X_batchsize: min(X_num, (cons_batch_idx + 1) * X_batchsize)]
                inputs = Variable(px)
                _, xr, _ = self.forward(inputs)
                loss_recon = self.recon_loss(inputs, xr)
                if torch.isnan(loss_recon):
                    print("loss_recon contains NaN")
                # total loss
                loss = loss_pairwise + lam * loss_recon
                loss.backward()
                
                clip_grad_norm_(self.parameters(), max_norm=1)
                optimizer.step()
                
                total_loss_pairwise += loss_pairwise.data * len(inputs1)
                total_loss_recon += loss_recon.data * len(inputs1)
            print("(Embedding) Epoch %d, Pairwise loss Total: %.5f, Recon loss Total: %.5f" %
                  (epoch, float(total_loss_pairwise), float(total_loss_recon)))
            
            # Debug: print m and T values
            if pairwise_mode == "sigmoidlink" and epoch % 10 == 0:
                m_val, T_val = self._get_sigmoidlink_mT()
                print(f"[SigmoidLink] epoch={epoch:04d}  m={m_val.item():+.4f}  T={T_val.item():.4f}")


            # ================================ record log ================================ #
            if record_feature_norm:
                if not os.path.exists(record_log_dir):
                    with open(record_log_dir, "w") as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow(["epoch",
                                         "loss_pairwise_train", "loss_recon_train", "loss_pair_recon_train",
                                         "acc_train", "acc_test",
                                         "nmi_train", "nmi_test",
                                         "ari_train", "ari_test",
                                         "norm_avg", "norm_std"])
            else:
                if not os.path.exists(record_log_dir):
                    with open(record_log_dir, "w") as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow(["epoch",
                                         "loss_pairwise_train", "loss_recon_train", "loss_pair_recon_train",
                                         "acc_train", "acc_test",
                                         "nmi_train", "nmi_test",
                                         "ari_train", "ari_test"])
            with open(record_log_dir, "a") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(list_log)

        # ============================== save feature ============================== #
        if record_feature_dir is not None:
            latent = self.encodeBatch(X).cpu()
            torch.save(latent, record_feature_dir)

        return final_epoch

    #############################################################################
    #                                assign_Kmeans (discard)                    #
    #############################################################################
    def assign_Kmeans(self,
                      record_log_dir,
                      cons_ind1, cons_ind2, cons_y_soft,  # Use soft constraint triplets
                      X, y=None,
                      test_X=None, test_y=None,
                      plot_3D_path=None,
                      specific_K=None,
                      n_init=50):

        """
        record log list:
            [   epoch,
                loss_pairwise_train, loss_recon_train, loss_pair_recon_train,
                acc_train, acc_test,
                nmi_train, nmi_test,
                ari_train, ari_test ]
        """
        list_log = [0,
                    0, 0, 0,
                    0, 0,
                    0, 0,
                    0, 0]

        print("====================== Use Kmeans to find W for assignments (Soft Constraints) ======================")
        # Check if specific_K is provided
        if specific_K is not None:
            self.n_clusters = specific_K
            self.W = Parameter(torch.Tensor(self.n_clusters, self.z_dim))

        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()
        if y is not None:
            y = y.cpu().numpy()
        if test_y is not None:
            test_y = test_y.cpu().numpy()
        mergedCons = torch.from_numpy(self.merge_constraints(cons_ind1, cons_ind2, cons_y_soft))
        mergedCons = mergedCons.float().to("cuda")  # Use float for soft labels
        silhouette_score_avg = None  # Initialize silhouette score value

        if specific_K is not None:
            # ============================ try different K ============================ #
            print(f"Finding cluster center W with Kmeans for specific_K={specific_K}")
            data = self.encodeBatch(X)
            data_np = data.data.cpu().numpy()

            sample_size = 5000
            W = self.W
            best_kmeans = None
            best_inertia = float('inf')
            silhouette_scores = []
            sc_n_init = 5
            for i in range(sc_n_init):
                kmeans = KMeans(self.n_clusters, n_init=1)
                y_pred = kmeans.fit_predict(data_np)
                score = silhouette_score(data_np, y_pred, sample_size=sample_size)
                silhouette_scores.append(score)
                if kmeans.inertia_ < best_inertia:
                    best_inertia = kmeans.inertia_
                    best_kmeans = kmeans
                print(f"Kmeans run {i+1}/{sc_n_init} for specific_K={specific_K}, inertia: {kmeans.inertia_}, silhouette score: {score:.5f}")
            average_score = np.mean(silhouette_scores)
            silhouette_score_avg = average_score
            silhouette_score_std = np.std(silhouette_scores)
            print(f"Average Silhouette Score for specific_K={specific_K}: {silhouette_score_avg:.5f}")
            W.data.copy_(torch.Tensor(best_kmeans.cluster_centers_))
        else:
            # ============================= ground truth K ============================ #
            print("Finding cluster center W with Kmeans")
            data = self.encodeBatch(X)
            data_np = data.data.cpu().numpy()
            W = self.W
            kmeans = KMeans(self.n_clusters, n_init=n_init)
            y_pred = kmeans.fit_predict(data_np)
            W.data.copy_(torch.Tensor(kmeans.cluster_centers_))

        # ============================ Predicting with W ============================ #
        # train set
        latent = self.encodeBatch(X)
        W = self.W
        _, y_pred = self.hard_assign(latent, W)
        y_pred = y_pred.data.cpu().numpy()
        satisfied_cons = self.satisfied_constraints(cons_ind1, cons_ind2, cons_y_soft, y_pred)

        # test set
        if test_X is not None:
            test_latent = self.encodeBatch(test_X)
            W = self.W
            test_y_pred = self.hard_assign(test_latent, W)[1]
            test_y_pred = test_y_pred.data.cpu().numpy()

        # =============================== record performance ============================== #
        # train set
        if y is not None:
            print("acc: %.5f, nmi: %.5f, ari:%.5f" %
                  (acc(y, y_pred), normalized_mutual_info_score(y, y_pred), adjusted_rand_score(y, y_pred)))
            print("satisfied constraints: %.5f" % satisfied_cons)
            final_acc = acc(y, y_pred)
            final_nmi = normalized_mutual_info_score(y, y_pred)
            final_ari = adjusted_rand_score(y, y_pred)
            """record log"""
            list_log[4] = final_acc
            list_log[6] = final_nmi
            list_log[8] = final_ari

        # test set
        if test_X is not None and test_y is not None:
            test_acc = acc(test_y, test_y_pred)
            test_nmi = normalized_mutual_info_score(test_y, test_y_pred)
            test_ari = adjusted_rand_score(test_y, test_y_pred)
            """record log"""
            list_log[5] = test_acc
            list_log[7] = test_nmi
            list_log[9] = test_ari

        # ============================== 3D visual ============================== #
        if plot_3D_path is not None:
            plot_3D_path = plot_3D_path
            if not os.path.exists(plot_3D_path):
                os.makedirs(plot_3D_path)
            save_path = os.path.join(plot_3D_path, '3d_sphere.png')
            self.visualize_3d_sphere(X, y, epoch=None, train_ACC=final_acc, num_samples=3000, num_cons=400,
                                     save_path=save_path, stage="assign", mergedCons=mergedCons)

        # ================================ record log ================================ #
        if not os.path.exists(record_log_dir):
            with open(record_log_dir, "w") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["epoch",
                                 "loss_pairwise_train", "loss_recon_train", "loss_pair_recon_train",
                                 "acc_train", "acc_test",
                                 "nmi_train", "nmi_test",
                                 "ari_train", "ari_test"])
        with open(record_log_dir, "a") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(list_log)

        if specific_K is not None:
            return final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari, silhouette_score_avg, silhouette_score_std
        else:
            return final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari

    #############################################################################
    #                          assign_Hierarchical                              #
    #############################################################################
    def assign_Hierarchical(
        self,
        record_log_dir,
        cons_ind1, cons_ind2, cons_y_soft,  # Use soft constraint triplets
        X, y=None,
        test_X=None, test_y=None,
        plot_3D_path=None,
        specific_K=None,
        method='ward'     # can change to other linkage methods, such as 'single', 'complete', 'average', etc.
    ):
        # Log list: [epoch, loss_pairwise_train, loss_recon_train, loss_pair_recon_train,
        #           acc_train, acc_test, nmi_train, nmi_test, ari_train, ari_test]
        list_log = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

        print("====================== Use Hierarchical Clustering to find W for assignments (Soft Constraints) ======================")

        # If specific_K is specified, override self.n_clusters
        if specific_K is not None:
            self.n_clusters = specific_K
            self.W = Parameter(torch.Tensor(self.n_clusters, self.z_dim))

        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()

        # If y/test_y is not None, convert to numpy for subsequent evaluation
        if y is not None:
            y = y.cpu().numpy()
        if test_y is not None:
            test_y = test_y.cpu().numpy()

        # Only used to record the proportion of satisfied constraints
        mergedCons = torch.from_numpy(self.merge_constraints(cons_ind1, cons_ind2, cons_y_soft)).float()
        if use_cuda:
            mergedCons = mergedCons.cuda()

        silhouette_score_value = None  # Initialize silhouette score

        # ============== 1) Encode the training set to obtain low-dimensional representations ==============
        data = self.encodeBatch(X)
        data_np = data.data.cpu().numpy()

        # ============== 2) Use hierarchical clustering to obtain cluster labels ==============
        print(f"Finding cluster center W with Hierarchical Clustering (method='{method}')...")

        # Calculate linkage matrix
        Z = fastcluster.linkage(data_np, method=method)
        # Specify to divide into self.n_clusters clusters
        labels = fcluster(Z, t=self.n_clusters, criterion='maxclust')  # labels range from 1 to self.n_clusters

        # ============== 3) Calculate cluster centers and update model parameter W ==============
        centers = np.zeros((self.n_clusters, data_np.shape[1]))
        for c in range(self.n_clusters):
            cluster_points = data_np[labels == (c + 1)]
            # If there are empty clusters, simple handling can be done; here it is assumed that empty clusters do not occur or can be skipped
            if len(cluster_points) > 0:
                centers[c] = cluster_points.mean(axis=0)
            else:
                centers[c] = 0  # Or randomly initialize a center

        self.W.data.copy_(torch.Tensor(centers))  # Update network parameters

        # If specific_K is specified, calculate Silhouette Score as a simple reference
        if specific_K is not None:
            sample_size = min(5000, len(data_np))  # Use up to 5000 samples to compute silhouette
            silhouette_score_value = silhouette_score(data_np, labels, sample_size=sample_size, random_state=42)
            print(f"Silhouette Score for Hierarchical Clustering (K={specific_K}): {silhouette_score_value:.5f}")

        # ============== 4) Predict on the training set, calculate metrics + constraint satisfaction ==============
        # Use Partition S (cluster labels directly generated by hierarchical clustering) to calculate training set metrics
        final_acc, final_nmi, final_ari = 0, 0, 0
        if y is not None:
            # Convert labels (1~K) to 0~K-1
            labels_zero_based = labels - 1
            final_acc = acc(y, labels_zero_based)
            final_nmi = normalized_mutual_info_score(y, labels_zero_based)
            final_ari = adjusted_rand_score(y, labels_zero_based)
            satisfied_cons = self.satisfied_constraints(cons_ind1, cons_ind2, cons_y_soft, labels_zero_based)
            print("acc: %.5f, nmi: %.5f, ari: %.5f" % (final_acc, final_nmi, final_ari))
            print("satisfied constraints: %.5f" % satisfied_cons)
            list_log[4] = final_acc
            list_log[6] = final_nmi
            list_log[8] = final_ari

        # ============== 5) Predict on the test set (if provided) ==============
        test_acc, test_nmi, test_ari = 0, 0, 0
        if test_X is not None and test_y is not None:
            # Assign test set samples using centroids W
            test_latent = self.encodeBatch(test_X)
            _, test_y_pred = self.hard_assign(test_latent, self.W)
            test_y_pred = test_y_pred.data.cpu().numpy()
            test_acc = acc(test_y, test_y_pred)
            test_nmi = normalized_mutual_info_score(test_y, test_y_pred)
            test_ari = adjusted_rand_score(test_y, test_y_pred)
            list_log[5] = test_acc
            list_log[7] = test_nmi
            list_log[9] = test_ari

        # ============== 6) Optional 3D visualization ==============
        if plot_3D_path is not None:
            if not os.path.exists(plot_3D_path):
                os.makedirs(plot_3D_path)
            save_path = os.path.join(plot_3D_path, '3d_sphere.png')
            # Note: self.z_dim must be 3 to plot a 3D sphere
            self.visualize_3d_sphere(X, y, epoch=None, train_ACC=final_acc, num_samples=2000,
                                     num_cons=200, save_path=save_path, stage="assign", mergedCons=mergedCons)

        # ============== 7) Log records to CSV ==============
        if not os.path.exists(record_log_dir):
            with open(record_log_dir, "w") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(["epoch",
                                 "loss_pairwise_train", "loss_recon_train", "loss_pair_recon_train",
                                 "acc_train", "acc_test",
                                 "nmi_train", "nmi_test",
                                 "ari_train", "ari_test"])
        with open(record_log_dir, "a") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(list_log)

        # ============== 8) Return results ==============
        if specific_K is not None:
            return final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari, silhouette_score_value
        else:
            return final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari