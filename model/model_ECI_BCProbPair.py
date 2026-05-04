# Naming note:
# The paper refers to the full method as ECI-PP, where the final learner is
# the Integrator. Earlier development used the term "User" for this component.
# To avoid invasive refactoring of a validated implementation, some internal
# variables, log fields, and helper names still use "user"; throughout this
# code, "user" refers to the Integrator component in the paper.

import os
import math
import csv
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import torch.optim as optim
from torch.autograd import Variable
from torch.nn.utils import clip_grad_norm_

from lib.utils import acc
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import fastcluster
from scipy.cluster.hierarchy import fcluster
import matplotlib.pyplot as plt

from lib import PP_utils


def buildNetwork(layers, activation="relu", dropout=0):
    """Construct a simple MLP network given layer widths."""
    net = []
    for i in range(1, len(layers)):
        net.append(nn.Linear(layers[i - 1], layers[i]))
        if i < len(layers) - 1:
            if activation == "relu":
                net.append(nn.ReLU())
            elif activation == "sigmoid":
                net.append(nn.Sigmoid())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            if dropout and dropout > 0:
                net.append(nn.Dropout(dropout))
    return nn.Sequential(*net)


class EstimatorSiameseEncoder(nn.Module):
    """
    Estimator with AE-style backbone:
      - encoder: x -> z
      - decoder: z -> x_recon
      - pairwise logit = (cos(z_a,z_b) - m)/T   (then optional rescale to [0,1] and convert back to logit)

    This keeps the estimator compatible with sphere pretraining and also allows
    estimator-side reconstruction loss during ECU training.
    """
    def __init__(
        self,
        input_dim: int,
        hidden=(512, 256),
        z_dim: int = 10,
        decode_hidden=None,
        activation="relu",
        dropout=0.0,
        sigmoidlink_m_init=0.0,
        sigmoidlink_T_init=0.1
    ):
        super().__init__()

        hidden = list(hidden) if isinstance(hidden, (tuple, list)) else [int(hidden)]
        if len(hidden) == 0:
            self.encoder = nn.Identity()
            enc_out_dim = input_dim
        else:
            self.encoder = buildNetwork([input_dim] + hidden, activation=activation, dropout=dropout)
            enc_out_dim = hidden[-1]
        self._enc_mu = nn.Linear(enc_out_dim, z_dim)

        if decode_hidden is None:
            decode_hidden = list(reversed(hidden)) if len(hidden) > 0 else []
        decode_hidden = list(decode_hidden) if isinstance(decode_hidden, (tuple, list)) else [int(decode_hidden)]
        if len(decode_hidden) == 0:
            self.decoder = nn.Identity()
            dec_out_dim = z_dim
        else:
            self.decoder = buildNetwork([z_dim] + decode_hidden, activation=activation, dropout=dropout)
            dec_out_dim = decode_hidden[-1]
        self._dec = nn.Linear(dec_out_dim, input_dim)

        m_init = max(-1.0, min(1.0, float(sigmoidlink_m_init)))
        T_init = max(1e-6, float(sigmoidlink_T_init))
        m_init = max(-0.999999, min(0.999999, m_init))
        self._m_raw = Parameter(torch.tensor(math.atanh(m_init), dtype=torch.float32))
        self._T_raw = Parameter(torch.tensor(math.log(math.exp(T_init) - 1.0), dtype=torch.float32))

    def _get_sigmoidlink_params(self):
        m = torch.tanh(self._m_raw)
        T = F.softplus(self._T_raw)
        return m, T

    @staticmethod
    def _logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        p = p.clamp(eps, 1.0 - eps)
        return torch.log(p) - torch.log1p(-p)

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        z = self._enc_mu(h)
        return z

    def encode(self, x: torch.Tensor, normalize: bool = True, eps: float = 1e-12) -> torch.Tensor:
        z = self.encode_raw(x)
        return F.normalize(z, p=2, dim=1, eps=eps) if normalize else z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder(z)
        return self._dec(h)

    def forward_autoencoder(self, x: torch.Tensor, eps: float = 1e-12):
        z_raw = self.encode_raw(x)
        z_norm = F.normalize(z_raw, p=2, dim=1, eps=eps)
        x_recon = self.decode(z_norm)
        return z_raw, z_norm, x_recon

    def pair_logits(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        eps: float = 1e-12,
        rescale: bool = False,
        rescale_mode: str = "affine",
        rescale_clamp: bool = True,
        rescale_eps: float = 1e-12
    ):
        z1 = self.encode(x1, normalize=True, eps=eps)
        z2 = self.encode(x2, normalize=True, eps=eps)
        cos = torch.sum(z1 * z2, dim=1).clamp(-1.0 + eps, 1.0 - eps)
        m, T = self._get_sigmoidlink_params()

        l_raw = (cos - m) / (T + eps)
        p_raw = torch.sigmoid(l_raw)

        if not rescale:
            return l_raw, p_raw

        eps_r = float(rescale_eps)
        s_max = torch.sigmoid((1.0 - m) / (T + eps_r))
        if rescale_mode == "scale_max":
            p = p_raw / (s_max + eps_r)
        elif rescale_mode == "affine":
            s_min = torch.sigmoid((-1.0 - m) / (T + eps_r))
            p = (p_raw - s_min) / (s_max - s_min + eps_r)
        else:
            raise ValueError(f"Unknown rescale_mode: {rescale_mode}")

        if rescale_clamp:
            p = p.clamp(eps, 1.0 - eps)

        l = self._logit(p, eps=1e-6)
        return l, p


class CorrectorMLP(nn.Module):
    """Corrector: phi(x_a,x_b) -> epsilon (prob-space residual shift)."""
    def __init__(self, in_dim: int, hidden=(256, 64), activation="relu", dropout=0.0):
        super().__init__()
        layers = [in_dim] + list(hidden) + [1]
        self.net = buildNetwork(layers, activation=activation, dropout=dropout)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(-1)


class ECI_BCProbPair(nn.Module):
    """
    ECU-BCProbPair:
      - User = AE with pairwise constraint learning (supports SigmoidLink/orig/cos2_ste_loss)
      - Estimator = K-fold Siamese encoder(s) producing OOF logits via SigmoidLink (metric)
      - Corrector = small MLP to learn structured residual patterns epsilon(phi)
    """

    def __init__(
        self, input_dim=784, z_dim=10, n_clusters=10, encodeLayer=[400], decodeLayer=[400],
        activation="relu", dropout=0,
        sigmoidlink_m_init=0.0, sigmoidlink_T_init=0.1
    ):
        super().__init__()
        self.input_dim = input_dim
        self.z_dim = z_dim
        self.encodeLayer = encodeLayer
        self.decodeLayer = decodeLayer
        self.layers = [input_dim] + encodeLayer + [z_dim]
        self.activation = activation
        self.dropout = dropout
        self.n_clusters = n_clusters

        # -------------------- User AE -------------------- #
        self.encoder = buildNetwork([input_dim] + encodeLayer, activation=activation, dropout=dropout)
        self.decoder = buildNetwork([z_dim] + decodeLayer, activation=activation, dropout=dropout)
        self._enc_mu = nn.Linear(encodeLayer[-1], z_dim)
        self._dec = nn.Linear(decodeLayer[-1], input_dim)

        self.W = Parameter(torch.Tensor(n_clusters, z_dim))
        nn.init.xavier_uniform_(self.W)

        # SigmoidLink parameters (USER): m in [-1,1], T>0
        m_init = max(-1.0, min(1.0, float(sigmoidlink_m_init)))
        T_init = max(1e-6, float(sigmoidlink_T_init))
        m_init = max(-0.999999, min(0.999999, m_init))
        self._m_raw = Parameter(torch.tensor(math.atanh(m_init), dtype=torch.float32))
        self._T_raw = Parameter(torch.tensor(math.log(math.exp(T_init) - 1.0), dtype=torch.float32))

        # -------------------- ECU modules (lazy init in fit) -------------------- #
        self.estimators = None          # nn.ModuleList of K estimators (Siamese encoders)

        # Corrector (multi-expert ready):
        # - self.correctors: a dict of per-expert correctors (key=str(expert_id))
        # - self.corrector : a temporary pointer used by the legacy single-corrector training routine
        self.correctors = None          # nn.ModuleDict of CorrectorMLP (per expert_id)
        self.corrector = None           # CorrectorMLP (temporary pointer for training / backward-compat)

        self._expert_ids = None         # list of expert_id (int) in current constraint set
        self._fold_indices = None       # list[torch.Tensor] holdout indices per fold

        # Corrector split (per expert_id). For backward-compat, the legacy fields are still kept
        # and will be overwritten (temporarily) when training a specific expert corrector.
        self._corrector_train_idx_dict = None
        self._corrector_val_idx_dict = None
        self._corrector_train_idx = None
        self._corrector_val_idx = None

        # warm-up max gap for w mapping (legacy logit-gap mapping)
        # - single-expert: self._w_scale_e_max0 is used
        # - multi-expert : self._w_scale_e_max0_dict[str(expert_id)] is used
        self._w_scale_e_max0 = None
        self._w_scale_e_max0_dict = None

    # -------------------------- core model utils -------------------------- #
    def _get_latent(self, x, normalize=False, eps=1e-12):
        z = self._enc_mu(self.encoder(x))
        return F.normalize(z, p=2, dim=1, eps=eps) if normalize else z

    def _get_sigmoidlink_params(self):
        m = torch.tanh(self._m_raw)
        T = F.softplus(self._T_raw)
        return m, T

    def _compute_sigmoidlink_belief(self, z1, z2, eps=1e-12):
        z1n = F.normalize(z1, p=2, dim=1, eps=eps)
        z2n = F.normalize(z2, p=2, dim=1, eps=eps)
        cos = torch.sum(z1n * z2n, dim=1).clamp(-1.0 + eps, 1.0 - eps)
        m, T = self._get_sigmoidlink_params()
        return torch.sigmoid((cos - m) / (T + eps))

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
        z_norm = F.normalize(z, p=2, dim=1, eps=1e-12)
        h = self.decoder(z_norm)
        xrecon = self._dec(h)
        _, y_pred = self.hard_assign(z, self.W)
        return z, xrecon, y_pred

    def hard_assign(self, z, W):
        cosine = F.linear(F.normalize(z), F.normalize(W))
        return cosine, torch.argmax(cosine, dim=1)

    def recon_loss(self, x, xrecon):
        return torch.mean((xrecon - x) ** 2)

    def _entropy_regularizer(self, s, eps=1e-7):
        s = s.clamp(eps, 1 - eps)
        return s * torch.log(s) + (1 - s) * torch.log(1 - s)

    # -------------------------- pairwise loss (user) -------------------------- #
    def pairwise_loss(
        self, z1, z2, soft_labels, eps=1e-7, weighted=True,
        mode="sigmoidlink", external_weights=None, return_per_sample=False
    ):
        """
        Soft constraint pairwise loss.
        mode:
          - "orig": BCE on (max(cos,0))^2
          - "cos2_ste_loss": BCE with STE surrogate in negative region
          - "sigmoidlink": BCE on sigmoid((cos-m)/T)
        """
        if mode == "sigmoidlink":
            belief = self._compute_sigmoidlink_belief(z1, z2, eps=eps).clamp(eps, 1.0 - eps)
            term1 = soft_labels * torch.log(belief)
            term2 = (1.0 - soft_labels) * torch.log(1.0 - belief)
            constraint_core = term1 + term2
        else:
            z1n = F.normalize(z1, p=2, dim=1, eps=eps)
            z2n = F.normalize(z2, p=2, dim=1, eps=eps)
            c_ab = torch.sum(z1n * z2n, dim=1).clamp(-1.0 + eps, 1.0 - eps)

            if mode == "orig":
                c_pos = torch.clamp(c_ab, min=0.0)
                s = (c_pos ** 2).clamp(eps, 1.0 - eps)
                term1 = soft_labels * torch.log(s)
                term2 = (1.0 - soft_labels) * torch.log(1.0 - s)
                constraint_core = term1 + term2

            elif mode == "cos2_ste_loss":
                c_pos = torch.clamp(c_ab, min=0.0)
                s_fwd = (c_pos ** 2).clamp(eps, 1.0 - eps)
                term1 = soft_labels * torch.log(s_fwd)
                term2 = (1.0 - soft_labels) * torch.log(1.0 - s_fwd)
                constraint_bce = term1 + term2

                pos_mask = (c_ab >= 0)
                neg_mask = ~pos_mask
                constraint_sur = torch.empty_like(constraint_bce)

                if pos_mask.any():
                    constraint_sur[pos_mask] = constraint_bce[pos_mask]
                if neg_mask.any():
                    c_neg = c_ab[neg_mask]
                    y_neg = soft_labels[neg_mask]
                    p = 1
                    constraint_sur[neg_mask] = -y_neg * ((-c_neg) ** (p + 1)) / (p + 1)

                constraint_ste = constraint_bce.detach() + (constraint_sur - constraint_sur.detach())
                constraint_core = constraint_ste
            else:
                raise ValueError(f"Unknown pairwise_loss mode: {mode}")

        if external_weights is not None:
            weights, use_weight = external_weights, True
        elif weighted:
            weights, use_weight = self._compute_confidence_weights(soft_labels, eps=eps), True
        else:
            weights, use_weight = None, False

        per_pair_loss = -(weights * constraint_core) if use_weight else -constraint_core
        return per_pair_loss if return_per_sample else per_pair_loss.mean()

    # -------------------------- info-weight (KL-based) -------------------------- #
    def _compute_confidence_weights(self, soft_labels, eps=1e-5, mu_override=None):
        """
        KL-based certainty measure κ(y;μ) ∈ [0,1].
        Used as InfoWeight (warm-up only in ECU).
        """
        if mu_override is None:
            mu = torch.mean(soft_labels)
        else:
            mu = mu_override.to(device=soft_labels.device, dtype=soft_labels.dtype) if torch.is_tensor(mu_override) \
                 else torch.tensor(mu_override, device=soft_labels.device, dtype=soft_labels.dtype)

        mu = mu.clamp(1e-3, 1.0 - 1e-3)
        y = soft_labels.clamp(eps, 1.0 - eps)

        kl_div = y * (torch.log(y) - torch.log(mu)) + (1 - y) * (torch.log1p(-y) - torch.log1p(-mu))
        D0, D1 = -torch.log1p(-mu), -torch.log(mu)
        denom = (1 - y) * D0 + y * D1
        weights = kl_div / (denom + eps)

        weights = torch.where(torch.isnan(weights), torch.zeros_like(weights), weights)
        weights = torch.where(torch.isinf(weights) & (weights > 0), torch.ones_like(weights), weights)
        weights = torch.where(torch.isinf(weights) & (weights < 0), torch.zeros_like(weights), weights)
        return (weights.clamp(0.0, 1.0) ** 1)

    @staticmethod
    def _logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        p = p.clamp(eps, 1.0 - eps)
        return torch.log(p) - torch.log1p(-p)

    # -------------------------- evaluation helpers -------------------------- #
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

    def predict(self, X, y):
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()
        latent = self.encodeBatch(X)
        _, y_pred = self.hard_assign(latent, self.W)
        y_pred = y_pred.data.cpu().numpy()
        if y is None:
            return None, None, None
        y_np = y.data.cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
        final_acc = acc(y_np, y_pred)
        final_nmi = normalized_mutual_info_score(y_np, y_pred)
        final_ari = adjusted_rand_score(y_np, y_pred)
        return final_acc, final_nmi, final_ari

    def merge_constraints(self, cons_ind1, cons_ind2, cons_y_soft):
        return np.column_stack((cons_ind1, cons_ind2, cons_y_soft))

    def visualize_3d_sphere(
        self, X, y, epoch=None, train_ACC=None,
        num_samples=4000, num_cons=200, save_path="3d_sphere.png", stage="embedding",
        mergedCons=None, show_legend=True
    ):
        return PP_utils.visualize_3d_sphere(
            model=self, X=X, y=y, epoch=epoch, train_ACC=train_ACC,
            num_samples=num_samples, num_cons=num_cons, save_path=save_path, stage=stage,
            mergedCons=mergedCons, show_legend=show_legend
        )

    # ========================================================================= #
    # ECU training
    # ========================================================================= #
    def fit(
        self,
        record_log_dir, cons_ind1, cons_ind2, cons_y_soft, lam, X, y=None,
        lr=0.001, batch_size=256, epochs=500, soft_epochs=100, tol=0,
        plot_3D_path=None, record_feature_dir=None, record_feature_norm=False,
        k_fold=5,
        corr_hidden=(500, 500, 2000),
        corr_reg_lambda=0.5,
        n0=10.0,
        w_gamma_prob=10.0,
        refresh_period=1,
        softclip_tau=20.0,
        belief_rescale=False,
        infoweight_warmup=True,
        cons_is_special=None,
        cons_expert_id=None,
        ECI_MAX_ITERS=1000,
        external_diagnostic=False,
        external_log_path=None,
        external_X=None,
        external_cons_ind1=None,
        external_cons_ind2=None,
        external_cons_y_soft=None,
        external_cons_is_special=None,
        external_cons_expert_id=None,
        external_h_oracle=None
    ):
        """
        ECU iterative training.

        - epochs: total USER epochs. We run blocks of 'refresh_period' epochs.
        - Each block uses fixed (y_sup, w) from current Estimator+Corrector.
        - After each block: compute user belief \hat{s}^{user}; refine Estimator+Corrector; refresh (y_sup, w).
        """

        # ============================================================
        # Experiment Configuration Center
        # ============================================================
        PAIRWISE_MODE = "sigmoidlink"
        MT_LR_MULTIPLIER = 10.0

        CORR_TARGET_SPACE = "prob"
        CORR_PROB_USE_TANH = True
        YCOR_BOUND_MODE = "softclip"
        SOFTCLIP_TAU = float(softclip_tau)

        hidden_presets = {
            "standard": (500, 500, 2000),
            "compact": (512, 512),
            "small": (256, 64),
            "tiny": (64, 16),
        }
        if isinstance(corr_hidden, str):
            if corr_hidden not in hidden_presets:
                raise ValueError(f"Unknown corr_hidden preset: {corr_hidden}")
            corr_hidden = hidden_presets[corr_hidden]
        CORR_HIDDEN = tuple(int(v) for v in corr_hidden)
        K_FOLD = int(k_fold)
        EST_HIDDEN = tuple(self.encodeLayer)
        EST_LR = lr
        WARMUP_EST_EPOCHS = 50
        if epochs == 501:
            WARMUP_EST_EPOCHS = 1
        REFINE_EST_EPOCHS = refresh_period     

        CORR_PAIRFEAT_MODE = "prod_absdiff_soof"
        CORR_LR = lr
        CORR_BATCH_SIZE = batch_size
        CORR_MAX_EPOCHS_WARMUP = 100
        CORR_MAX_EPOCHS_REFINE = 100
        CORR_VAL_CONTROL = True
        CORR_VAL_RATIO = 0.1
        CORR_PATIENCE = 10
        CORR_LOSS_TYPE = "huber"
        CORR_LAMBDA_EPS = float(corr_reg_lambda)
        CORR_HUBER_BETA = 0.1 if CORR_LOSS_TYPE == "huber" else 1.0

        INIT_USER_EPOCHS = 50
        if epochs == 501:
            INIT_USER_EPOCHS = 1
        YSUP_PRIOR_SOURCE = "y_obs"
        lambda_bc = 1.0

        BELIEF_RESCALE = bool(belief_rescale)
        BELIEF_RESCALE_MODE = "affine" if BELIEF_RESCALE else None
        BELIEF_RESCALE_EPS = 1e-12
        USER_BELIEF_RESCALE = BELIEF_RESCALE
        USER_BELIEF_RESCALE_MODE = BELIEF_RESCALE_MODE
        USER_BELIEF_RESCALE_CLAMP = True
        USER_BELIEF_RESCALE_EPS = BELIEF_RESCALE_EPS
        EST_BELIEF_RESCALE = BELIEF_RESCALE
        EST_BELIEF_RESCALE_MODE = BELIEF_RESCALE_MODE
        EST_BELIEF_RESCALE_CLAMP = True
        EST_BELIEF_RESCALE_EPS = BELIEF_RESCALE_EPS

        USE_INFOWEIGHT_WARMUP = bool(infoweight_warmup)
        W_GAMMA_PROB = float(w_gamma_prob)

        RESET_OPTIMIZER_EACH_ITER = True
        INTER_ITER_ACTION = "noise_last"
        INTER_ITER_NOISE_STD = 0.01

        VIS_EVERY_USER_EPOCH = 50
        PLOT_RESIDUAL_HISTS = True

        if INTER_ITER_ACTION not in ["none", "reset_last", "noise_last"]:
            raise ValueError(f"Unknown INTER_ITER_ACTION: {INTER_ITER_ACTION}")
        if INTER_ITER_ACTION == "reset_last" and (not RESET_OPTIMIZER_EACH_ITER):
            raise ValueError("[ConfigError] INTER_ITER_ACTION='reset_last' requires RESET_OPTIMIZER_EACH_ITER=True (otherwise optimizer state mismatches).")
        if SOFTCLIP_TAU <= 0:
            raise ValueError(f"SOFTCLIP_TAU must be positive, got {SOFTCLIP_TAU}")

        print("======= Train ECI_BCProbPair (Estimator-Corrector-Integrator) =======")
        print(f"[Config] Pairwise mode: {PAIRWISE_MODE}")
        print(f"[Config] K-fold: {K_FOLD} (no head sharing)")
        print(f"[Config] Estimator hidden: {EST_HIDDEN} (follows user encoder)")
        print(f"[Config] Belief rescale: {'✓' if BELIEF_RESCALE else '✗'}" + (f" ({BELIEF_RESCALE_MODE})" if BELIEF_RESCALE else ""))
        print(f"[Config] Corrector hidden: {CORR_HIDDEN}")
        print(f"[Config] Corrector target space: {CORR_TARGET_SPACE} (tanh eps in [-1,1])")
        print(f"[Config] y_corr bound mode: {YCOR_BOUND_MODE} (tau={SOFTCLIP_TAU})")
        print(f"[Warm-up] Estimator epochs={WARMUP_EST_EPOCHS}, Corrector max={CORR_MAX_EPOCHS_WARMUP}")
        print(f"[Refine ] Estimator epochs={REFINE_EST_EPOCHS}, Corrector max={CORR_MAX_EPOCHS_REFINE}")
        print(f"[Corrector] huber + lambda_eps={CORR_LAMBDA_EPS}, lr={CORR_LR}, val={CORR_VAL_CONTROL}({CORR_VAL_RATIO}), patience={CORR_PATIENCE}")
        print(f"[Fusion] lambda={lambda_bc}, n0={n0}")
        print(f"[User] total_epochs={epochs}, refresh_period={refresh_period}, recon_lam={lam}")
        print(f"[InfoWeight] warm-up only: {'✓' if USE_INFOWEIGHT_WARMUP else '✗'}")
        print(f"[Optimizer] reset each iter: {'✓' if RESET_OPTIMIZER_EACH_ITER else '✗'}")
        print(f"[IterAction] action={INTER_ITER_ACTION}, noise_std={INTER_ITER_NOISE_STD}")

        # ==================== init device & tensors ==================== #
        device = X.device
        self.to(device)
        if torch.cuda.is_available():
            self.cuda()
        self.train()

        y_tensor = y if torch.is_tensor(y) else None

        # -------------------- Optional external held-out diagnostic -------------------- #
        external_diag_enabled = bool(external_diagnostic)
        external_diag_last = None
        if external_diag_enabled:
            required_external = {
                "external_log_path": external_log_path,
                "external_X": external_X,
                "external_cons_ind1": external_cons_ind1,
                "external_cons_ind2": external_cons_ind2,
                "external_cons_y_soft": external_cons_y_soft,
                "external_h_oracle": external_h_oracle,
            }
            missing_external = [k for k, v in required_external.items() if v is None]
            if len(missing_external) > 0:
                raise ValueError(f"external_diagnostic=True but missing external inputs: {missing_external}")

            external_X = external_X.to(device=device, dtype=X.dtype)
            external_cons_ind1_tensor = torch.as_tensor(external_cons_ind1, dtype=torch.long, device=device)
            external_cons_ind2_tensor = torch.as_tensor(external_cons_ind2, dtype=torch.long, device=device)
            external_cons_y_tensor = torch.as_tensor(external_cons_y_soft, dtype=torch.float32, device=device).clamp(0.0, 1.0)
            external_h_oracle_tensor = torch.as_tensor(external_h_oracle, dtype=torch.float32, device=device).clamp(0.0, 1.0)
            if external_cons_expert_id is None:
                external_cons_expert_tensor = torch.zeros_like(external_cons_ind1_tensor, dtype=torch.long, device=device)
            else:
                external_cons_expert_tensor = torch.as_tensor(external_cons_expert_id, dtype=torch.long, device=device)
            if external_cons_is_special is None:
                external_cons_is_special_tensor = torch.zeros_like(external_cons_ind1_tensor, dtype=torch.long, device=device)
                external_has_special = False
            else:
                external_cons_is_special_tensor = torch.as_tensor(external_cons_is_special, dtype=torch.long, device=device)
                external_has_special = True

            N_external = int(external_cons_ind1_tensor.numel())
            if not (
                external_cons_ind2_tensor.numel() == N_external
                and external_cons_y_tensor.numel() == N_external
                and external_h_oracle_tensor.numel() == N_external
                and external_cons_expert_tensor.numel() == N_external
                and external_cons_is_special_tensor.numel() == N_external
            ):
                raise ValueError("External diagnostic arrays must have the same length.")

            external_clean_mask = (external_cons_is_special_tensor == 0) if external_has_special else torch.ones(N_external, dtype=torch.bool, device=device)
            external_special_np = external_cons_is_special_tensor.detach().cpu().numpy().astype(np.int32) if external_has_special else None
            external_special_ratio = float(external_cons_is_special_tensor.float().mean().item()) if external_has_special else 0.0
        else:
            external_X = None
            external_cons_ind1_tensor = None
            external_cons_ind2_tensor = None
            external_cons_y_tensor = None
            external_h_oracle_tensor = None
            external_cons_expert_tensor = None
            external_cons_is_special_tensor = None
            external_clean_mask = None
            external_special_np = None
            external_special_ratio = float('nan')
            N_external = 0
            external_has_special = False

        # -------------------- Constraints (support optional expert_id per constraint) -------------------- #
        # Backward compatibility:
        #   - if cons_expert_id is None, assume all constraints come from a single expert (expert_id=0)
        if cons_expert_id is None:
            mergedCons_np = self.merge_constraints(cons_ind1, cons_ind2, cons_y_soft)
            cons_expert_np = np.zeros(len(cons_ind1), dtype=np.int64)
            has_expert_col = False
        else:
            cons_expert_np = np.asarray(cons_expert_id, dtype=np.int64)
            if cons_expert_np.shape[0] != len(cons_ind1):
                raise ValueError(f"cons_expert_id length mismatch: got {cons_expert_np.shape[0]}, expected {len(cons_ind1)}")
            mergedCons_np = np.column_stack((cons_ind1, cons_ind2, cons_y_soft, cons_expert_np))
            has_expert_col = True

        mergedCons = torch.from_numpy(mergedCons_np).float().to(device)
        N = mergedCons.shape[0]
        cons_ind1_tensor = mergedCons[:, 0].long()
        cons_ind2_tensor = mergedCons[:, 1].long()
        cons_y = mergedCons[:, 2].clamp(0.0, 1.0)  # y_obs

        # expert_id tensor (int64): shape [N]
        if has_expert_col:
            cons_expert_tensor = mergedCons[:, 3].long()
        else:
            cons_expert_tensor = torch.zeros(N, dtype=torch.long, device=device)

        if cons_is_special is not None:
            cons_is_special_tensor = torch.from_numpy(cons_is_special).long().to(device)
        else:
            cons_is_special_tensor = torch.zeros(N, dtype=torch.long, device=device)

        X_num = X.shape[0]
        # ==================== corruption detection (AUROC/AP) logging (NEW) ====================
        # Only meaningful when cons_is_special is provided, where 1 marks corrupted constraints.
        def _compute_auroc_ap_np(y_true_np, y_score_np):
            """Compute AUROC and Average Precision using only numpy (robust to sklearn version differences).
            Returns (auroc, ap, n_pos, n_total). If not computable (no pos/neg), returns (nan, nan, n_pos, n_total).
            """
            y_true_np = np.asarray(y_true_np).astype(np.int32).reshape(-1)
            y_score_np = np.asarray(y_score_np).astype(np.float64).reshape(-1)
            # keep finite scores only
            m = np.isfinite(y_score_np)
            y_true_np = y_true_np[m]
            y_score_np = y_score_np[m]
            n_total = int(y_true_np.shape[0])
            n_pos = int(y_true_np.sum())
            n_neg = n_total - n_pos
            if n_total == 0 or n_pos == 0 or n_neg == 0:
                return float('nan'), float('nan'), n_pos, n_total

            # ---- AUROC via rank statistic (Mann–Whitney U), with tie handling (average ranks) ----
            order = np.argsort(y_score_np, kind="mergesort")  # ascending, stable
            s_sorted = y_score_np[order]
            y_sorted = y_true_np[order]

            ranks = np.empty(n_total, dtype=np.float64)
            r = np.arange(1, n_total + 1, dtype=np.float64)
            i = 0
            while i < n_total:
                j = i
                while (j + 1 < n_total) and (s_sorted[j + 1] == s_sorted[i]):
                    j += 1
                ranks[i:j + 1] = r[i:j + 1].mean()
                i = j + 1

            pos_ranks_sum = ranks[y_sorted == 1].sum()
            U = pos_ranks_sum - (n_pos * (n_pos + 1) / 2.0)
            auroc = float(U / (n_pos * n_neg))

            # ---- AP (Average Precision) from ranking (precision averaged at each positive hit) ----
            desc = np.argsort(-y_score_np, kind="mergesort")
            y_desc = y_true_np[desc]
            tp = np.cumsum(y_desc == 1)
            fp = np.cumsum(y_desc == 0)
            precision = tp / np.maximum(tp + fp, 1)
            ap = float(precision[y_desc == 1].sum() / max(n_pos, 1))

            return auroc, ap, n_pos, n_total

        corruption_metrics_enabled = False
        corruption_metrics_path = None
        corruption_labels_np = None

        if cons_is_special is not None:
            n_pos_special = int((cons_is_special_tensor == 1).sum().item())
            # enable only if both classes exist (otherwise AUROC/AP undefined)
            if (n_pos_special > 0) and (n_pos_special < N):
                corruption_metrics_enabled = True
                corruption_labels_np = cons_is_special_tensor.detach().cpu().numpy().astype(np.int32)
                base_dir = os.path.dirname(record_log_dir) if os.path.dirname(record_log_dir) else "."
                corruption_metrics_path = os.path.join(base_dir, "corruption_detect_iter_metrics.csv")
                os.makedirs(os.path.dirname(corruption_metrics_path), exist_ok=True) if os.path.dirname(corruption_metrics_path) else None
                if not os.path.exists(corruption_metrics_path):
                    with open(corruption_metrics_path, "w", newline="") as csvfile:
                        csv.writer(csvfile).writerow(["iter", "stage", "auroc", "ap", "n_pos", "n_total", "pos_ratio"])
                print(f"[CorruptionDetect] enabled (special={n_pos_special}/{N}). Per-iter AUROC/AP will be logged to: {corruption_metrics_path}")

        def _log_corruption_metrics(iter_id_now: int, stage: str, score_tensor: torch.Tensor):
            """Compute + append AUROC/AP for corruption detection at the given ECU iteration."""
            if not corruption_metrics_enabled:
                return None, None
            with torch.no_grad():
                scores_np = score_tensor.detach().cpu().numpy().astype(np.float64)
            auroc, ap, n_pos, n_total = _compute_auroc_ap_np(corruption_labels_np, scores_np)
            pos_ratio = (float(n_pos) / float(n_total)) if n_total > 0 else float('nan')

            with open(corruption_metrics_path, "a", newline="") as csvfile:
                csv.writer(csvfile).writerow([int(iter_id_now), str(stage), auroc, ap, int(n_pos), int(n_total), pos_ratio])

            if np.isfinite(auroc) and np.isfinite(ap):
                print(f"[CorruptionDetect] iter={iter_id_now} stage={stage}: AUROC={auroc:.4f}, AP={ap:.4f} (pos={n_pos}/{n_total})")
            else:
                print(f"[CorruptionDetect] iter={iter_id_now} stage={stage}: AUROC/AP undefined (pos={n_pos}/{n_total})")
            return auroc, ap
        
        final_corruption_auroc = float('nan')
        final_corruption_ap = float('nan')


        mergedCons_num_batch = int(math.ceil(1.0 * N / batch_size))
        X_batchsize = int(X_num / mergedCons_num_batch) if mergedCons_num_batch > 0 else X_num

        eps_global = 1e-7

        # ==================== fixed fold split (OOF) ==================== #
        if self._fold_indices is None or (len(self._fold_indices) != K_FOLD) or (sum([t.numel() for t in self._fold_indices]) != N):
            perm = torch.randperm(N, device=device)
            fold_sizes = [N // K_FOLD] * K_FOLD
            for i in range(N % K_FOLD):
                fold_sizes[i] += 1
            folds = []
            cursor = 0
            for fs in fold_sizes:
                folds.append(perm[cursor:cursor + fs])
                cursor += fs
            self._fold_indices = folds

        # ==================== init estimator/corrector modules ==================== #
        if CORR_PAIRFEAT_MODE in ["prod_absdiff_yobs", "c", "prod_absdiff_soof"]:
            pairfeat_dim = 2 * self.input_dim + 1
        elif CORR_PAIRFEAT_MODE == "prod_absdiff_soof_scale":
            pairfeat_dim = 2 * self.input_dim + 2
        elif CORR_PAIRFEAT_MODE == "prod_absdiff":
            pairfeat_dim = 2 * self.input_dim
        else:
            raise ValueError(f"Unknown CORR_PAIRFEAT_MODE: {CORR_PAIRFEAT_MODE}")

        # -------------------- expert ids in constraints -------------------- #
        # always keep a stable ordering for reproducibility
        expert_ids_sorted = torch.unique(cons_expert_tensor).detach().cpu().tolist()
        expert_ids_sorted = [int(e) for e in expert_ids_sorted]
        expert_ids_sorted.sort()
        self._expert_ids = expert_ids_sorted
        expert_keys = [str(e) for e in expert_ids_sorted]
        expert_idx_dict = {k: torch.where(cons_expert_tensor == int(k))[0] for k in expert_keys}

        if self.estimators is None or len(self.estimators) != K_FOLD:
            self.estimators = nn.ModuleList([
                EstimatorSiameseEncoder(
                    input_dim=self.input_dim,
                    hidden=EST_HIDDEN,
                    z_dim=self.z_dim,
                    decode_hidden=self.decodeLayer,
                    activation="relu",
                    dropout=0.0,
                    sigmoidlink_m_init=0.0,
                    sigmoidlink_T_init=0.1
                ).to(device)
                for _ in range(K_FOLD)
            ])

            # Initialize every estimator backbone from the current USER backbone.
            # This lets sphere pretraining (loaded into self before fit())
            # also initialize the K estimator encoders/decoders, while keeping
            # estimator m/T at their own default initialization.
            user_encoder_sd = self.encoder.state_dict()
            user_enc_mu_sd = self._enc_mu.state_dict()
            user_decoder_sd = self.decoder.state_dict()
            user_dec_sd = self._dec.state_dict()
            for est in self.estimators:
                est.encoder.load_state_dict(user_encoder_sd, strict=True)
                est._enc_mu.load_state_dict(user_enc_mu_sd, strict=True)
                est.decoder.load_state_dict(user_decoder_sd, strict=True)
                est._dec.load_state_dict(user_dec_sd, strict=True)

        # -------------------- Corrector(s): per expert_id -------------------- #
        # Backward-compat:
        # - We keep a temporary pointer self.corrector for the legacy training routine.
        # - When expert_ids_sorted=[0] (single expert), behavior matches the old code.
        need_new_correctors = (self.correctors is None)

        if (not need_new_correctors):
            try:
                # key set check
                existing_keys = set(self.correctors.keys())
                need_new_correctors = (existing_keys != set(expert_keys))
            except Exception:
                need_new_correctors = True

        if (not need_new_correctors):
            try:
                # feature dim check (use any corrector)
                any_key = expert_keys[0]
                in_feat = self.correctors[any_key].net[0].in_features
                need_new_correctors = (in_feat != pairfeat_dim)
            except Exception:
                need_new_correctors = True

        if need_new_correctors:
            self.correctors = nn.ModuleDict({
                k: CorrectorMLP(in_dim=pairfeat_dim, hidden=CORR_HIDDEN, activation="relu", dropout=0.0).to(device)
                for k in expert_keys
            })
            self._w_scale_e_max0_dict = {k: None for k in expert_keys}
        else:
            # ensure correctors are on the right device
            for k in expert_keys:
                self.correctors[k].to(device)

            if self._w_scale_e_max0_dict is None:
                self._w_scale_e_max0_dict = {k: None for k in expert_keys}
            else:
                # keep only active experts
                for k in list(self._w_scale_e_max0_dict.keys()):
                    if k not in set(expert_keys):
                        self._w_scale_e_max0_dict.pop(k, None)
                for k in expert_keys:
                    if k not in self._w_scale_e_max0_dict:
                        self._w_scale_e_max0_dict[k] = None

        # set legacy pointer
        self.corrector = self.correctors[expert_keys[0]]

        # ==================== optimizer cache for RESET_OPTIMIZER_EACH_ITER=False ==================== #
        est_opts = [None for _ in range(K_FOLD)]   # per-fold estimator optimizer

        # corrector optimizer cache:
        # - single-expert: corr_opt works as before
        # - multi-expert : corr_opts[str(expert_id)] caches per-expert optimizer state;
        #                 corr_opt is used as a temporary pointer (swapped in/out) to keep _train_corrector unchanged.
        corr_opt = None
        corr_opts = {k: None for k in expert_keys}

        # ==================== corrector fixed split (train/val) ==================== #
        # Multi-expert: split is created per expert_id and cached (fixed across iterations).
        # For backward-compat, the legacy (single) fields are still set to the first expert's split.
        if (self._corrector_train_idx_dict is None) or (self._corrector_val_idx_dict is None) or (set(self._corrector_train_idx_dict.keys()) != set(expert_keys)):
            self._corrector_train_idx_dict = {}
            self._corrector_val_idx_dict = {}
            for k in expert_keys:
                idx_all_k = expert_idx_dict[k]
                if CORR_VAL_CONTROL and idx_all_k.numel() >= 10:
                    perm2 = idx_all_k[torch.randperm(idx_all_k.numel(), device=device)]
                    val_n = int(max(1, round(CORR_VAL_RATIO * idx_all_k.numel())))
                    val_n = min(val_n, idx_all_k.numel() - 1)
                    self._corrector_val_idx_dict[k] = perm2[:val_n]
                    self._corrector_train_idx_dict[k] = perm2[val_n:]
                else:
                    self._corrector_train_idx_dict[k] = idx_all_k
                    self._corrector_val_idx_dict[k] = None

        # legacy fields (point to the first expert)
        self._corrector_train_idx = self._corrector_train_idx_dict[expert_keys[0]]
        self._corrector_val_idx = self._corrector_val_idx_dict[expert_keys[0]]

        # ==================== log header ==================== #
        def _ensure_log_header():
            if not os.path.exists(record_log_dir):
                os.makedirs(os.path.dirname(record_log_dir), exist_ok=True) if os.path.dirname(record_log_dir) else None
                with open(record_log_dir, "w", newline="") as csvfile:
                    writer = csv.writer(csvfile)
                    base_cols = [
                        "epoch", "iter", "stage",
                        "loss_pairwise_train", "loss_recon_train", "loss_pair_recon_train",
                        "acc_train", "acc_test", "nmi_train", "nmi_test", "ari_train", "ari_test",
                        "special_cons_y_mean", "special_hat_s_mean", "special_w_mean", "special_n_mean", "special_s_bc_mean",
                        "delta_abs_mean", "delta_abs_std", "gap_mean", "gap_std",
                    ]
                    if record_feature_norm:
                        base_cols.insert(12, "norm_avg")
                        base_cols.insert(13, "norm_std")
                    writer.writerow(base_cols)
        _ensure_log_header()

        # ==================== external diagnostic log header ==================== #
        def _ensure_external_log_header():
            if (not external_diag_enabled) or (external_log_path is None):
                return
            target_header = [
                "iter", "stage",
                "estimator_brier",
                "estimator_mean_abs",
                "estimator_auroc",
                "corrector_clean_gap_mean",
                "corrector_clean_brier",
                "corrector_clean_mean_abs",
                "corrector_clean_auroc",
                "corrector_gap_detect_auroc",
                "corrector_gap_detect_ap",
                "user_brier",
                "user_mean_abs",
                "user_auroc",
                "n_external_all",
                "n_external_clean",
                "external_corruption_ratio",
            ]
            if not os.path.exists(external_log_path):
                os.makedirs(os.path.dirname(external_log_path), exist_ok=True) if os.path.dirname(external_log_path) else None
                with open(external_log_path, "w", newline="") as csvfile:
                    csv.writer(csvfile).writerow(target_header)
                return

            with open(external_log_path, "r", newline="") as csvfile:
                rows = list(csv.reader(csvfile))

            if not rows:
                with open(external_log_path, "w", newline="") as csvfile:
                    csv.writer(csvfile).writerow(target_header)
                return

            if rows[0] != target_header:
                old_header = rows[0]
                rows[0] = target_header
                n_extra = max(0, len(target_header) - len(old_header))
                if n_extra > 0:
                    for i in range(1, len(rows)):
                        rows[i] = list(rows[i]) + ["nan"] * n_extra
                with open(external_log_path, "w", newline="") as csvfile:
                    csv.writer(csvfile).writerows(rows)
        _ensure_external_log_header()

        # ==================== helpers: pairfeat & user-belief ==================== #
        def _build_pairfeat(idx_tensor: torch.Tensor):
            idx1, idx2 = cons_ind1_tensor[idx_tensor], cons_ind2_tensor[idx_tensor]
            xa, xb = X[idx1], X[idx2]
            feat = torch.cat([xa * xb, torch.abs(xa - xb)], dim=1)

            if CORR_PAIRFEAT_MODE in ["prod_absdiff_yobs", "c"]:
                yobs = cons_y[idx_tensor].unsqueeze(1)   # [B] -> [B,1]
                feat = torch.cat([feat, yobs], dim=1)
            elif CORR_PAIRFEAT_MODE == "prod_absdiff_soof":
                s_oof = hat_s_oof[idx_tensor].unsqueeze(1)   # [B] -> [B,1]
                feat = torch.cat([feat, s_oof], dim=1)
            elif CORR_PAIRFEAT_MODE == "prod_absdiff_soof_scale":
                s_oof = hat_s_oof[idx_tensor].unsqueeze(1)   # [B] -> [B,1]
                s_oof_scale = s_oof * (1.0 - s_oof)
                feat = torch.cat([feat, s_oof, s_oof_scale], dim=1)
            elif CORR_PAIRFEAT_MODE != "prod_absdiff":
                raise ValueError(f"Unknown CORR_PAIRFEAT_MODE: {CORR_PAIRFEAT_MODE}")

            return feat

        def _build_pairfeat_generic(idx1_tensor: torch.Tensor, idx2_tensor: torch.Tensor, base_X: torch.Tensor, y_obs_tensor: torch.Tensor, s_ref_tensor: torch.Tensor):
            xa, xb = base_X[idx1_tensor], base_X[idx2_tensor]
            feat = torch.cat([xa * xb, torch.abs(xa - xb)], dim=1)

            if CORR_PAIRFEAT_MODE in ["prod_absdiff_yobs", "c"]:
                feat = torch.cat([feat, y_obs_tensor.unsqueeze(1)], dim=1)
            elif CORR_PAIRFEAT_MODE == "prod_absdiff_soof":
                feat = torch.cat([feat, s_ref_tensor.unsqueeze(1)], dim=1)
            elif CORR_PAIRFEAT_MODE == "prod_absdiff_soof_scale":
                s_scale = s_ref_tensor * (1.0 - s_ref_tensor)
                feat = torch.cat([feat, s_ref_tensor.unsqueeze(1), s_scale.unsqueeze(1)], dim=1)
            elif CORR_PAIRFEAT_MODE != "prod_absdiff":
                raise ValueError(f"Unknown CORR_PAIRFEAT_MODE: {CORR_PAIRFEAT_MODE}")
            return feat

        def _compute_user_belief_on_pairs(base_X: torch.Tensor, idx1_tensor: torch.Tensor, idx2_tensor: torch.Tensor):
            self.eval()
            M = int(idx1_tensor.numel())
            hat_s = torch.zeros(M, device=device)
            hat_l = torch.zeros(M, device=device)
            with torch.no_grad():
                for start in range(0, M, batch_size):
                    end = min(M, start + batch_size)
                    if start >= end:
                        break
                    x1 = base_X[idx1_tensor[start:end]]
                    x2 = base_X[idx2_tensor[start:end]]
                    z1 = self._get_latent(x1, normalize=False)
                    z2 = self._get_latent(x2, normalize=False)

                    if PAIRWISE_MODE == "sigmoidlink":
                        z1n = F.normalize(z1, p=2, dim=1, eps=1e-12)
                        z2n = F.normalize(z2, p=2, dim=1, eps=1e-12)
                        cos = torch.sum(z1n * z2n, dim=1).clamp(-1.0 + eps_global, 1.0 - eps_global)
                        m, T = self._get_sigmoidlink_params()
                        l = (cos - m) / (T + eps_global)
                        s = torch.sigmoid(l)
                        if USER_BELIEF_RESCALE:
                            eps_r = float(USER_BELIEF_RESCALE_EPS)
                            s_max = torch.sigmoid((1.0 - m) / (T + eps_r))
                            if USER_BELIEF_RESCALE_MODE == "scale_max":
                                s = s / (s_max + eps_r)
                            elif USER_BELIEF_RESCALE_MODE == "affine":
                                s_min = torch.sigmoid((-1.0 - m) / (T + eps_r))
                                s = (s - s_min) / (s_max - s_min + eps_r)
                            else:
                                raise ValueError(f"Unknown USER_BELIEF_RESCALE_MODE: {USER_BELIEF_RESCALE_MODE}")
                            if USER_BELIEF_RESCALE_CLAMP:
                                s = s.clamp(eps_global, 1.0 - eps_global)
                            l = self._logit(s, eps=1e-6)
                    else:
                        z1n = F.normalize(z1, p=2, dim=1, eps=1e-12)
                        z2n = F.normalize(z2, p=2, dim=1, eps=1e-12)
                        cos = torch.sum(z1n * z2n, dim=1).clamp(-1.0 + eps_global, 1.0 - eps_global)
                        s = torch.clamp(cos, min=0.0) ** 2
                        s = s.clamp(eps_global, 1.0 - eps_global)
                        l = self._logit(s, eps=1e-6)

                    hat_s[start:end] = s
                    hat_l[start:end] = l
            self.train()
            return hat_l.detach(), hat_s.detach()

        def _compute_estimator_belief_on_external_pairs():
            if not external_diag_enabled:
                return None
            M = N_external
            prob_sum = torch.zeros(M, device=device)
            count = 0
            for k in range(K_FOLD):
                model_k = self.estimators[k]
                model_k.eval()
                with torch.no_grad():
                    for start in range(0, M, batch_size):
                        end = min(M, start + batch_size)
                        if start >= end:
                            break
                        x1 = external_X[external_cons_ind1_tensor[start:end]]
                        x2 = external_X[external_cons_ind2_tensor[start:end]]
                        _, p_hat = model_k.pair_logits(
                            x1, x2,
                            eps=1e-12,
                            rescale=EST_BELIEF_RESCALE,
                            rescale_mode=EST_BELIEF_RESCALE_MODE,
                            rescale_clamp=EST_BELIEF_RESCALE_CLAMP,
                            rescale_eps=EST_BELIEF_RESCALE_EPS
                        )
                        prob_sum[start:end] += p_hat
                model_k.train()
                count += 1
            return (prob_sum / max(count, 1)).detach()

        def _compute_external_corrector_outputs(s_est_external: torch.Tensor):
            if not external_diag_enabled:
                return None, None, None

            eps_external = torch.zeros(N_external, device=device)
            with torch.no_grad():
                for k in expert_keys:
                    eid = int(k)
                    idx_all_k = torch.where(external_cons_expert_tensor == eid)[0]
                    if idx_all_k.numel() == 0:
                        continue
                    corr_model = self.correctors[k]
                    corr_model.eval()
                    for start in range(0, idx_all_k.numel(), CORR_BATCH_SIZE):
                        end = min(idx_all_k.numel(), start + CORR_BATCH_SIZE)
                        idx_b = idx_all_k[start:end]
                        feat = _build_pairfeat_generic(
                            external_cons_ind1_tensor[idx_b],
                            external_cons_ind2_tensor[idx_b],
                            external_X,
                            external_cons_y_tensor[idx_b],
                            s_est_external[idx_b],
                        )
                        eps_raw = corr_model(feat)
                        eps_external[idx_b] = _corr_squash(eps_raw)
                    corr_model.train()

            y_corr_external = _apply_ycorr_bound(external_cons_y_tensor + eps_external)
            s_gap_ref_external = _prepare_gap_reference(s_est_external)
            gap_external = (s_gap_ref_external - y_corr_external).abs()
            return eps_external.detach(), y_corr_external.detach(), gap_external.detach()

        def _brier_score(pred_tensor: torch.Tensor, target_tensor: torch.Tensor, mask: torch.Tensor = None):
            if pred_tensor is None or target_tensor is None:
                return float('nan')
            if mask is None:
                if pred_tensor.numel() == 0:
                    return float('nan')
                return float(((pred_tensor - target_tensor) ** 2).mean().item())
            mask = mask.bool()
            if mask.sum().item() == 0:
                return float('nan')
            return float((((pred_tensor[mask] - target_tensor[mask]) ** 2)).mean().item())

        def _mean_abs_error(pred_tensor: torch.Tensor, target_tensor: torch.Tensor, mask: torch.Tensor = None):
            if pred_tensor is None or target_tensor is None:
                return float('nan')
            if mask is None:
                if pred_tensor.numel() == 0:
                    return float('nan')
                return float((pred_tensor - target_tensor).abs().mean().item())
            mask = mask.bool()
            if mask.sum().item() == 0:
                return float('nan')
            return float((pred_tensor[mask] - target_tensor[mask]).abs().mean().item())

        def _mean_abs_gap(gap_tensor: torch.Tensor, mask: torch.Tensor = None):
            if gap_tensor is None:
                return float('nan')
            if mask is None:
                if gap_tensor.numel() == 0:
                    return float('nan')
                return float(gap_tensor.mean().item())
            mask = mask.bool()
            if mask.sum().item() == 0:
                return float('nan')
            return float(gap_tensor[mask].mean().item())

        def _oracle_auroc(pred_tensor: torch.Tensor, target_tensor: torch.Tensor, mask: torch.Tensor = None):
            if pred_tensor is None or target_tensor is None:
                return float('nan')
            if mask is not None:
                mask = mask.bool()
                if mask.sum().item() == 0:
                    return float('nan')
                pred_np = pred_tensor[mask].detach().cpu().numpy().astype(np.float64)
                target_np = target_tensor[mask].detach().cpu().numpy().astype(np.int64)
            else:
                if pred_tensor.numel() == 0:
                    return float('nan')
                pred_np = pred_tensor.detach().cpu().numpy().astype(np.float64)
                target_np = target_tensor.detach().cpu().numpy().astype(np.int64)
            auroc_val, _, _, _ = _compute_auroc_ap_np(target_np, pred_np)
            return float(auroc_val)

        def _run_external_diagnostic_snapshot(iter_now: int, stage_now: str):
            nonlocal external_diag_last
            if not external_diag_enabled:
                return None

            s_est_external = _compute_estimator_belief_on_external_pairs()
            _, s_user_external = _compute_user_belief_on_pairs(external_X, external_cons_ind1_tensor, external_cons_ind2_tensor)
            _, y_corr_external, gap_external = _compute_external_corrector_outputs(s_est_external)

            estimator_brier = _brier_score(s_est_external, external_h_oracle_tensor)
            estimator_mean_abs = _mean_abs_error(s_est_external, external_h_oracle_tensor)
            estimator_auroc = _oracle_auroc(s_est_external, external_h_oracle_tensor)
            corrector_clean_gap_mean = _mean_abs_gap(gap_external, external_clean_mask)
            corrector_clean_brier = _brier_score(y_corr_external, external_h_oracle_tensor, external_clean_mask)
            corrector_clean_mean_abs = _mean_abs_error(y_corr_external, external_h_oracle_tensor, external_clean_mask)
            corrector_clean_auroc = _oracle_auroc(y_corr_external, external_h_oracle_tensor, external_clean_mask)
            user_brier = _brier_score(s_user_external, external_h_oracle_tensor)
            user_mean_abs = _mean_abs_error(s_user_external, external_h_oracle_tensor)
            user_auroc = _oracle_auroc(s_user_external, external_h_oracle_tensor)

            if external_has_special:
                auroc_ext, ap_ext, _, _ = _compute_auroc_ap_np(
                    external_special_np,
                    gap_external.detach().cpu().numpy().astype(np.float64)
                )
            else:
                auroc_ext, ap_ext = float('nan'), float('nan')

            row = [
                int(iter_now), str(stage_now),
                estimator_brier,
                estimator_mean_abs,
                estimator_auroc,
                corrector_clean_gap_mean,
                corrector_clean_brier,
                corrector_clean_mean_abs,
                corrector_clean_auroc,
                auroc_ext,
                ap_ext,
                user_brier,
                user_mean_abs,
                user_auroc,
                int(N_external),
                int(external_clean_mask.sum().item()) if external_clean_mask is not None else int(N_external),
                float(external_special_ratio),
            ]
            with open(external_log_path, "a", newline="") as csvfile:
                csv.writer(csvfile).writerow(row)

            external_diag_last = {
                "iter": int(iter_now),
                "stage": str(stage_now),
                "estimator_brier": estimator_brier,
                "estimator_mean_abs": estimator_mean_abs,
                "estimator_auroc": estimator_auroc,
                "corrector_clean_gap_mean": corrector_clean_gap_mean,
                "corrector_clean_brier": corrector_clean_brier,
                "corrector_clean_mean_abs": corrector_clean_mean_abs,
                "corrector_clean_auroc": corrector_clean_auroc,
                "corrector_gap_detect_auroc": auroc_ext,
                "corrector_gap_detect_ap": ap_ext,
                "user_brier": user_brier,
                "user_mean_abs": user_mean_abs,
                "user_auroc": user_auroc,
                "n_external_all": int(N_external),
                "n_external_clean": int(external_clean_mask.sum().item()) if external_clean_mask is not None else int(N_external),
                "external_corruption_ratio": float(external_special_ratio),
            }
            return external_diag_last

        def _compute_user_belief_all():
            self.eval()
            hat_s = torch.zeros(N, device=device)
            hat_l = torch.zeros(N, device=device)
            with torch.no_grad():
                for start in range(0, N, batch_size):
                    end = min(N, start + batch_size)
                    if start >= end:
                        break
                    idx = torch.arange(start, end, device=device)
                    idx1, idx2 = cons_ind1_tensor[idx], cons_ind2_tensor[idx]
                    x1, x2 = X[idx1], X[idx2]
                    z1 = self._get_latent(x1, normalize=False)
                    z2 = self._get_latent(x2, normalize=False)

                    if PAIRWISE_MODE == "sigmoidlink":
                        z1n = F.normalize(z1, p=2, dim=1, eps=1e-12)
                        z2n = F.normalize(z2, p=2, dim=1, eps=1e-12)
                        cos = torch.sum(z1n * z2n, dim=1).clamp(-1.0 + eps_global, 1.0 - eps_global)
                        m, T = self._get_sigmoidlink_params()
                        l = (cos - m) / (T + eps_global)
                        s = torch.sigmoid(l)
                        if USER_BELIEF_RESCALE:
                            eps_r = float(USER_BELIEF_RESCALE_EPS)
                            s_max = torch.sigmoid((1.0 - m) / (T + eps_r))
                            if USER_BELIEF_RESCALE_MODE == "scale_max":
                                s = s / (s_max + eps_r)
                            elif USER_BELIEF_RESCALE_MODE == "affine":
                                s_min = torch.sigmoid((-1.0 - m) / (T + eps_r))
                                s = (s - s_min) / (s_max - s_min + eps_r)
                            else:
                                raise ValueError(f"Unknown USER_BELIEF_RESCALE_MODE: {USER_BELIEF_RESCALE_MODE}")
                            if USER_BELIEF_RESCALE_CLAMP:
                                s = s.clamp(eps_global, 1.0 - eps_global)
                            l = self._logit(s, eps=1e-6)
                    else:
                        z1n = F.normalize(z1, p=2, dim=1, eps=1e-12)
                        z2n = F.normalize(z2, p=2, dim=1, eps=1e-12)
                        cos = torch.sum(z1n * z2n, dim=1).clamp(-1.0 + eps_global, 1.0 - eps_global)
                        s = torch.clamp(cos, min=0.0) ** 2
                        s = s.clamp(eps_global, 1.0 - eps_global)
                        l = self._logit(s, eps=1e-6)

                    hat_s[start:end] = s
                    hat_l[start:end] = l
            self.train()
            return hat_l.detach(), hat_s.detach()

        # -------------------- OOF logits from estimator -------------------- #
        def _compute_oof_logits():
            hat_l_oof = torch.zeros(N, device=device)
            for k in range(K_FOLD):
                holdout_idx = self._fold_indices[k]
                model_k = self.estimators[k]
                model_k.eval()
                with torch.no_grad():
                    for s in range(0, holdout_idx.numel(), batch_size):
                        e = min(holdout_idx.numel(), s + batch_size)
                        idx_b = holdout_idx[s:e]
                        idx1, idx2 = cons_ind1_tensor[idx_b], cons_ind2_tensor[idx_b]
                        x1, x2 = X[idx1], X[idx2]
                        l_hat, _ = model_k.pair_logits(
                            x1, x2,
                            eps=1e-12,
                            rescale=EST_BELIEF_RESCALE,
                            rescale_mode=EST_BELIEF_RESCALE_MODE,
                            rescale_clamp=EST_BELIEF_RESCALE_CLAMP,
                            rescale_eps=EST_BELIEF_RESCALE_EPS
                        )
                        hat_l_oof[idx_b] = l_hat
            for m in self.estimators:
                m.train()
            return hat_l_oof.detach()

        # -------------------- NEW: iteration-to-iteration action helpers -------------------- #
        def _reset_linear(layer: nn.Linear):
            if layer is None:
                return
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

        def _add_noise_linear(layer: nn.Linear, std: float):
            if layer is None:
                return
            with torch.no_grad():
                layer.weight.add_(torch.randn_like(layer.weight) * float(std))
                if layer.bias is not None:
                    layer.bias.add_(torch.randn_like(layer.bias) * float(std))

        def _get_last_linear_from_seq(seq: nn.Sequential):
            last = None
            try:
                for m in reversed(list(seq)):
                    if isinstance(m, nn.Linear):
                        last = m
                        break
            except Exception:
                last = None
            return last

        def _apply_inter_iter_action(iter_id_next: int):
            """
            Called at iteration boundary: after user block ends, before refine step begins.
            iter_id_next is the NEW iter id (>=1).
            """
            nonlocal est_opts, corr_opt, corr_opts

            if INTER_ITER_ACTION == "none":
                return

            if INTER_ITER_ACTION == "reset_last":
                # enforce optimizer reset (already checked)
                print(f"[IterAction] iter={iter_id_next}: reset last layer for estimator/corrector/user")

                # estimator: reset each fold _enc_mu
                for k in range(K_FOLD):
                    _reset_linear(self.estimators[k]._enc_mu)

                # corrector: reset last linear (per expert)
                for kk in expert_keys:
                    last_lin = _get_last_linear_from_seq(self.correctors[kk].net)
                    _reset_linear(last_lin)

                # user: reset embedding projection (last layer to z)
                _reset_linear(self._enc_mu)

                # since we reset last layers, optimizer states must be reset too:
                # (and RESET_OPTIMIZER_EACH_ITER is True, so these caches won't be used; clear for safety)
                est_opts = [None for _ in range(K_FOLD)]
                corr_opt = None
                corr_opts = {k: None for k in expert_keys}

            elif INTER_ITER_ACTION == "noise_last":
                print(f"[IterAction] iter={iter_id_next}: add noise to last layer (std={INTER_ITER_NOISE_STD}) for estimator/corrector/user")

                for k in range(K_FOLD):
                    _add_noise_linear(self.estimators[k]._enc_mu, INTER_ITER_NOISE_STD)

                for kk in expert_keys:
                    last_lin = _get_last_linear_from_seq(self.correctors[kk].net)
                    _add_noise_linear(last_lin, INTER_ITER_NOISE_STD)

                _add_noise_linear(self._enc_mu, INTER_ITER_NOISE_STD)

            else:
                raise ValueError(f"Unknown INTER_ITER_ACTION: {INTER_ITER_ACTION}")

        # -------------------- train one estimator fold -------------------- #
        def _build_estimator_optimizer(model_k: nn.Module, est_lr: float):
            param_main = []
            param_mt = []
            for n, p in model_k.named_parameters():
                if ("_m_raw" in n) or ("_T_raw" in n):
                    param_mt.append(p)
                else:
                    param_main.append(p)
            opt_local = optim.Adam(
                [{"params": param_main, "lr": est_lr},
                 {"params": param_mt, "lr": est_lr * MT_LR_MULTIPLIER}],
                weight_decay=0.0
            )
            return opt_local

        def _train_one_estimator_fold(
            k: int,
            target_prob: torch.Tensor,
            sample_w: torch.Tensor,
            info_w: torch.Tensor,
            est_epochs: int,
            est_lr: float
        ):
            nonlocal est_opts

            model_k = self.estimators[k]
            model_k.train()

            holdout = self._fold_indices[k]
            mask = torch.ones(N, dtype=torch.bool, device=device)
            mask[holdout] = False
            train_idx = torch.where(mask)[0]

            # Visible in-fold samples for this estimator: all unique sample indices appearing in
            # training pairs of the current fold. This matches the user-side reconstruction logic
            # more closely than reconstructing only the current pair endpoints.
            visible_idx = torch.unique(
                torch.cat([cons_ind1_tensor[train_idx], cons_ind2_tensor[train_idx]], dim=0),
                sorted=False
            )
            n_pair_batches = int(math.ceil(float(train_idx.numel()) / float(batch_size))) if train_idx.numel() > 0 else 0
            vis_batchsize = int(math.ceil(float(visible_idx.numel()) / float(max(n_pair_batches, 1)))) if visible_idx.numel() > 0 else 0

            # optimizer with separate LR for estimator's (m,T) (same multiplier style as user)
            if RESET_OPTIMIZER_EACH_ITER:
                opt = _build_estimator_optimizer(model_k, est_lr)
            else:
                if est_opts[k] is None:
                    est_opts[k] = _build_estimator_optimizer(model_k, est_lr)
                opt = est_opts[k]

            bce = nn.BCEWithLogitsLoss(reduction="none")

            for ep in range(est_epochs):
                perm_pairs = train_idx[torch.randperm(train_idx.numel(), device=device)]
                perm_visible = visible_idx[torch.randperm(visible_idx.numel(), device=device)] if visible_idx.numel() > 0 else visible_idx

                total, total_pair, total_recon = 0.0, 0.0, 0.0
                pair_count, recon_count = 0, 0

                for batch_id, s in enumerate(range(0, perm_pairs.numel(), batch_size)):
                    e = min(perm_pairs.numel(), s + batch_size)
                    idx_b = perm_pairs[s:e]
                    idx1, idx2 = cons_ind1_tensor[idx_b], cons_ind2_tensor[idx_b]
                    x1, x2 = X[idx1], X[idx2]
                    y_b = target_prob[idx_b].detach()

                    if sample_w is not None:
                        w_b = sample_w[idx_b].detach()
                    else:
                        w_b = torch.ones_like(y_b)

                    if info_w is not None:
                        w_b = w_b * info_w[idx_b].detach()

                    opt.zero_grad()
                    logits, _ = model_k.pair_logits(
                        x1, x2,
                        eps=1e-12,
                        rescale=EST_BELIEF_RESCALE,
                        rescale_mode=EST_BELIEF_RESCALE_MODE,
                        rescale_clamp=EST_BELIEF_RESCALE_CLAMP,
                        rescale_eps=EST_BELIEF_RESCALE_EPS
                    )

                    loss_vec = bce(logits, y_b)
                    loss_pair = (loss_vec * w_b).mean()

                    if perm_visible.numel() > 0:
                        vis_start = batch_id * vis_batchsize
                        vis_end = min(perm_visible.numel(), (batch_id + 1) * vis_batchsize)
                        if vis_start < vis_end:
                            px = X[perm_visible[vis_start:vis_end]]
                            _, _, xr_vis = model_k.forward_autoencoder(px, eps=1e-12)
                            loss_recon = self.recon_loss(px, xr_vis)
                            vis_bs = (vis_end - vis_start)
                        else:
                            loss_recon = torch.tensor(0.0, device=device)
                            vis_bs = 0
                    else:
                        loss_recon = torch.tensor(0.0, device=device)
                        vis_bs = 0

                    loss = loss_pair + lam * loss_recon
                    loss.backward()
                    clip_grad_norm_(model_k.parameters(), max_norm=1.0)   # 5.0-->1.0
                    opt.step()

                    pair_bs = (e - s)
                    total += float(loss.detach()) * pair_bs
                    total_pair += float(loss_pair.detach()) * pair_bs
                    total_recon += float(loss_recon.detach()) * max(vis_bs, 1)
                    pair_count += pair_bs
                    recon_count += vis_bs

                if (ep == 0) or ((ep + 1) % 10 == 0):
                    m_val, T_val = model_k._get_sigmoidlink_params()
                    print(f"[Estimator-{k}] ep={ep+1}/{est_epochs} loss={total/max(pair_count,1):.6f} pair={total_pair/max(pair_count,1):.6f} recon={total_recon/max(recon_count,1):.6f} | (m={m_val.item():.6f}, T={T_val.item():.6f})")

        def _train_kfold_estimators(target_prob: torch.Tensor, w_main: torch.Tensor, info_w: torch.Tensor, est_epochs: int):
            for k in range(K_FOLD):
                _train_one_estimator_fold(
                    k=k,
                    target_prob=target_prob,
                    sample_w=w_main,
                    info_w=info_w,
                    est_epochs=est_epochs,
                    est_lr=EST_LR,
                )

        # -------------------- corrector training (FIXED for RESET_OPTIMIZER_EACH_ITER=False) -------------------- #
        def _build_corrector_optimizer():
            return optim.Adam(self.corrector.parameters(), lr=CORR_LR, weight_decay=0.0)
        
        def _corr_squash(eps_raw: torch.Tensor) -> torch.Tensor:
            """Squash corrector output to a bounded range for stability in probability space."""
            if CORR_PROB_USE_TANH:
                return torch.tanh(eps_raw)
            return eps_raw

        def _apply_ycorr_bound(y_corr_pre: torch.Tensor) -> torch.Tensor:
            """Softly map y_corr_pre into (0, 1)."""
            tau = float(SOFTCLIP_TAU)
            return (F.softplus(tau * y_corr_pre) - F.softplus(tau * (y_corr_pre - 1.0))) / tau

        def _prepare_gap_reference(s_prob: torch.Tensor) -> torch.Tensor:
            """Keep gap computation in the same soft-bounded probability space as y_corr."""
            return _apply_ycorr_bound(s_prob)

        def _train_corrector(delta: torch.Tensor, max_epochs: int, stage_name: str):
            nonlocal corr_opt

            self.corrector.train()
            if RESET_OPTIMIZER_EACH_ITER:
                opt = _build_corrector_optimizer()
            else:
                if corr_opt is None:
                    corr_opt = _build_corrector_optimizer()
                opt = corr_opt

            idx_train = self._corrector_train_idx
            idx_val = self._corrector_val_idx

            best_val = float("inf")
            best_state = None
            patience_ctr = 0

            def _smooth_l1_with_beta(pred: torch.Tensor, tgt: torch.Tensor, beta: float) -> torch.Tensor:
                # Same form as PyTorch SmoothL1Loss(beta=...)
                diff = pred - tgt
                abs_diff = diff.abs()
                beta_t = torch.tensor(beta, device=pred.device, dtype=pred.dtype)
                loss = torch.where(abs_diff < beta_t, 0.5 * (diff ** 2) / beta_t, abs_diff - 0.5 * beta_t)
                return loss.mean()

            def _main_reg_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
                if CORR_LOSS_TYPE == "huber":
                    beta = CORR_HUBER_BETA
                    return _smooth_l1_with_beta(pred, tgt, beta=beta)
                elif CORR_LOSS_TYPE == "l1":
                    return F.l1_loss(pred, tgt, reduction="mean")
                elif CORR_LOSS_TYPE == "l2":
                    return F.mse_loss(pred, tgt, reduction="mean")
                else:
                    raise ValueError(f"Unknown CORR_LOSS_TYPE: {CORR_LOSS_TYPE}")

            def _eval(idx_eval: torch.Tensor):
                self.corrector.eval()
                with torch.no_grad():
                    total, count = 0.0, 0
                    for s in range(0, idx_eval.numel(), CORR_BATCH_SIZE):
                        e = min(idx_eval.numel(), s + CORR_BATCH_SIZE)
                        idx_b = idx_eval[s:e]
                        feat = _build_pairfeat(idx_b)
                        eps_pred_raw = self.corrector(feat)
                        eps_pred = _corr_squash(eps_pred_raw)        
                        target = delta[idx_b]
                        main = _main_reg_loss(eps_pred, target)
                        reg = (eps_pred ** 2).mean()
                        loss = main + CORR_LAMBDA_EPS * reg
                        total += float(loss.detach()) * (e - s)
                        count += (e - s)
                self.corrector.train()
                return total / max(count, 1)

            for ep in range(max_epochs):
                perm = idx_train[torch.randperm(idx_train.numel(), device=device)]
                total, count = 0.0, 0

                for s in range(0, perm.numel(), CORR_BATCH_SIZE):
                    e = min(perm.numel(), s + CORR_BATCH_SIZE)  
                    idx_b = perm[s:e]
                    feat = _build_pairfeat(idx_b)
                    opt.zero_grad()
                    eps_pred_raw = self.corrector(feat)
                    eps_pred = _corr_squash(eps_pred_raw)       
                    target = delta[idx_b]
                    main = _main_reg_loss(eps_pred, target)
                    reg = (eps_pred ** 2).mean()                
                    loss = main + CORR_LAMBDA_EPS * reg
                    loss.backward()
                    clip_grad_norm_(self.corrector.parameters(), max_norm=1.0)
                    opt.step()

                    total += float(loss.detach()) * (e - s)
                    count += (e - s)

                train_loss = total / max(count, 1)

                if CORR_VAL_CONTROL and (idx_val is not None) and (idx_val.numel() > 0):
                    val_loss = _eval(idx_val)
                    improved = val_loss < (best_val - 1e-6)
                    if improved:
                        best_val = val_loss
                        best_state = {k: v.detach().cpu().clone() for k, v in self.corrector.state_dict().items()}
                        patience_ctr = 0
                    else:
                        patience_ctr += 1
                    if patience_ctr >= CORR_PATIENCE:
                        break
                else:
                    val_loss = float("nan")

                if (ep == 0) or ((ep + 1) % 5 == 0):
                    print(f"[Corrector-{stage_name}] ep={ep+1}/{max_epochs} train={train_loss:.6f} val={val_loss:.6f}")

            if (best_state is not None) and CORR_VAL_CONTROL:
                self.corrector.load_state_dict(best_state, strict=True)

            self.corrector.eval()
            eps_all = torch.zeros(N, device=device)
            with torch.no_grad():
                for start in range(0, N, CORR_BATCH_SIZE):
                    end = min(N, start + CORR_BATCH_SIZE)
                    if start >= end:
                        break
                    idx_b = torch.arange(start, end, device=device)
                    feat = _build_pairfeat(idx_b)
                    eps_raw = self.corrector(feat)
                    eps_all[start:end] = _corr_squash(eps_raw)   
            self.corrector.train()
            return eps_all.detach()

        # -------------------- NEW: multi-expert wrapper for corrector training -------------------- #
        # Keep _train_corrector() unchanged (loss/val early-stop preserved).
        # This wrapper:
        #   - trains each per-expert corrector ONLY on its own constraint subset
        #   - returns a merged eps_all vector, where each constraint uses its expert's corrector prediction
        def _train_correctors_multi(delta: torch.Tensor, max_epochs: int, stage_name: str):
            nonlocal corr_opt, corr_opts

            eps_merged = torch.zeros(N, device=device)
            for k in expert_keys:
                idx_all_k = expert_idx_dict[k]
                if idx_all_k.numel() == 0:
                    continue

                # swap in expert corrector + split
                self.corrector = self.correctors[k]
                self._corrector_train_idx = self._corrector_train_idx_dict[k]
                self._corrector_val_idx = self._corrector_val_idx_dict[k]

                # swap optimizer cache (so _train_corrector remains unchanged)
                corr_opt = corr_opts.get(k, None)

                eps_full = _train_corrector(delta=delta, max_epochs=max_epochs, stage_name=f"{stage_name}_eid{k}")
                corr_opts[k] = corr_opt

                # only take eps on this expert's constraints
                eps_merged[idx_all_k] = eps_full[idx_all_k]

            return eps_merged.detach()

        def _plot_residual_hist(resid: torch.Tensor, title: str, save_path: str, bins: int = 60):
            os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
            r = resid.detach().cpu().numpy()
            plt.figure(figsize=(6, 4))
            plt.hist(r, bins=bins, alpha=0.75)
            plt.title(title)
            plt.xlabel("value")
            plt.ylabel("count")
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close()

        # ==================== compute warm-up info weights ==================== #
        with torch.no_grad():
            mu_y = cons_y.mean().item()
            info_weight = self._compute_confidence_weights(cons_y, mu_override=mu_y) if USE_INFOWEIGHT_WARMUP else None

        # ==================== user optimizer builder ==================== #
        def _build_user_optimizer():
            if PAIRWISE_MODE == "sigmoidlink":
                param_groups = [
                    {"params": [p for n, p in self.named_parameters() if ("_m_raw" not in n and "_T_raw" not in n)], "lr": lr},
                    {"params": [self._m_raw, self._T_raw], "lr": lr * MT_LR_MULTIPLIER},
                ]
                return optim.Adam(param_groups, weight_decay=0.0)
            else:
                return optim.Adam(self.parameters(), lr=lr, weight_decay=0.0)

        # ============================================================
        # Iteration 0: Warm-up (Estimator supervised by y_obs)
        # ============================================================
        print("========== Iter 0 (warm-up): Estimator(y_obs + InfoWeight) → Corrector → y_sup,w → User ==========")

        _train_kfold_estimators(
            target_prob=cons_y,
            w_main=None,
            info_w=info_weight,
            est_epochs=WARMUP_EST_EPOCHS,
        )

        hat_l_oof = _compute_oof_logits()
        hat_s_oof = torch.sigmoid(hat_l_oof)

        # -------------------- Corrector + fusion -------------------- #

        delta = hat_s_oof - cons_y
        eps_all = _train_correctors_multi(delta=delta, max_epochs=CORR_MAX_EPOCHS_WARMUP, stage_name="warmup_prob")
        y_corr_pre = cons_y + eps_all
        y_corr = _apply_ycorr_bound(y_corr_pre)
        s_gap_ref = _prepare_gap_reference(hat_s_oof)

        gap = (s_gap_ref - y_corr).abs()
        w_main = (1.0 - gap).clamp(0.0, 1.0) ** float(W_GAMMA_PROB)

        # (NEW) Corruption-detection metrics at iter=0: score = gap (equivalently 1-w_main)
        final_corruption_auroc, final_corruption_ap = _log_corruption_metrics(iter_id_now=0, stage="iter0_init", score_tensor=gap)

        n_vec = float(n0) * w_main
        denom = float(lambda_bc) + n_vec

        if YSUP_PRIOR_SOURCE == "y_obs":
            y_prior = cons_y
        elif YSUP_PRIOR_SOURCE == "hat_s_oof":
            y_prior = torch.sigmoid(hat_l_oof).clamp(eps_global, 1.0 - eps_global)
        elif YSUP_PRIOR_SOURCE == "warmup_yobs_then_user":
            y_prior = cons_y   # iter0: anchor on expert
        else:
            raise ValueError(f"Unknown YSUP_PRIOR_SOURCE: {YSUP_PRIOR_SOURCE}")

        y_sup = (float(lambda_bc) * y_prior + n_vec * y_corr) / (denom + 1e-8)

        hat_s_user_latest = None  # updated after each user block

        if PLOT_RESIDUAL_HISTS and plot_3D_path is not None:
            out_dir = plot_3D_path
            _plot_residual_hist(
                resid=delta,
                title="Residual-1: delta_s = sigmoid(hat_l_oof) - y_obs",
                save_path=os.path.join(out_dir, "hist_residual1_delta_iter0.png"),
            )
            _plot_residual_hist(
                resid=gap,
                title="Residual-2: gap_s = |gap_ref(s_oof) - y_corr|",
                save_path=os.path.join(out_dir, "hist_residual2_gap_iter0.png"),
            )

        # ==================== main loop: user blocks + refine iterations ==================== #
        user_opt = _build_user_optimizer()
        global_user_epoch = 0
        iter_id = 0
        min_loss = 1e10
        stop_training = False

        while (global_user_epoch < epochs) and (iter_id < ECI_MAX_ITERS) and (not stop_training):
            block_epochs = min(refresh_period, epochs - global_user_epoch)
            if iter_id == 0:
                block_epochs = INIT_USER_EPOCHS
            stage_name = "warmup_user" if iter_id == 0 else "refine_user"
            print(f"[User block] iter={iter_id} stage={stage_name} epochs={block_epochs} (global_user_epoch={global_user_epoch})")

            for _ in range(block_epochs):
                epoch = global_user_epoch

                # 3D visualization (user)
                if plot_3D_path is not None and ((epoch == 0) or ((epoch + 1) % VIS_EVERY_USER_EPOCH == 0)):
                    os.makedirs(plot_3D_path, exist_ok=True)
                    save_path = os.path.join(plot_3D_path, f"3d_sphere_user_epoch{epoch+1}.png")
                    self.visualize_3d_sphere(
                        X, y, epoch=epoch, train_ACC=None,
                        num_samples=2000, num_cons=200,
                        save_path=save_path, stage=f"user_{stage_name}",
                        mergedCons=mergedCons
                    )

                # ---- eval losses (no grad) ---- #
                self.eval()
                with torch.no_grad():
                    sum_pairwise, count_pairs = 0.0, 0
                    for start in range(0, N, batch_size):
                        end = min(N, start + batch_size)
                        if start >= end:
                            break
                        idx = torch.arange(start, end, device=device)
                        idx1, idx2 = cons_ind1_tensor[idx], cons_ind2_tensor[idx]
                        x1, x2 = X[idx1], X[idx2]
                        target_batch = y_sup[idx].detach()
                        weight_batch = w_main[idx].detach()

                        z1 = self._get_latent(x1, normalize=False)
                        z2 = self._get_latent(x2, normalize=False)
                        per_pair_loss = self.pairwise_loss(
                            z1, z2, soft_labels=target_batch, eps=eps_global,
                            weighted=True, external_weights=weight_batch, mode=PAIRWISE_MODE,
                            return_per_sample=True
                        )
                        sum_pairwise += per_pair_loss.sum()
                        count_pairs += per_pair_loss.numel()

                    loss_pairwise_train = sum_pairwise / max(count_pairs, 1)

                    inputs_all = Variable(X)
                    _, xr_all, _ = self.forward(inputs_all)
                    loss_recon_train = self.recon_loss(inputs_all, xr_all)
                    loss_pair_recon_train = loss_pairwise_train + lam * loss_recon_train

                    # early stop (legacy style)
                    try:
                        delta_loss = loss_pair_recon_train.item() - min_loss
                        delta_ratio = delta_loss / max(min_loss, 1e-12)
                        if loss_pair_recon_train.item() < min_loss:
                            min_loss = loss_pair_recon_train.item()
                        if epoch > soft_epochs and delta_ratio < tol:
                            stop_training = True
                    except Exception:
                        pass

                self.train()
                if stop_training:
                    print("[EarlyStop] triggered.")
                    break

                # ---- metrics ---- #
                if y_tensor is not None:
                    acc_train, nmi_train, ari_train = self.predict(X, y_tensor)
                else:
                    acc_train, nmi_train, ari_train = 0.0, 0.0, 0.0
                acc_test, nmi_test, ari_test = 0.0, 0.0, 0.0

                # ---- special constraints monitoring ---- #
                special_mask = (cons_is_special_tensor == 1)
                if special_mask.sum() > 0:
                    with torch.no_grad():
                        special_cons_y_mean = cons_y[special_mask].mean().item()
                        if hat_s_user_latest is not None:
                            special_hat_s_mean = hat_s_user_latest[special_mask].mean().item()
                        else:
                            special_hat_s_mean = 0.0
                        special_w_mean = w_main[special_mask].mean().item()
                        special_n_mean = n_vec[special_mask].mean().item()
                        special_s_bc_mean = y_sup[special_mask].mean().item()
                else:
                    special_cons_y_mean = 0.0
                    special_hat_s_mean = 0.0
                    special_w_mean = 0.0
                    special_n_mean = 0.0
                    special_s_bc_mean = 0.0

                # ---- feature norm ---- #
                if record_feature_norm:
                    self.eval()
                    with torch.no_grad():
                        z_all, _, _ = self.forward(Variable(X))
                        z_norm = torch.norm(z_all, p=2, dim=1)
                        norm_avg = torch.mean(z_norm).item()
                        norm_std = torch.std(z_norm).item()
                    self.train()
                else:
                    norm_avg, norm_std = 0.0, 0.0

                # ---- train one user epoch ---- #
                perm_cons = torch.randperm(N, device=device)
                perm_X = torch.randperm(X_num, device=device)
                X_shuff = X[perm_X]
                total_loss_pairwise, total_loss_recon = 0.0, 0.0

                for cons_batch_idx in range(mergedCons_num_batch):
                    cons_start = cons_batch_idx * batch_size
                    cons_end = min(N, (cons_batch_idx + 1) * batch_size)
                    if cons_start >= cons_end:
                        break
                    batch_indices = perm_cons[cons_start:cons_end]
                    idx1, idx2 = cons_ind1_tensor[batch_indices], cons_ind2_tensor[batch_indices]
                    target_batch = y_sup[batch_indices].detach()
                    weight_batch = w_main[batch_indices].detach()
                    x1, x2 = X[idx1], X[idx2]

                    user_opt.zero_grad()

                    z1 = self._get_latent(x1, normalize=False)
                    z2 = self._get_latent(x2, normalize=False)
                    per_pair_loss_batch = self.pairwise_loss(
                        z1, z2, soft_labels=target_batch, eps=eps_global,
                        weighted=True, external_weights=weight_batch, mode=PAIRWISE_MODE,
                        return_per_sample=True
                    )
                    loss_pairwise_batch = per_pair_loss_batch.mean()

                    x_start = cons_batch_idx * X_batchsize
                    x_end = min(X_num, (cons_batch_idx + 1) * X_batchsize)
                    px = X_shuff[x_start:x_end]
                    inputs = Variable(px)
                    _, xr, _ = self.forward(inputs)
                    loss_recon = self.recon_loss(inputs, xr)

                    loss = loss_pairwise_batch + lam * loss_recon

                    loss.backward()
                    clip_grad_norm_(self.parameters(), max_norm=1.0)
                    user_opt.step()

                    total_loss_pairwise += loss_pairwise_batch.detach() * (cons_end - cons_start)
                    total_loss_recon += loss_recon.detach() * (x_end - x_start)

                if epoch % 10 == 0:
                    m_val, T_val = self._get_sigmoidlink_params()
                    print(f"  [User] epoch={epoch} pair={float(total_loss_pairwise):.5f} recon={float(total_loss_recon):.5f} "
                          f"| SigmoidLink(m={m_val.item():.6f}, T={T_val.item():.6f})")

                # ---- log row ---- #
                delta_abs_mean = float(delta.abs().mean().item())
                delta_abs_std = float(delta.abs().std().item())
                gap_mean = float(gap.mean().item())
                gap_std = float(gap.std().item())

                if record_feature_norm:
                    row = [
                        epoch + 1, iter_id, stage_name,
                        float(loss_pairwise_train.item()), float(loss_recon_train.item()), float(loss_pair_recon_train.item()),
                        acc_train, acc_test, nmi_train, nmi_test, ari_train, ari_test,
                        norm_avg, norm_std,
                        special_cons_y_mean, special_hat_s_mean, special_w_mean, special_n_mean, special_s_bc_mean,
                        delta_abs_mean, delta_abs_std, gap_mean, gap_std
                    ]
                else:
                    row = [
                        epoch + 1, iter_id, stage_name,
                        float(loss_pairwise_train.item()), float(loss_recon_train.item()), float(loss_pair_recon_train.item()),
                        acc_train, acc_test, nmi_train, nmi_test, ari_train, ari_test,
                        special_cons_y_mean, special_hat_s_mean, special_w_mean, special_n_mean, special_s_bc_mean,
                        delta_abs_mean, delta_abs_std, gap_mean, gap_std
                    ]
                with open(record_log_dir, "a", newline="") as csvfile:
                    csv.writer(csvfile).writerow(row)

                global_user_epoch += 1
                if global_user_epoch >= epochs:
                    break

            # -------------------- After user block: compute user-belief -------------------- #
            hat_l_user, hat_s_user = _compute_user_belief_all()
            hat_s_user_latest = hat_s_user

            if external_diag_enabled:
                _run_external_diagnostic_snapshot(iter_now=iter_id, stage_now=stage_name)

            if stop_training or global_user_epoch >= epochs:
                break

            # -------------------- Refine Estimator+Corrector -------------------- #
            iter_id += 1
            if iter_id >= ECI_MAX_ITERS:
                break

            # ===== NEW: apply iteration-to-iteration action (anti-freeze) =====
            _apply_inter_iter_action(iter_id)

            print(f"[Refine] iter={iter_id}: Estimator(hat_s_user,w) → Corrector → update y_sup,w (w=(1-gap)^gamma in prob-space)")

            if RESET_OPTIMIZER_EACH_ITER:
                user_opt = _build_user_optimizer()
                # estimator/corrector optimizers are rebuilt inside training funcs when RESET_OPTIMIZER_EACH_ITER=True

            # Estimator trains on user belief, weighted by w_main
            _train_kfold_estimators(
                target_prob=hat_s_user,
                w_main=w_main,
                info_w=None,
                est_epochs=REFINE_EST_EPOCHS,
            )

            # New OOF logits
            hat_l_oof = _compute_oof_logits()
            hat_s_oof = torch.sigmoid(hat_l_oof)

            # Corrector refine
            delta = hat_s_oof - cons_y
            eps_all = _train_correctors_multi(delta=delta, max_epochs=CORR_MAX_EPOCHS_REFINE, stage_name=f"refine{iter_id}_prob")
            y_corr_pre = cons_y + eps_all
            y_corr = _apply_ycorr_bound(y_corr_pre)

            s_gap_ref = _prepare_gap_reference(hat_s_oof)
            gap = (s_gap_ref - y_corr).abs()
            w_main = (1.0 - gap).clamp(0.0, 1.0) ** float(W_GAMMA_PROB)

            # (NEW) Corruption-detection metrics at each ECU refine iteration: score = gap (equivalently 1-w_main)
            final_corruption_auroc, final_corruption_ap = _log_corruption_metrics(iter_id_now=iter_id, stage=f"iter{iter_id}_refine", score_tensor=gap)

            # fusion update (shared)
            n_vec = float(n0) * w_main
            denom = float(lambda_bc) + n_vec

            if YSUP_PRIOR_SOURCE == "y_obs":
                y_prior = cons_y
            elif YSUP_PRIOR_SOURCE == "hat_s_oof":
                y_prior = torch.sigmoid(hat_l_oof).clamp(eps_global, 1.0 - eps_global)
            elif YSUP_PRIOR_SOURCE == "warmup_yobs_then_user":
                y_prior = hat_s_user.detach().clamp(eps_global, 1.0 - eps_global)  # iter>=1: anchor on previous user belief
            else:
                raise ValueError(f"Unknown YSUP_PRIOR_SOURCE: {YSUP_PRIOR_SOURCE}")

            y_sup = (float(lambda_bc) * y_prior + n_vec * y_corr) / (denom + 1e-8)

            if PLOT_RESIDUAL_HISTS and plot_3D_path is not None:
                out_dir = plot_3D_path
                _plot_residual_hist(
                    resid=delta,
                    title=f"Residual-1: delta_s (iter={iter_id})",
                    save_path=os.path.join(out_dir, f"hist_residual1_delta_iter{iter_id}.png"),
                )
                _plot_residual_hist(
                    resid=gap,
                    title=f"Residual-2: gap_s = |gap_ref(s_oof) - y_corr| (iter={iter_id})",
                    save_path=os.path.join(out_dir, f"hist_residual2_gap_iter{iter_id}.png"),
                )

        # ==================== training end: save feature ==================== #
        if record_feature_dir is not None:
            latent = self.encodeBatch(X).cpu()
            torch.save(latent, record_feature_dir)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if external_diag_enabled:
            return {
                "last_epoch": global_user_epoch - 1,
                "final_corruption_auroc": final_corruption_auroc,
                "final_corruption_ap": final_corruption_ap,
                "external_diagnostic_final": external_diag_last,
            }
        if cons_is_special is not None:
            return (global_user_epoch - 1, final_corruption_auroc, final_corruption_ap)
        return global_user_epoch - 1

    # ========================================================================= #
    # -------------------------- assignment wrappers -------------------------- #
    # ========================================================================= #
    def assign_Kmeans(
        self, record_log_dir,
        cons_ind1, cons_ind2, cons_y_soft,
        X, y=None, test_X=None, test_y=None,
        plot_3D_path=None, specific_K=None, n_init=50
    ):
        return PP_utils.assign_Kmeans(
            self, record_log_dir,
            cons_ind1, cons_ind2, cons_y_soft,
            X, y=y, test_X=test_X, test_y=test_y,
            plot_3D_path=plot_3D_path, specific_K=specific_K, n_init=n_init
        )

    def assign_Hierarchical(
        self, record_log_dir,
        cons_ind1, cons_ind2, cons_y_soft,
        X, y=None, test_X=None, test_y=None,
        plot_3D_path=None, specific_K=None, method="ward"
    ):
        return PP_utils.assign_Hierarchical(
            self, record_log_dir,
            cons_ind1, cons_ind2, cons_y_soft,
            X, y=y, test_X=test_X, test_y=test_y,
            plot_3D_path=plot_3D_path, specific_K=specific_K, method=method
        )


# Backward-compatible alias 
BCProbPair = ECI_BCProbPair
