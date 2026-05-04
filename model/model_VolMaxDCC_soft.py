import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import math
import csv
from lib.utils import acc, delta_label_sum
from sklearn.metrics.cluster import normalized_mutual_info_score
from sklearn.metrics import adjusted_rand_score


class VolMaxDCC(nn.Module):
    def __init__(self, input_dim, n_clusters, hidden_layers, activation="relu", is_B_trainable=True, B_init=None):
        super(VolMaxDCC, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = self.buildNetwork(input_dim, n_clusters, hidden_layers, activation)

        self.is_B_trainable = is_B_trainable
        const = 1.0
        if is_B_trainable:
            B_init = const * torch.eye(n_clusters)
            B_init[B_init == 0] = -const
            self._B = nn.Parameter(B_init, requires_grad=True)
            self._sigmoid = nn.Sigmoid()
        else:
            if B_init is None:
                self._B = torch.eye(n_clusters).to(self.device)
            else:
                self._B = torch.from_numpy(B_init.astype(np.float32)).to(self.device)
            self._sigmoid = lambda x: x

        self.to(self.device)

    def _get_B(self):
        return self._sigmoid(self._B)

    def buildNetwork(self, input_dim, n_clusters, hidden_layers, activation="relu"):
        layers_list = []
        layers = [input_dim] + hidden_layers + [n_clusters]
        for i in range(1, len(layers)):
            layers_list.append(nn.Linear(layers[i - 1], layers[i]))
            if i < len(layers) - 1:
                if activation == "relu":
                    layers_list.append(nn.ReLU())
                elif activation == "sigmoid":
                    layers_list.append(nn.Sigmoid())
                layers_list.append(nn.Dropout(0))
        layers_list.append(nn.Softmax(dim=1))
        return nn.Sequential(*layers_list)

    def soft_assign(self, X):
        X = X.to(self.device)
        output = self.net(X)
        return output

    def predict(self, q):
        y_pred = torch.argmax(q, dim=1).data.cpu().numpy()
        return y_pred

    def evaluate(self, y, y_pred):
        the_acc = acc(y, y_pred)
        the_nmi = normalized_mutual_info_score(y, y_pred)
        the_ari = adjusted_rand_score(y, y_pred)
        return the_acc, the_nmi, the_ari

    def compute_loss_1(self, B, q1, q2, type_values, sample_weights=None):
        link_pred_probs = torch.mul(torch.matmul(q1, B), q2).sum(-1)
        epsilon = 1e-6
        link_pred_probs = torch.clamp(link_pred_probs, min=epsilon, max=1 - epsilon)
        loss_vec = F.binary_cross_entropy(link_pred_probs, type_values.float(), reduction='none')
        if sample_weights is not None:
            w = sample_weights.float().to(loss_vec.device)
            return torch.sum(loss_vec * w) / (torch.sum(w) + 1e-12)
        return loss_vec.mean()

    def compute_loss_2(self, F):
        eps = 1e-6
        F_cpu = F.to('cpu')
        cov_cpu = F_cpu.t().mm(F_cpu)
        K = cov_cpu.size(0)
        cov_cpu = cov_cpu + eps * torch.eye(K, dtype=cov_cpu.dtype)
        sign, logabsdet = torch.slogdet(cov_cpu)
        return logabsdet.to(self.device)

    def compute_loss(self, B, q1, q2, type_values, lam, X, sample_weights=None):
        loss_1 = self.compute_loss_1(B, q1, q2, type_values, sample_weights=sample_weights)
        if self.is_B_trainable:
            N = X.size(0)
            N_prime = min(10000, int(N))
            indices = torch.randperm(N, device=X.device)[:N_prime]
            X_sub = X[indices, :]
            F = self.soft_assign(X_sub)
            loss_2 = self.compute_loss_2(F)
            loss = loss_1 - lam * loss_2
            return loss, loss_1, loss_2
        else:
            return loss_1, loss_1, loss_1

    def satisfied_constraints_soft(self, mergedConstraints, y_pred):
        if mergedConstraints.size == 0:
            return 1.1
        total_satisfaction = 0.0
        count = 0
        for constraint in mergedConstraints:
            i, j, y_soft = constraint[:3]
            i, j = int(i), int(j)
            if y_pred[i] == y_pred[j]:
                satisfaction = float(y_soft)
            else:
                satisfaction = 1.0 - float(y_soft)
            total_satisfaction += satisfaction
            count += 1
        return total_satisfaction / count if count > 0 else 0.0

    def prepare_soft_constraints(self, cons_ind1, cons_ind2, cons_y_soft):
        constraints = np.column_stack((cons_ind1, cons_ind2, cons_y_soft))
        np.random.shuffle(constraints)
        return constraints

    def fit(self,
            record_log_dir,
            cons_ind1, cons_ind2, cons_y_soft,
            X, y=None,
            test_X=None, test_y=None,
            lr=0.001,
            lam=0.01,
            batch_size=256,
            num_epochs=500,
            tol=1e-3,
            cons_expert_id=None,
            target_expert_id=None,
            expert_alpha=0.1,
            reweight_mode=False):

        print("=================================Training VolMaxDCC (Soft Constraints) ===================================")
        optimizer = torch.optim.SGD([
            {'params': [param for name, param in self.named_parameters() if name != '_B'], 'lr': lr},
            {'params': [self._B], 'lr': 0.1}
        ], weight_decay=0)

        if y is not None:
            y = y.cpu().numpy()
        if test_y is not None:
            test_y = test_y.cpu().numpy()

        num = X.shape[0]
        mergedCons = torch.from_numpy(self.prepare_soft_constraints(cons_ind1, cons_ind2, cons_y_soft)).float().to(self.device)
        mergedCons_num = mergedCons.shape[0]
        mergedCons_num_batch = int(math.ceil(1.0 * mergedCons_num / batch_size))

        if reweight_mode and (cons_expert_id is not None) and (target_expert_id is not None):
            cons_expert_id = np.asarray(cons_expert_id)
            sample_weights_np = np.where(cons_expert_id == int(target_expert_id), 1.0, float(expert_alpha)).astype(np.float32)
            sample_weights = torch.from_numpy(sample_weights_np).float().to(self.device)
        else:
            sample_weights = None

        print(f"Training with {mergedCons_num} soft constraints")
        print(f"Soft constraint value range: [{cons_y_soft.min():.4f}, {cons_y_soft.max():.4f}]")
        print(f"Soft constraint value mean: {cons_y_soft.mean():.4f}")
        if sample_weights is not None:
            sw_cpu = sample_weights.detach().cpu().numpy()
            print(f"Constraint weight range: [{sw_cpu.min():.4f}, {sw_cpu.max():.4f}]")
            print(f"Constraint weight mean: {sw_cpu.mean():.4f}")

        final_epoch, final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari = 0, 0, 0, 0, 0, 0, 0
        self.train()

        for epoch in range(num_epochs):
            final_epoch = epoch
            list_log = [epoch, 0, 0, 0, 0, 0, 0, 0, 0]

            self.eval()
            q = self.soft_assign(X)
            y_pred = self.predict(q)
            if y is not None:
                final_acc, final_nmi, final_ari = self.evaluate(y, y_pred)
                print(f"Epoch {epoch}: acc: {final_acc:.5f}, nmi: {final_nmi:.5f}, ari: {final_ari:.5f}")
                print("Satisfied soft constraints: %.5f" % self.satisfied_constraints_soft(mergedCons.cpu().numpy(), y_pred))
                list_log[3] = final_acc
                list_log[5] = final_nmi
                list_log[7] = final_ari
            if test_X is not None and test_y is not None:
                q_test = self.soft_assign(test_X)
                y_pred_test = self.predict(q_test)
                test_acc, test_nmi, test_ari = self.evaluate(test_y, y_pred_test)
                list_log[4] = test_acc
                list_log[6] = test_nmi
                list_log[8] = test_ari
            self.train()

            if epoch == 0:
                y_pred_last = y_pred
                delta_label = delta_label_sum(y_pred, y_pred_last) / num
            else:
                delta_label = delta_label_sum(y_pred, y_pred_last) / num
                y_pred_last = y_pred
            if epoch > 10 and delta_label < tol:
                print('delta_label ', delta_label, '< tol ', tol)
                print('Reach tolerance threshold. Stopping training.')
                break
            else:
                print('delta_label ', delta_label, '>= tol ', tol)

            total_pairwise_loss = 0.0
            temp_indices = np.random.permutation(np.arange(mergedCons.shape[0]))
            temp_indices = torch.from_numpy(temp_indices).to(self.device)
            reverse_temp_indices = torch.argsort(temp_indices.clone().detach())
            mergedCons = mergedCons[temp_indices]
            if sample_weights is not None:
                sample_weights = sample_weights[temp_indices]

            for cons_batch_idx in range(mergedCons_num_batch):
                start = cons_batch_idx * batch_size
                end = min(mergedCons_num, (cons_batch_idx + 1) * batch_size)
                batch = mergedCons[start:end]
                px1 = X[batch[:, 0].long()]
                px2 = X[batch[:, 1].long()]
                type_values = batch[:, 2]
                batch_weights = sample_weights[start:end] if sample_weights is not None else None
                q1 = self.soft_assign(px1)
                q2 = self.soft_assign(px2)
                lossY, _, _ = self.compute_loss(self._get_B(), q1, q2, type_values, lam, X, sample_weights=batch_weights)
                total_pairwise_loss += lossY.detach() * len(px1)
                optimizer.zero_grad()
                lossY.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
                optimizer.step()
            total_pairwise_loss = total_pairwise_loss / mergedCons_num
            print('Pairwise Total:', float(total_pairwise_loss.cpu()))

            mergedCons = mergedCons[reverse_temp_indices]
            if sample_weights is not None:
                sample_weights = sample_weights[reverse_temp_indices]

            if not os.path.exists(record_log_dir):
                with open(record_log_dir, 'w') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(['epoch', 'lossY_train', 'lossY_test', 'acc_train', 'acc_test', 'nmi_train', 'nmi_test', 'ari_train', 'ari_test'])
            with open(record_log_dir, 'a') as csvfile:
                csv.writer(csvfile).writerow(list_log)

        return final_epoch, final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari
