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



def buildNetwork(layers, activation="relu", dropout=0):
    net = []
    for i in range(1, len(layers)):
        net.append(nn.Linear(layers[i-1], layers[i]))
        if activation=="relu":
            net.append(nn.ReLU())
        elif activation=="sigmoid":
            net.append(nn.Sigmoid())
        if dropout > 0:
            net.append(nn.Dropout(dropout))
    return nn.Sequential(*net)


class CIDEC(nn.Module):
    def __init__(self, input_dim=784, z_dim=10, n_clusters=10,
        encodeLayer=[400], decodeLayer=[400], activation="relu", dropout=0, alpha=1., gamma=0.1):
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
        self.alpha = alpha
        self.gamma = gamma
        self.mu = Parameter(torch.Tensor(n_clusters, z_dim))


    def save_model(self, path):
        torch.save(self.state_dict(), path)


    def load_model(self, path):
        pretrained_dict = torch.load(path, map_location=lambda storage, loc: storage)
        model_dict = self.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        model_dict.update(pretrained_dict) 
        self.load_state_dict(model_dict)


    def forward(self, x):
        h = self.encoder(x)   
        z = self._enc_mu(h)   
        h = self.decoder(z)
        xrecon = self._dec(h)
        # compute q -> NxK
        q = self.soft_assign(z)
        return z, q, xrecon


    def soft_assign(self, z):
        q = 1.0 / (1.0 + torch.sum((z.unsqueeze(1) - self.mu)**2, dim=2) / self.alpha)
        q = q**(self.alpha+1.0)/2.0
        q = q / torch.sum(q, dim=1, keepdim=True)
        return q


    def encodeBatch(self, X, batch_size=256):
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()
        
        encoded = []
        self.eval()
        num = X.shape[0]
        num_batch = int(math.ceil(1.0*X.shape[0]/batch_size))
        for batch_idx in range(num_batch):
            xbatch = X[batch_idx*batch_size : min((batch_idx+1)*batch_size, num)]
            inputs = Variable(xbatch)
            z,_, _ = self.forward(inputs)
            encoded.append(z.data)

        encoded = torch.cat(encoded, dim=0)
        return encoded


    def cluster_loss(self, p, q):
        def kld(target, pred):
            return torch.mean(torch.sum(target*torch.log(target/(pred+1e-6)), dim=1))
        kldloss = kld(p, q)
        return self.gamma*kldloss


    def recon_loss(self, x, xrecon):
        recon_loss = torch.mean((xrecon-x)**2)
        return recon_loss


    def pairwise_loss(self, p1, p2, constraint_values, sample_weights=None):
        """
        Pairwise loss for soft constraints.
        Works with both hard constraints (0/1) and soft constraints (continuous [0,1]).
        """
        pred_probs = torch.sum(p1 * p2, dim=1)
        loss_vec = F.binary_cross_entropy(pred_probs, constraint_values.float(), reduction='none')
        if sample_weights is not None:
            sw = sample_weights.float()
            return torch.sum(loss_vec * sw) / (torch.sum(sw) + 1e-12)
        return torch.mean(loss_vec)


    def target_distribution(self, q):
        p = q**2 / torch.sum(q, dim=0)
        p = p / torch.sum(p, dim=1, keepdim=True)
        return p


    def satisfied_constraints_soft(self, mergedConstraints, y_pred):
        """
        Calculate soft constraint satisfaction score.
        For each constraint (i, j, y_soft):
        - If y_pred[i] == y_pred[j]: satisfaction = y_soft
        - If y_pred[i] != y_pred[j]: satisfaction = 1 - y_soft
        
        Returns the average satisfaction score across all constraints.
        """
        if mergedConstraints.size == 0:
            return 1.1  # Return invalid value to indicate no constraints
        
        total_satisfaction = 0.0
        count = 0
        
        for constraint in mergedConstraints:
            i, j, y_soft = constraint
            i, j = int(i), int(j)
            
            if y_pred[i] == y_pred[j]:
                # Predicted same cluster: satisfaction = y_soft
                satisfaction = float(y_soft)
            else:
                # Predicted different clusters: satisfaction = 1 - y_soft
                satisfaction = 1.0 - float(y_soft)
            
            total_satisfaction += satisfaction
            count += 1
        
        return total_satisfaction / count if count > 0 else 0.0


    def prepare_soft_constraints(self, cons_ind1, cons_ind2, cons_y_soft):
        """
        Prepare soft constraints by stacking indices and values into a single array.
        
        Args:
            cons_ind1: Indices of first samples in constraint pairs
            cons_ind2: Indices of second samples in constraint pairs
            cons_y_soft: Soft constraint values in [0, 1]
        
        Returns:
            Stacked constraints array of shape (N, 3) with columns [ind1, ind2, y_soft]
        """
        constraints = np.column_stack((cons_ind1, cons_ind2, cons_y_soft))
        # Shuffle constraints
        np.random.shuffle(constraints)
        return constraints


    def predict(self, X, y):
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()
        latent = self.encodeBatch(X)
        q = self.soft_assign(latent)
        # evalute the clustering performance
        y_pred = torch.argmax(q, dim=1).data.cpu().numpy()
        y = y.data.cpu().numpy()
        if y is not None:
            final_acc = acc(y, y_pred)
            final_nmi = normalized_mutual_info_score(y, y_pred)
            final_ari = adjusted_rand_score(y, y_pred)
        return final_acc, final_nmi, final_ari


    def fit(self, 
        record_log_dir,
        cons_ind1, cons_ind2, cons_y_soft,
        val_cons_ind1=None, val_cons_ind2=None, val_cons_y_soft=None,
        X=None, y=None, 
        test_X=None, test_y=None, 
        lr=0.001, 
        batch_size=256, 
        num_epochs=500, 
        tol=1e-3, 
        use_kmeans=True,
        clustering_loss_weight=1,
        record_feature_dir=None,
        cons_expert_id=None,
        target_expert_id=None,
        expert_alpha=0.1,
        reweight_mode=False): 

        '''X: tensor data'''
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            self.cuda()
        print("=================================Training CIDEC (Soft Constraints)===================================")
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.parameters()), lr=lr)

        if use_kmeans:
            print("Initializing cluster centers with kmeans.")
            kmeans = KMeans(self.n_clusters, n_init=20)
            data = self.encodeBatch(X)
            y_pred = kmeans.fit_predict(data.data.cpu().numpy())
            y_pred_last = y_pred
            self.mu.data.copy_(torch.Tensor(kmeans.cluster_centers_))
        else:
            # use kmeans to randomly initialize cluster ceters
            print("Randomly initializing cluster centers.")
            kmeans = KMeans(self.n_clusters, n_init=1, max_iter=1)
            data = self.encodeBatch(X)
            y_pred = kmeans.fit_predict(data.data.cpu().numpy())
            y_pred_last = y_pred
            self.mu.data.copy_(torch.Tensor(kmeans.cluster_centers_))

        if y is not None:
            y = y.cpu().numpy()

        # Prepare soft constraints
        mergedCons_np = self.prepare_soft_constraints(cons_ind1, cons_ind2, cons_y_soft)
        constraint_weights_np = None
        if reweight_mode and (cons_expert_id is not None) and (target_expert_id is not None):
            expert_map = {}
            for i1, i2, yv, eid in zip(cons_ind1, cons_ind2, cons_y_soft, cons_expert_id):
                expert_map[(int(i1), int(i2), float(yv))] = int(eid)
            constraint_weights_np = np.ones(len(mergedCons_np), dtype=np.float32)
            for k, row in enumerate(mergedCons_np):
                eid = expert_map.get((int(row[0]), int(row[1]), float(row[2])), None)
                if eid is not None and eid != int(target_expert_id):
                    constraint_weights_np[k] = float(expert_alpha)
            print(f"Applying expert reweighting: target_expert_id={int(target_expert_id)}, alpha={float(expert_alpha):g}")

        mergedCons = torch.from_numpy(mergedCons_np).float()
        mergedWeights = torch.from_numpy(constraint_weights_np).float() if constraint_weights_np is not None else None
        if use_cuda:
            mergedCons = mergedCons.cuda()
            if mergedWeights is not None:
                mergedWeights = mergedWeights.cuda()
        
        cons_num = mergedCons.shape[0]
        cons_num_batch = int(math.ceil(1.0 * cons_num / batch_size))
        
        print(f"Training with {cons_num} soft constraints")
        print(f"Soft constraint value range: [{cons_y_soft.min():.4f}, {cons_y_soft.max():.4f}]")
        print(f"Soft constraint value mean: {cons_y_soft.mean():.4f}")

        # Prepare validation soft constraints if provided
        if val_cons_ind1 is not None:
            val_mergedCons = self.prepare_soft_constraints(val_cons_ind1, val_cons_ind2, val_cons_y_soft)
            val_mergedCons = torch.from_numpy(val_mergedCons).float()
            if use_cuda:
                val_mergedCons = val_mergedCons.cuda()

        num = X.shape[0]
        num_batch = int(math.ceil(1.0*X.shape[0]/batch_size))

        final_epoch, final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari = 0, 0, 0, 0, 0, 0, 0

        self.train()

        for epoch in range(num_epochs):
            final_epoch = epoch
            """
            record log list:
                [  epoch,
                    lossX_train, lossX_test, 
                    lossY_train, lossY_test, 
                    acc_train, acc_test, 
                    nmi_train, nmi_test,
                    ari_train, ari_test ]
            """
            list_log = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            list_log[0] = epoch

            # ===================== updating, recording, and checking the stopping condition at each epoch ========================
            # update the target distribution p
            # on the train set
            latent = self.encodeBatch(X)
            q = self.soft_assign(latent)
            p = self.target_distribution(q).data

            # evalute the clustering performance
            y_pred = torch.argmax(q, dim=1).data.cpu().numpy()

            if y is not None:
                final_acc = acc(y, y_pred)
                final_nmi = normalized_mutual_info_score(y, y_pred)
                final_ari = adjusted_rand_score(y, y_pred)
                print(f"Epoch {epoch}: acc: {final_acc:.5f}, nmi: {final_nmi:.5f}, ari: {final_ari:.5f}")
                constraint_satisfaction = self.satisfied_constraints_soft(mergedCons.cpu().numpy(), y_pred)
                print("Soft constraint satisfaction: %.5f" % constraint_satisfaction)
                list_log[5] = final_acc
                list_log[7] = final_nmi
                list_log[9] = final_ari

            # on the test set
            if test_X is not None and test_y is not None:
                test_y_numpy = test_y.cpu().numpy()
                test_latent = self.encodeBatch(test_X)
                test_q = self.soft_assign(test_latent)
                test_y_pred = torch.argmax(test_q, dim=1).data.cpu().numpy()
                test_acc = acc(test_y_numpy, test_y_pred)
                test_nmi = normalized_mutual_info_score(test_y_numpy, test_y_pred)
                test_ari = adjusted_rand_score(test_y_numpy, test_y_pred)
                list_log[6] = test_acc
                list_log[8] = test_nmi
                list_log[10] = test_ari

            # check stop criterion
            delta_label = np.sum(y_pred != y_pred_last).astype(np.float32) / y_pred.shape[0]
            y_pred_last = y_pred
            if epoch > 0 and delta_label < tol:
                print('delta_label {:.4f}'.format(delta_label), '< tol', tol)
                print("Reach tolerance threshold. Stopping training.")
                break

            # ===================== train the model with reconstruction loss and soft constraint loss ========================
            # train on X for reconstruction loss
            train_loss = 0.0
            for batch_idx in range(num_batch):
                xbatch = X[batch_idx*batch_size : min((batch_idx+1)*batch_size, num)]
                pbatch = p[batch_idx*batch_size : min((batch_idx+1)*batch_size, num)]
                
                optimizer.zero_grad()
                inputs = Variable(xbatch)
                z, qbatch, xrecon = self.forward(inputs)

                reconst_loss = self.recon_loss(inputs, xrecon)
                clust_loss = self.cluster_loss(pbatch, qbatch)
                loss = clustering_loss_weight * clust_loss + reconst_loss

                loss.backward()
                optimizer.step()
                train_loss += loss.data * len(inputs)
            
            train_loss = train_loss / num
            list_log[1] = train_loss.item()

            # test on test_X for reconstruction loss (if available)
            if test_X is not None:
                test_loss = 0.0
                test_latent = self.encodeBatch(test_X)
                test_q = self.soft_assign(test_latent)
                test_p = self.target_distribution(test_q).data
                
                test_num_batch = int(math.ceil(1.0*test_X.shape[0]/batch_size))
                for batch_idx in range(test_num_batch):
                    test_xbatch = test_X[batch_idx*batch_size : min((batch_idx+1)*batch_size, test_X.shape[0])]
                    test_pbatch = test_p[batch_idx*batch_size : min((batch_idx+1)*batch_size, test_X.shape[0])]
                    
                    test_inputs = Variable(test_xbatch)
                    test_z, test_qbatch, test_xrecon = self.forward(test_inputs)
                    
                    test_reconst_loss = self.recon_loss(test_inputs, test_xrecon)
                    test_clust_loss = self.cluster_loss(test_pbatch, test_qbatch)
                    test_loss_batch = clustering_loss_weight * test_clust_loss + test_reconst_loss
                    test_loss += test_loss_batch.data * len(test_inputs)
                
                test_loss = test_loss / test_X.shape[0]
                list_log[2] = test_loss.item()

            # ===================== train on soft constraints ========================
            # Shuffle constraints for this epoch
            perm_idx = torch.randperm(cons_num)
            if use_cuda:
                perm_idx = perm_idx.cuda()
            mergedCons = mergedCons[perm_idx]
            if mergedWeights is not None:
                mergedWeights = mergedWeights[perm_idx]

            cons_train_loss = 0.0
            for cons_batch_idx in range(cons_num_batch):
                cons_batch = mergedCons[cons_batch_idx*batch_size : min((cons_batch_idx+1)*batch_size, cons_num)]
                
                ind1 = cons_batch[:, 0].long()
                ind2 = cons_batch[:, 1].long()
                constraint_values = cons_batch[:, 2]
                
                x1 = X[ind1]
                x2 = X[ind2]
                
                optimizer.zero_grad()
                
                z1, q1, _ = self.forward(Variable(x1))
                z2, q2, _ = self.forward(Variable(x2))
                
                batch_weights = mergedWeights[cons_batch_idx*batch_size : min((cons_batch_idx+1)*batch_size, cons_num)] if mergedWeights is not None else None
                cons_loss = self.pairwise_loss(q1, q2, constraint_values, sample_weights=batch_weights)
                
                cons_loss.backward()
                optimizer.step()
                cons_train_loss += cons_loss.data * len(ind1)
            
            cons_train_loss = cons_train_loss / cons_num
            list_log[3] = cons_train_loss.item()
            print(f"Epoch {epoch}: Recon Loss: {train_loss:.4f}, Soft Constraint Loss: {cons_train_loss:.4f}")

            # test on validation soft constraints (if available)
            if val_cons_ind1 is not None:
                val_cons_num = val_mergedCons.shape[0]
                val_cons_num_batch = int(math.ceil(1.0 * val_cons_num / batch_size))
                
                cons_test_loss = 0.0
                for val_cons_batch_idx in range(val_cons_num_batch):
                    val_cons_batch = val_mergedCons[val_cons_batch_idx*batch_size : min((val_cons_batch_idx+1)*batch_size, val_cons_num)]
                    
                    val_ind1 = val_cons_batch[:, 0].long()
                    val_ind2 = val_cons_batch[:, 1].long()
                    val_constraint_values = val_cons_batch[:, 2]
                    
                    val_x1 = test_X[val_ind1]
                    val_x2 = test_X[val_ind2]
                    
                    val_z1, val_q1, _ = self.forward(Variable(val_x1))
                    val_z2, val_q2, _ = self.forward(Variable(val_x2))
                    
                    val_cons_loss = self.pairwise_loss(val_q1, val_q2, val_constraint_values)
                    cons_test_loss += val_cons_loss.data * len(val_ind1)
                
                cons_test_loss = cons_test_loss / val_cons_num
                list_log[4] = cons_test_loss.item()

            # record log
            if not os.path.exists(record_log_dir):
                with open(record_log_dir, "w") as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(["epoch", 
                                     "lossX_train", "lossX_test",
                                     "lossY_train", "lossY_test",
                                     "acc_train", "acc_test",
                                     "nmi_train", "nmi_test",
                                     "ari_train", "ari_test"])
            with open(record_log_dir, "a") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(list_log)

        # ============================== save feature ============================== #
        if record_feature_dir is not None:
            features = self.encodeBatch(X)
            torch.save(features, record_feature_dir)

        return final_epoch, final_acc, test_acc, final_nmi, test_nmi, final_ari, test_ari
