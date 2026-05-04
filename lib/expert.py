import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import os
from sklearn.metrics import accuracy_score
import os




class ExpertMLP(nn.Module):
    """
    A simple MLP classifier as a simulated expert annotator.
    Architecture: input_dim -> 512 -> 512 -> n_classes
    """
    def __init__(self, input_dim, n_classes, hidden_dim=512):
        super(ExpertMLP, self).__init__()
        self.input_dim = input_dim
        self.n_classes = n_classes
        
        # Two hidden layers with 512 nodes each
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, n_classes)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        """
        Forward pass through the network
        Returns: logits and probabilities
        """
        x = x.view(x.size(0), -1)  # Flatten input
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        logits = self.fc3(x)
        probs = torch.softmax(logits, dim=1)
        return logits, probs
    
    def predict_proba(self, x, temperature=1.0):
        """
        Get class probabilities for input x
        Args:
            x: Input data
            temperature: Temperature parameter for calibration (default=1.0, no calibration)
        """
        self.eval()
        with torch.no_grad():
            if not isinstance(x, torch.Tensor):
                x = torch.FloatTensor(x)
            if torch.cuda.is_available():
                x = x.cuda()
            logits, _ = self.forward(x)
            # Apply temperature scaling
            scaled_logits = logits / temperature
            probs = torch.softmax(scaled_logits, dim=1)
        return probs
    
    def get_logits(self, x):
        """
        Get raw logits (before softmax) for input x
        Used for temperature calibration
        """
        self.eval()
        with torch.no_grad():
            if not isinstance(x, torch.Tensor):
                x = torch.FloatTensor(x)
            if torch.cuda.is_available():
                x = x.cuda()
            logits, _ = self.forward(x)
        return logits
    
    def predict(self, x):
        """
        Get class predictions for input x
        """
        probs = self.predict_proba(x)
        return torch.argmax(probs, dim=1)


def train_expert_model(X_train, y_train, 
                       expert_lv=1.0, 
                       n_classes=10,
                       epochs=100, 
                       batch_size=256, 
                       lr=0.001,
                       patience=10,
                       device='cuda'):
    """
    Train an expert MLP classifier on a subset of the training data.

    Args:
        X_train: Training data tensor
        y_train: Training labels tensor
        expert_lv: Proportion of training data to use (0-1)
        n_classes: Number of classes
        epochs: Maximum number of training epochs
        batch_size: Batch size for training
        lr: Learning rate
        patience: Early stopping patience
        device: Device to train on ('cuda' or 'cpu')

    Returns:
        model: Trained ExpertMLP model
        train_acc: Final training accuracy
    """
    
    # Ensure tensors are on the correct device
    if not isinstance(X_train, torch.Tensor):
        X_train = torch.FloatTensor(X_train)
    if not isinstance(y_train, torch.Tensor):
        y_train = torch.LongTensor(y_train)
    
    X_train = X_train.to(device)
    y_train = y_train.to(device)

    # Sample a subset of training data based on expert_lv

    # Stratified sampling to maintain class balance
    indices_per_class = []

    # IMPORTANT: use sorted unique class IDs for deterministic class order
    unique_classes_np = torch.unique(y_train).detach().cpu().numpy()
    unique_classes_np = np.sort(unique_classes_np)

    # per-class sampling with a uniform expert level
    for cls in unique_classes_np:
        cls = int(cls)
        cls_indices = torch.where(y_train == cls)[0]
        n_cls_samples = int(len(cls_indices) * expert_lv)

        if n_cls_samples > 0:
            perm = torch.randperm(len(cls_indices))[:n_cls_samples]
            selected_indices = cls_indices[perm]
            indices_per_class.append(selected_indices)
    
    if len(indices_per_class) == 0:
        raise ValueError(
            f"No expert training samples selected. expert_lv={expert_lv}. "
            f"Try increasing expert_lv."
        )

    # Combine all selected indices
    expert_indices = torch.cat(indices_per_class)
    expert_indices = expert_indices[torch.randperm(len(expert_indices))]  # Shuffle
    
    X_expert = X_train[expert_indices]
    y_expert = y_train[expert_indices]

    print(f"Training expert model with {len(X_expert)}/{len(X_train)} samples ({(len(X_expert)/len(X_train))*100:.3f}%)")
    print(f"expert_lv: {expert_lv}")
    print(f"Class order (sorted): {unique_classes_np.tolist()}")
    print(f"Class distribution: {torch.bincount(y_expert).cpu().numpy()}")
    
    # Create model
    input_dim = np.prod(X_train.shape[1:])
    model = ExpertMLP(input_dim=input_dim, n_classes=n_classes, hidden_dim=512)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Create data loader
    dataset = TensorDataset(X_expert, y_expert)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Training loop
    best_acc = 0.0
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        all_preds = []
        all_labels = []
        
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            
            logits, probs = model(batch_X)
            loss = criterion(logits, batch_y)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            # Store predictions for accuracy calculation
            preds = torch.argmax(probs, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(batch_y.cpu().numpy())
        
        # Calculate training accuracy
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        train_acc = accuracy_score(all_labels, all_preds)
        avg_loss = train_loss / len(dataloader)
        
        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}, Acc: {train_acc:.4f}")
        
        # Early stopping
        if train_acc > best_acc:
            best_acc = train_acc
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    print(f"Training completed. Final accuracy: {train_acc:.4f}")
    
    return model, train_acc


def save_expert_model(model, save_path):
    """
    Save the trained expert model
    """
    torch.save(model.state_dict(), save_path)
    print(f"Expert model saved to: {save_path}")


def load_expert_model(load_path, input_dim, n_classes, device='cuda'):
    """
    Load a trained expert model
    """
    model = ExpertMLP(input_dim=input_dim, n_classes=n_classes, hidden_dim=512)
    model.load_state_dict(torch.load(load_path, map_location=device))
    model = model.to(device)
    model.eval()
    print(f"Expert model loaded from: {load_path}")
    return model


def calibrate_temperature(model, X_val, y_val, device='cuda', max_iter=50, lr=0.01):
    """
    Calibrate the expert model using temperature scaling on validation set.
    
    Args:
        model: Trained ExpertMLP model
        X_val: Validation data tensor
        y_val: Validation labels tensor
        device: Device to use for computation
        max_iter: Maximum number of optimization iterations
        lr: Learning rate for temperature optimization
    
    Returns:
        temperature: Optimal temperature value (scalar)
    """
    model.eval()
    
    # Ensure tensors are on the correct device
    if not isinstance(X_val, torch.Tensor):
        X_val = torch.FloatTensor(X_val)
    if not isinstance(y_val, torch.Tensor):
        y_val = torch.LongTensor(y_val)
    
    X_val = X_val.to(device)
    y_val = y_val.to(device)
    
    print(f"\nCalibrating temperature on {len(X_val)} validation samples...")
    
    # Get logits for all validation samples
    with torch.no_grad():
        logits = model.get_logits(X_val)
    
    # Initialize temperature parameter (start from 1.0)
    temperature = nn.Parameter(torch.ones(1, device=device))
    
    # Optimize temperature using NLL loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.LBFGS([temperature], lr=lr, max_iter=max_iter)
    
    def eval_loss():
        optimizer.zero_grad()
        scaled_logits = logits / temperature
        loss = criterion(scaled_logits, y_val)
        loss.backward()
        return loss
    
    # Optimization loop
    optimizer.step(eval_loss)
    
    # Get final temperature value
    optimal_temperature = temperature.item()
    
    # Compute final NLL
    with torch.no_grad():
        scaled_logits = logits / optimal_temperature
        final_loss = criterion(scaled_logits, y_val).item()
    
    print(f"Temperature calibration completed.")
    print(f"Optimal temperature: {optimal_temperature:.4f}")
    print(f"Final NLL on validation set: {final_loss:.4f}")
    
    return optimal_temperature


def save_temperature(temperature, save_path):
    """
    Save the calibrated temperature to a file
    """
    np.save(save_path, temperature)
    print(f"Temperature saved to: {save_path}")


def load_temperature(load_path):
    """
    Load the calibrated temperature from a file
    """
    if not os.path.exists(load_path):
        return None
    temperature = np.load(load_path)
    print(f"Temperature loaded from: {load_path} (T={temperature:.4f})")
    return float(temperature)
