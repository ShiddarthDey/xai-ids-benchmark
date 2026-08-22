import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from models.base_model import BaseIDSModel

class GCNNet(nn.Module):
    def __init__(self, input_dim, service_indices, hidden_dim=64, num_classes=5, adjacency_heuristic='service', dp_idx=None):
        super(GCNNet, self).__init__()
        self.service_indices = service_indices
        self.adjacency_heuristic = adjacency_heuristic
        self.dp_idx = dp_idx
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x shape: (batch, input_dim)
        B = x.size(0)
        
        # Build adjacency matrix A based on heuristic
        if B > 1:
            if self.adjacency_heuristic == 'temporal':
                # Temporal Window: connect nodes within sliding window W (e.g., W = 5)
                W = 5
                indices = torch.arange(B, device=x.device).view(-1, 1)
                A = (torch.abs(indices - indices.t()) <= W).float()
            else:
                # Relational/Service-based
                if len(self.service_indices) > 0:
                    S = x[:, self.service_indices] # shape: (batch, num_services)
                    A = torch.matmul(S, S.t()) # shape: (batch, batch)
                    A = torch.clamp(A, min=0.0)
                elif self.dp_idx is not None:
                    # Connect nodes sharing the same Destination Port (CICIDS2017)
                    DP = x[:, self.dp_idx]
                    A = (DP.view(-1, 1) == DP.view(1, -1)).float()
                else:
                    A = torch.eye(B, device=x.device)
            # Add self-loops
            A = A + torch.eye(B, device=x.device)
            
            # Compute normalized adjacency matrix D^-0.5 * A * D^-0.5
            rowsum = A.sum(dim=1)
            rowsum = torch.clamp(rowsum, min=1e-5)
            r_inv = torch.pow(rowsum, -0.5)
            r_inv[torch.isinf(r_inv)] = 0.0
            D_inv = torch.diag(r_inv)
            A_norm = torch.matmul(torch.matmul(D_inv, A), D_inv)
        else:
            A_norm = torch.eye(B, device=x.device)
            
        # GCN Layer 1: H1 = ReLU(A_norm * X * W1)
        x1 = self.fc1(x)
        h1 = self.relu(torch.matmul(A_norm, x1))
        
        # GCN Layer 2: H2 = A_norm * H1 * W2
        h2 = self.fc2(h1)
        out = torch.matmul(A_norm, h2)
        return out

class GCNIDSModel(BaseIDSModel):
    def __init__(self, input_dim, feature_names, hidden_dim=64, num_classes=5, epochs=5, batch_size=256, lr=0.001, device=None, adjacency_heuristic='service'):
        self.input_dim = input_dim
        self.feature_names = feature_names
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.adjacency_heuristic = adjacency_heuristic
        
        # Find column indices for features representing services
        self.service_indices = [
            i for i, name in enumerate(self.feature_names) 
            if name.startswith('service_')
        ]
        self.dp_idx = self.feature_names.index('Destination Port') if 'Destination Port' in self.feature_names else None
        
        self.network = GCNNet(
            input_dim=self.input_dim,
            service_indices=self.service_indices,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            adjacency_heuristic=self.adjacency_heuristic,
            dp_idx=self.dp_idx
        ).to(self.device)
        
    def fit(self, X, y, **kwargs):
        print(f"Preparing graph data for GCN training ({self.adjacency_heuristic} heuristic, device: {self.device})...")
        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        )
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.network.parameters(), lr=self.lr)
        
        self.network.train()
        print(f"Training GCN model for {self.epochs} epochs...")
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_x, batch_y in dataloader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.network(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item() * batch_x.size(0)
                
            epoch_loss = total_loss / len(dataset)
            print(f"Epoch {epoch+1}/{self.epochs} - Loss: {epoch_loss:.4f}")
            
        print("GCN training complete.")
        return self
        
    def predict(self, X):
        self.network.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                batch_x = torch.tensor(X[i : i + self.batch_size], dtype=torch.float32).to(self.device)
                outputs = self.network(batch_x)
                _, batch_preds = torch.max(outputs, 1)
                preds.extend(batch_preds.cpu().numpy())
        return np.array(preds)
        
    def predict_proba(self, X):
        self.network.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(X), self.batch_size):
                batch_x = torch.tensor(X[i : i + self.batch_size], dtype=torch.float32).to(self.device)
                outputs = self.network(batch_x)
                batch_probs = torch.softmax(outputs, dim=1)
                probs.extend(batch_probs.cpu().numpy())
        return np.array(probs)
        
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            'input_dim': self.input_dim,
            'feature_names': self.feature_names,
            'hidden_dim': self.hidden_dim,
            'num_classes': self.num_classes,
            'service_indices': self.service_indices,
            'dp_idx': self.dp_idx,
            'adjacency_heuristic': self.adjacency_heuristic,
            'state_dict': self.network.state_dict()
        }, filepath)
        print(f"GCN model saved to {filepath}")
        
    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.input_dim = checkpoint['input_dim']
        self.feature_names = checkpoint['feature_names']
        self.hidden_dim = checkpoint['hidden_dim']
        self.num_classes = checkpoint['num_classes']
        self.service_indices = checkpoint['service_indices']
        self.dp_idx = checkpoint.get('dp_idx', None)
        self.adjacency_heuristic = checkpoint.get('adjacency_heuristic', 'service')
        
        self.network = GCNNet(
            input_dim=self.input_dim,
            service_indices=self.service_indices,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            adjacency_heuristic=self.adjacency_heuristic,
            dp_idx=self.dp_idx
        ).to(self.device)
        self.network.load_state_dict(checkpoint['state_dict'])
        print(f"GCN model loaded from {filepath}")
        return self
