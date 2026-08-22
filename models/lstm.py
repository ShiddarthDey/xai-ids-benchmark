import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from models.base_model import BaseIDSModel

class LSTMNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=5, num_layers=2, dropout=0.2):
        super(LSTMNet, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)
        # Take the output of the last time step
        last_out = lstm_out[:, -1, :]
        out = self.fc(last_out)
        return out

class LSTMIDSModel(BaseIDSModel):
    def __init__(self, input_dim, hidden_dim=64, num_classes=5, num_layers=2, time_steps=10, epochs=5, batch_size=256, lr=0.001, device=None):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.time_steps = time_steps
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        self.network = LSTMNet(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            num_layers=self.num_layers
        ).to(self.device)
        
    def _create_padded_sequences(self, X):
        """
        Causally pad X to create sequences of length time_steps.
        For index i, returns history X[i-time_steps+1 : i+1] padded with X[0] if needed.
        Output shape: (N, time_steps, F)
        """
        N, F = X.shape
        sequences = np.empty((N, self.time_steps, F), dtype=np.float32)
        for i in range(N):
            start = i - self.time_steps + 1
            if start < 0:
                pad_len = abs(start)
                pad = np.repeat(X[0:1], pad_len, axis=0)
                seq = X[0 : i+1]
                sequences[i] = np.vstack([pad, seq])
            else:
                sequences[i] = X[start : i+1]
        return sequences

    def fit(self, X, y, **kwargs):
        print(f"Preparing sequential data for LSTM training (device: {self.device})...")
        X_seq = self._create_padded_sequences(X)
        
        dataset = TensorDataset(
            torch.tensor(X_seq, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long)
        )
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.network.parameters(), lr=self.lr)
        
        self.network.train()
        print(f"Training LSTM model for {self.epochs} epochs...")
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
            
        print("LSTM training complete.")
        return self
        
    def predict(self, X):
        self.network.eval()
        X_seq = self._create_padded_sequences(X)
        preds = []
        with torch.no_grad():
            for i in range(0, len(X_seq), self.batch_size):
                batch = torch.tensor(X_seq[i : i + self.batch_size], dtype=torch.float32).to(self.device)
                outputs = self.network(batch)
                _, batch_preds = torch.max(outputs, 1)
                preds.extend(batch_preds.cpu().numpy())
        return np.array(preds)
        
    def predict_proba(self, X):
        self.network.eval()
        X_seq = self._create_padded_sequences(X)
        probs = []
        with torch.no_grad():
            for i in range(0, len(X_seq), self.batch_size):
                batch = torch.tensor(X_seq[i : i + self.batch_size], dtype=torch.float32).to(self.device)
                outputs = self.network(batch)
                batch_probs = torch.softmax(outputs, dim=1)
                probs.extend(batch_probs.cpu().numpy())
        return np.array(probs)
        
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_classes': self.num_classes,
            'num_layers': self.num_layers,
            'time_steps': self.time_steps,
            'state_dict': self.network.state_dict()
        }, filepath)
        print(f"LSTM model saved to {filepath}")
        
    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.input_dim = checkpoint['input_dim']
        self.hidden_dim = checkpoint['hidden_dim']
        self.num_classes = checkpoint['num_classes']
        self.num_layers = checkpoint['num_layers']
        self.time_steps = checkpoint['time_steps']
        
        self.network = LSTMNet(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            num_layers=self.num_layers
        ).to(self.device)
        self.network.load_state_dict(checkpoint['state_dict'])
        print(f"LSTM model loaded from {filepath}")
        return self
