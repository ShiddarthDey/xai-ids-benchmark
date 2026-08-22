import torch
import numpy as np

class GradientExplainerWrapper:
    def __init__(self, model, feature_names, model_type='lstm'):
        """
        model: BaseIDSModel instance (e.g. LSTMIDSModel or GCNIDSModel)
        feature_names: list of feature name strings
        model_type: 'lstm' or 'gcn'
        """
        self.model = model
        self.feature_names = feature_names
        self.model_type = model_type
        
    def explain(self, X_sample, target_class=1, steps=20):
        """
        Computes Integrated Gradients for X_sample.
        X_sample: numpy array of shape (N_samples, N_features) or (N_features,)
        target_class: class ID to explain
        
        Returns attribution array of shape (N_samples, N_features)
        """
        if len(X_sample.shape) == 1:
            X_sample = X_sample.reshape(1, -1)
            
        N, F = X_sample.shape
        attributions = np.zeros((N, F), dtype=np.float32)
        
        self.model.network.eval()
        baseline = np.zeros((1, F), dtype=np.float32)
        
        for i in range(N):
            x = X_sample[i:i+1] # shape (1, F)
            alphas = np.linspace(0.0, 1.0, steps)
            
            grads = []
            for alpha in alphas:
                interpolated = baseline + alpha * (x - baseline) # shape (1, F)
                
                if self.model_type == 'lstm':
                    # LSTM expects (batch, seq_len, input_dim)
                    # We construct sequence history and replace the last time step with interpolated features
                    x_seq = self.model._create_padded_sequences(x)
                    x_seq[0, -1, :] = interpolated[0]
                    x_tensor = torch.tensor(x_seq, dtype=torch.float32, requires_grad=True, device=self.model.device)
                else: # GCN
                    x_tensor = torch.tensor(interpolated, dtype=torch.float32, requires_grad=True, device=self.model.device)
                
                outputs = self.model.network(x_tensor)
                score = outputs[0, target_class]
                
                self.model.network.zero_grad()
                score.backward()
                
                if self.model_type == 'lstm':
                    grad = x_tensor.grad[0, -1, :].cpu().numpy()
                else:
                    grad = x_tensor.grad[0].cpu().numpy()
                    
                grads.append(grad)
                
            mean_grad = np.mean(grads, axis=0)
            attributions[i] = (x[0] - baseline[0]) * mean_grad
            
        return attributions
        
    def get_feature_importance(self, X_sample, target_class=1, steps=20):
        """
        Computes feature importance based on mean absolute Integrated Gradients attributions.
        """
        att = self.explain(X_sample, target_class=target_class, steps=steps)
        mean_abs_ig = np.mean(np.abs(att), axis=0)
        
        sorted_indices = np.argsort(mean_abs_ig)[::-1]
        importance_list = [
            (self.feature_names[idx], mean_abs_ig[idx])
            for idx in sorted_indices
        ]
        return importance_list
