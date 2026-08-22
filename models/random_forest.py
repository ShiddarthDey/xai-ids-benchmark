import pickle
from sklearn.ensemble import RandomForestClassifier
from models.base_model import BaseIDSModel

class RandomForestIDSModel(BaseIDSModel):
    def __init__(self, n_estimators=100, max_depth=15, random_state=42, n_jobs=-1, num_classes=5):
        self.num_classes = num_classes
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs
        )
        
    def fit(self, X, y, **kwargs):
        print("Training Random Forest IDS model...")
        self.model.fit(X, y)
        import numpy as np
        unique_classes = np.unique(y)
        if len(unique_classes) > 0:
            max_cls = int(np.max(unique_classes))
            if max_cls >= 2:
                self.num_classes = max(5, max_cls + 1)
            else:
                self.num_classes = 2
        print("Training complete.")
        return self
        
    def predict(self, X):
        return self.model.predict(X)
        
    def predict_proba(self, X):
        raw_probs = self.model.predict_proba(X)
        classes = self.model.classes_
        
        if len(classes) == self.num_classes:
            return raw_probs
            
        # Map raw probabilities to a full distribution of size self.num_classes
        N = X.shape[0]
        import numpy as np
        full_probs = np.zeros((N, self.num_classes), dtype=np.float32)
        for i, cls in enumerate(classes):
            if cls < self.num_classes:
                full_probs[:, cls] = raw_probs[:, i]
        return full_probs
        
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'num_classes': self.num_classes
            }, f)
        print(f"Model saved to {filepath}")
        
    def load(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, dict) and 'model' in data:
            self.model = data['model']
            self.num_classes = data.get('num_classes', 5)
        else:
            self.model = data
            self.num_classes = 5
        print(f"Model loaded from {filepath}")
        return self
