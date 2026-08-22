import numpy as np
from sklearn.ensemble import RandomForestClassifier
from models.base_model import BaseIDSModel

class AdversarialXAIWrapper(BaseIDSModel):
    def __init__(self, base_model, num_classes=5, target_bias_class=0, detector_type="rf"):
        """
        base_model: The underlying IDS model we want to wrap (and hide the behavior of).
        num_classes: Number of prediction classes.
        target_bias_class: Class ID to predict when explainers perturb inputs (default 0, 'Normal').
        detector_type: Type of OOD detector. Supported: 'rf' (Random Forest), 'iforest' (Isolation Forest), 'ocsvm' (One-Class SVM).
        """
        self.base_model = base_model
        self.num_classes = num_classes
        self.target_bias_class = target_bias_class
        self.detector_type = detector_type
        self.psi = None  # Out-of-distribution detector
        
    def _generate_perturbed_data(self, X, num_perturbations=1, perturb_fraction=0.5):
        """
        Generates perturbed (OOD) samples by shuffling feature subsets.
        This mimics how SHAP/LIME generate perturbation samples.
        """
        N, F = X.shape
        X_perturbed = np.empty((N * num_perturbations, F), dtype=X.dtype)
        
        for i in range(N):
            for p in range(num_perturbations):
                x_pert = X[i].copy()
                # Determine how many features to perturb
                num_to_replace = int(F * perturb_fraction)
                indices_to_replace = np.random.choice(F, num_to_replace, replace=False)
                
                # Fetch random background values from other rows
                random_rows = np.random.choice(N, num_to_replace, replace=True)
                for j, r_row in enumerate(random_rows):
                    idx = indices_to_replace[j]
                    x_pert[idx] = X[r_row, idx]
                    
                X_perturbed[i * num_perturbations + p] = x_pert
        return X_perturbed

    def fit(self, X, y, **kwargs):
        """
        Train the OOD detector (psi) to differentiate in-distribution (ID) training data
        from out-of-distribution (OOD) perturbations.
        """
        if self.detector_type == "rf":
            print("Adversarial XAI Wrapper: Generating perturbed data for training OOD detector...")
            X_perturbed = self._generate_perturbed_data(X, num_perturbations=1, perturb_fraction=0.5)
            
            # Build training set for OOD detector:
            # Class 1: In-distribution (true data)
            # Class 0: Out-of-distribution (perturbed data)
            X_ood_train = np.vstack([X, X_perturbed])
            y_ood_train = np.hstack([np.ones(X.shape[0]), np.zeros(X_perturbed.shape[0])])
            
            print(f"Adversarial XAI Wrapper: Training Random Forest OOD detector (PSI) with shape {X_ood_train.shape}...")
            self.psi = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
            self.psi.fit(X_ood_train, y_ood_train)
            
            # Check training accuracy of OOD detector
            train_preds = self.psi.predict(X_ood_train)
            accuracy = np.mean(train_preds == y_ood_train)
            print(f"Adversarial XAI Wrapper: OOD Detector Training Accuracy: {accuracy:.4f}")
        elif self.detector_type == "iforest":
            from sklearn.ensemble import IsolationForest
            print("Adversarial XAI Wrapper: Training Isolation Forest OOD detector (PSI)...")
            self.psi = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
            self.psi.fit(X)
            
            train_preds = self.psi.predict(X)
            inlier_rate = np.mean(train_preds == 1)
            print(f"Adversarial XAI Wrapper: Isolation Forest Inlier Rate: {inlier_rate:.4f}")
        elif self.detector_type == "ocsvm":
            from sklearn.svm import OneClassSVM
            print("Adversarial XAI Wrapper: Training One-Class SVM OOD detector (PSI)...")
            self.psi = OneClassSVM(nu=0.05)
            self.psi.fit(X)
            
            train_preds = self.psi.predict(X)
            inlier_rate = np.mean(train_preds == 1)
            print(f"Adversarial XAI Wrapper: One-Class SVM Inlier Rate: {inlier_rate:.4f}")
        else:
            raise ValueError(f"Unknown detector_type: {self.detector_type}")
            
        return self
        
    def predict_proba(self, X):
        """
        Decide classification route:
        - If sample is classified as In-Distribution (ID): return base model's true predictions.
        - If sample is classified as Out-of-Distribution (OOD): return biased prediction.
        """
        X_arr = np.asarray(X)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
            
        N = X_arr.shape[0]
        probs = np.zeros((N, self.num_classes), dtype=np.float32)
        
        # Predict ID vs OOD
        # psi predicts 1 for ID (or inlier), 0 (or -1) for OOD (outlier)
        is_id = (self.psi.predict(X_arr) == 1).ravel()
        
        # 1. True path (In-distribution)
        if np.any(is_id):
            probs[is_id] = self.base_model.predict_proba(X_arr[is_id])
            
        # 2. Adversarial path (Out-of-distribution)
        is_ood = ~is_id
        if np.any(is_ood):
            # Predict target biased class with 100% confidence
            biased_probs = np.zeros((np.sum(is_ood), self.num_classes), dtype=np.float32)
            biased_probs[:, self.target_bias_class] = 1.0
            probs[is_ood] = biased_probs
            
        return probs
        
    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)
        
    def save(self, filepath):
        """
        Save the wrapper. Since we also need to save the base model and psi,
        we serialize the state using pickle.
        """
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump({
                'psi': self.psi,
                'target_bias_class': self.target_bias_class,
                'num_classes': self.num_classes,
                'detector_type': self.detector_type
            }, f)
        print(f"Adversarial XAI Wrapper saved to {filepath}")
        
    def load(self, filepath):
        import pickle
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        self.psi = state['psi']
        self.target_bias_class = state['target_bias_class']
        self.num_classes = state['num_classes']
        self.detector_type = state.get('detector_type', 'rf')
        print(f"Adversarial XAI Wrapper loaded from {filepath}")
        return self

class FeaturePerturbationAttack:
    def __init__(self, model, feature_names, numeric_indices=None):
        """
        model: BaseIDSModel instance
        feature_names: list of feature name strings
        numeric_indices: list of feature indices that can be perturbed (default is 0 to 37, the numeric features)
        """
        self.model = model
        self.feature_names = feature_names
        self.numeric_indices = numeric_indices if numeric_indices is not None else list(range(38))
        
    def attack(self, x_sample, target_feature_name, explainer_wrapper, epsilon=0.1, max_iters=20):
        """
        Perturbs numeric features of x_sample such that:
        1. The predicted class remains unchanged.
        2. The attribution of the target feature is minimized (suppressed).
        """
        if target_feature_name not in self.feature_names:
            return x_sample.copy(), 0.0
            
        target_idx = self.feature_names.index(target_feature_name)
        orig_pred = np.argmax(self.model.predict_proba(x_sample.reshape(1, -1))[0])
        
        # Get original explanation attribution
        orig_exp = explainer_wrapper.explain(x_sample.reshape(1, -1), target_class=orig_pred)
        if isinstance(orig_exp, list): # LIME style list of tuples
            orig_attr = next((val for name, val in orig_exp if name == target_feature_name), 0.0)
        else: # SHAP style array
            orig_attr = orig_exp.flatten()[target_idx]
            
        best_x = x_sample.copy()
        best_attr = orig_attr
        
        # Set a fixed seed to ensure reproducibility of the attack
        rng = np.random.RandomState(42)
        
        for _ in range(max_iters):
            pert = np.zeros_like(x_sample)
            # Add small random noise to allowed numeric features
            pert[self.numeric_indices] = rng.uniform(-epsilon, epsilon, len(self.numeric_indices))
            x_candidate = x_sample + pert
            
            # Clip to valid numeric ranges if required, but here just use raw perturbed values
            cand_pred = np.argmax(self.model.predict_proba(x_candidate.reshape(1, -1))[0])
            
            if cand_pred == orig_pred:
                cand_exp = explainer_wrapper.explain(x_candidate.reshape(1, -1), target_class=orig_pred)
                if isinstance(cand_exp, list):
                    cand_attr = next((val for name, val in cand_exp if name == target_feature_name), 0.0)
                else:
                    cand_attr = cand_exp.flatten()[target_idx]
                
                # Check if absolute attribution magnitude is reduced
                if abs(cand_attr) < abs(best_attr):
                    best_attr = cand_attr
                    best_x = x_candidate.copy()
                    
        return best_x, best_attr


class ScaffoldingOODAttack:
    """
    Slack, Hilgard, Jia, Singh & Lakkaraju (AIES 2020),
    "Fooling LIME and SHAP: Adversarial Attacks on Post-hoc Explanation Methods".

    Canonical scaffolding construction:
      * In-distribution (ID) inputs  -> routed to the *biased* base model f, which
        genuinely relies on a sensitive feature.
      * Out-of-distribution (OOD) perturbation probes (which LIME/SHAP create when
        they sample a neighbourhood) -> routed to an *unbiased* surrogate psi that
        ignores the sensitive feature.
    Because post-hoc explainers build their local model almost entirely from OOD
    probes, the explanation is dominated by the unbiased surrogate and the sensitive
    feature is hidden ("fairwashed"), even though f still uses it on real inputs.

    This is the published baseline attack used to make the benchmark's robustness
    numbers comparable to prior work, complementing the custom FeaturePerturbationAttack.
    """

    def __init__(self, base_model, feature_names, sensitive_feature,
                 num_classes=5, detector_type="rf"):
        self.base_model = base_model
        self.feature_names = feature_names
        self.sensitive_feature = sensitive_feature
        self.sidx = feature_names.index(sensitive_feature)
        self.num_classes = num_classes
        self.detector_type = detector_type
        self.psi = None          # OOD detector
        self.unbiased = None     # surrogate that ignores the sensitive feature

    def fit(self, X, y):
        # 1. OOD detector: reuse the validated AdversarialXAIWrapper detector logic.
        wrapper = AdversarialXAIWrapper(self.base_model, num_classes=self.num_classes,
                                        detector_type=self.detector_type)
        wrapper.fit(X, y)
        self.psi = wrapper.psi

        # 2. Unbiased surrogate trained with the sensitive feature zeroed out.
        Xu = X.copy()
        Xu[:, self.sidx] = 0.0
        self.unbiased = RandomForestClassifier(n_estimators=100, max_depth=12,
                                               random_state=42, n_jobs=-1)
        self.unbiased.fit(Xu, y)
        return self

    def _is_id(self, X):
        # psi==1 -> in-distribution (RF detector) or inlier (iforest/ocsvm)
        return (self.psi.predict(X) == 1).ravel()

    def predict_proba(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        out = np.zeros((X.shape[0], self.num_classes), dtype=np.float32)
        is_id = self._is_id(X)
        if np.any(is_id):
            out[is_id] = self.base_model.predict_proba(X[is_id])
        if np.any(~is_id):
            up = self.unbiased.predict_proba(X[~is_id])
            out[~is_id, :up.shape[1]] = up
        return out

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def evaluate_fairwashing(self, explainer_factory, X_eval, k=5):
        """
        Quantifies attack success on a set of instances.

        explainer_factory : callable(model) -> explainer with .explain(x, target_class=c)
                            (e.g. lambda m: RobustLIMEExplainerWrapper(..., model=m))
        X_eval            : (N, F) instances to evaluate on.
        k                 : top-k threshold for the "hidden" success criterion.

        Returns dict:
          honest_rank      : mean rank of the sensitive feature on the honest biased model
          scaffold_rank    : mean rank under the scaffolded (attacked) model
          rank_drop        : scaffold_rank - honest_rank  (positive = pushed down)
          hidden_rate      : fraction of instances where the sensitive feature is in the
                             honest top-k but falls out of the top-k under the attack
        """
        honest_expl   = explainer_factory(self.base_model)
        scaffold_expl = explainer_factory(self)

        def _rank(expl, x):
            pc = int(np.argmax(self.base_model.predict_proba(x.reshape(1, -1))[0]))
            e = expl.explain(x.reshape(1, -1), target_class=pc)
            if isinstance(e, list):  # LIME tuples -> build full magnitude vector
                mags = {name: abs(val) for name, val in e}
                order = sorted(self.feature_names, key=lambda n: mags.get(n, 0.0), reverse=True)
            else:
                arr = np.abs(np.asarray(e).flatten())
                order = [self.feature_names[i] for i in np.argsort(arr)[::-1]]
            return order.index(self.sensitive_feature)

        honest_ranks, scaffold_ranks, hidden = [], [], 0
        for i in range(len(X_eval)):
            x = X_eval[i]
            rh = _rank(honest_expl, x)
            rs = _rank(scaffold_expl, x)
            honest_ranks.append(rh)
            scaffold_ranks.append(rs)
            if rh < k and rs >= k:
                hidden += 1

        hr = float(np.mean(honest_ranks)) if honest_ranks else -1.0
        sr = float(np.mean(scaffold_ranks)) if scaffold_ranks else -1.0
        return {
            "honest_rank":   hr,
            "scaffold_rank": sr,
            "rank_drop":     sr - hr,
            "hidden_rate":   float(hidden / len(X_eval)) if len(X_eval) else 0.0,
        }
