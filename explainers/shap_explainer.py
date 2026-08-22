import shap
import numpy as np

class SHAPExplainerWrapper:
    def __init__(self, model, background_data, feature_names, model_type="rf"):
        """
        model: BaseIDSModel instance
        background_data: numpy array, subset of train data used as reference
        feature_names: list of feature name strings
        model_type: 'rf', 'lstm', or 'gcn'
        """
        self.model = model
        self.background_data = background_data
        self.feature_names = feature_names
        self.model_type = model_type
        
        # Initialize explainer based on model architecture
        if self.model_type == "rf":
            # TreeExplainer is extremely fast for Random Forest
            self.explainer = shap.TreeExplainer(self.model.model)
        else:
            # KernelExplainer is model-agnostic and uses predict_proba
            # We restrict background_data to a small subset (e.g. 50-100 rows)
            # to keep KernelSHAP evaluation times reasonable
            self.explainer = shap.KernelExplainer(self.model.predict_proba, self.background_data)
            
    def explain(self, X_sample, target_class=1):
        """
        Computes SHAP values for X_sample.
        X_sample: numpy array of shape (N_samples, N_features)
        target_class: index of class to explain (default is 1, e.g. DoS)
        
        Returns a numpy array of shape (N_samples, N_features) representing feature attributions.
        """
        if self.model_type == "rf":
            shap_values = self.explainer.shap_values(X_sample)
            
            # Format handling for TreeExplainer output across different SHAP versions
            # In some versions, TreeExplainer returns [N, F] array (binary) or list of [N, F] arrays (multi-class)
            # or [N, F, C] array (multi-class)
            if isinstance(shap_values, list):
                if target_class < len(shap_values):
                    return shap_values[target_class]
                return shap_values[0]
            elif isinstance(shap_values, np.ndarray):
                if len(shap_values.shape) == 3: # (N_samples, N_features, N_classes)
                    return shap_values[:, :, target_class]
                return shap_values
            return shap_values
        else:
            # KernelExplainer returns a list of arrays (one per class)
            # or a 3D numpy array (N_samples, N_features, N_classes) in newer SHAP versions
            shap_values = self.explainer.shap_values(X_sample)
            if isinstance(shap_values, list):
                if target_class < len(shap_values):
                    return np.array(shap_values[target_class])
                return np.array(shap_values[0])
            elif isinstance(shap_values, np.ndarray):
                if len(shap_values.shape) == 3:  # (N_samples, N_features, N_classes)
                    return shap_values[:, :, target_class]
                return shap_values
            return np.array(shap_values)
            
    def get_feature_importance(self, X_sample, target_class=1):
        """
        Computes global feature importance based on mean absolute SHAP values.
        """
        attributions = self.explain(X_sample, target_class)
        mean_abs_shap = np.mean(np.abs(attributions), axis=0)
        
        # Sort features by importance
        sorted_indices = np.argsort(mean_abs_shap)[::-1]
        importance_list = [
            (self.feature_names[idx], mean_abs_shap[idx])
            for idx in sorted_indices
        ]
        return importance_list
