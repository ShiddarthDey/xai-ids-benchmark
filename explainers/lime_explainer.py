from lime.lime_tabular import LimeTabularExplainer
import numpy as np

class LIMEExplainerWrapper:
    def __init__(self, training_data, feature_names, class_names=None, mode="classification"):
        """
        training_data: numpy array of shape (N, F), used to compute training statistics (mean, std, min, max)
        feature_names: list of feature name strings
        class_names: list of class name strings
        mode: 'classification' or 'regression'
        """
        self.feature_names = feature_names
        self.class_names = class_names if class_names else [str(i) for i in range(5)]
        
        self.explainer = LimeTabularExplainer(
            training_data=training_data,
            feature_names=feature_names,
            class_names=self.class_names,
            mode=mode,
            verbose=False,
            discretize_continuous=False  # Keeping continuous continuous gives smoother feature attributions
        )
        
    def explain(self, model, x_sample, target_class=1, num_features=10):
        """
        Explain a single instance.
        x_sample: 1D numpy array representing a single sample (shape: (F,))
        target_class: index of class to explain (default is 1, e.g., DoS)
        num_features: number of features to include in the explanation
        
        Returns a list of tuples: (feature_name, attribution_weight) sorted by importance.
        """
        exp = self.explainer.explain_instance(
            data_row=x_sample,
            predict_fn=model.predict_proba,
            labels=(target_class,),
            num_features=num_features
        )
        
        # Get attributions for the target class
        # exp.as_list returns a list of (feature_name, value) tuples
        return exp.as_list(label=target_class)
        
    def explain_batch(self, model, X_samples, target_class=1, num_features=10):
        """
        Explain a batch of samples.
        X_samples: 2D numpy array of shape (N, F)
        
        Returns a list of list of tuples (one explanation list per sample).
        """
        explanations = []
        for i in range(len(X_samples)):
            exp = self.explain(model, X_samples[i], target_class=target_class, num_features=num_features)
            explanations.append(exp)
        return explanations
