import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors


class RobustLIMEExplainerWrapper:
    def __init__(self, training_data, feature_names, mode="covariance", K=5, beta=0.1,
                 eta=0.2, kernel_width=None, enforce_constraints=False, model=None):
        """
        training_data    : numpy array (N, F) used to fit statistics and distance metrics.
        feature_names    : list of feature name strings.
        mode             : 'independent' | 'covariance' | 'knn'
        K                : nearest neighbours for KNN interpolation.
        beta             : scaling factor for perturbation variance.
        eta              : interpolation fraction for KNN sampling.
        kernel_width     : exponential kernel width (default sqrt(F)*0.75).
        enforce_constraints : DCA post-processing for one-hot groups.
        model            : optional bound model enabling benchmark API:
                               explainer.explain(x_sample, target_class=c)
        """
        self.training_data = training_data
        self.feature_names = feature_names
        self.mode  = mode
        self.K     = K
        self.beta  = beta
        self.eta   = eta
        self.enforce_constraints = enforce_constraints
        self.model = model

        self.means = np.mean(training_data, axis=0)
        self.stds  = np.std(training_data,  axis=0)
        self.stds[self.stds == 0] = 1e-5

        # Correlation matrix (covariance mode): entries in [-1,1], distances O(sqrt(F))
        cov_raw         = np.cov(training_data, rowvar=False)
        std_outer       = np.outer(self.stds, self.stds)
        self.covariance = cov_raw / std_outer
        np.fill_diagonal(self.covariance, 1.0)
        self.covariance = np.clip(self.covariance, -1.0, 1.0)
        self.covariance += np.eye(training_data.shape[1]) * 1e-4   # -> PD

        # KNN fitted on standardised data so distances are scale-invariant
        X_std   = (training_data - self.means) / self.stds
        self.nn = NearestNeighbors(n_neighbors=self.K + 1)
        self.nn.fit(X_std)
        self.X_std_train = X_std   # keep for interpolation

        self.kernel_width = kernel_width if kernel_width else np.sqrt(training_data.shape[1]) * 0.75

        self.protocol_cols = [i for i, n in enumerate(feature_names) if n.startswith('protocol_type_')]
        self.service_cols  = [i for i, n in enumerate(feature_names) if n.startswith('service_')]
        self.flag_cols     = [i for i, n in enumerate(feature_names) if n.startswith('flag_')]

    def set_mode(self, mode):
        self.mode = mode

    # ------------------------------------------------------------------
    def _generate_perturbations(self, x_sample, num_samples):
        F = len(x_sample)

        if self.mode == "independent":
            noise = np.random.normal(0, self.beta, size=(num_samples, F)) * self.stds
            perturbations = x_sample + noise

        elif self.mode == "covariance":
            # Sample in correlation space (bounded), scale back to original units
            noise_std     = np.random.multivariate_normal(
                np.zeros(F), self.beta * self.covariance, size=num_samples
            )
            perturbations = x_sample + noise_std * self.stds

        elif self.mode == "knn":
            # Interpolate in standardised space to prevent scale explosion
            x_std = (x_sample - self.means) / self.stds
            distances, indices = self.nn.kneighbors(x_std.reshape(1, -1))
            neighbor_indices = (indices[0][1:] if distances[0][0] < 1e-5
                                else indices[0][:self.K])
            perturbations_std = np.empty((num_samples, F))
            for m in range(num_samples):
                n_idx         = np.random.choice(neighbor_indices)
                neighbor_std  = self.X_std_train[n_idx]
                gamma         = np.random.uniform(0, self.eta)
                perturbations_std[m] = x_std + gamma * (neighbor_std - x_std)
            # Map back to original units
            perturbations = perturbations_std * self.stds + self.means

        else:
            raise ValueError(f"Unknown sampling mode: {self.mode}")

        if self.enforce_constraints:
            for p in perturbations:
                for group in [self.protocol_cols, self.service_cols, self.flag_cols]:
                    if len(group) > 0:
                        max_idx   = group[int(np.argmax(p[group]))]
                        p[group]  = 0.0
                        p[max_idx] = 1.0

        return perturbations

    # ------------------------------------------------------------------
    def explain(self, model_or_x, x_sample=None, target_class=1,
                num_samples=150, num_features=10):
        """
        Dual API:
          Benchmark API : explain(x_sample, target_class=c)  — model bound at init
          Standard API  : explain(model, x_sample, target_class=c)
        """
        if x_sample is None:
            if self.model is None:
                raise ValueError(
                    "RobustLIMEExplainerWrapper: no model bound. Pass model= at "
                    "construction time, or use explain(model, x_sample, ...)."
                )
            model    = self.model
            x_sample = model_or_x
        else:
            model = model_or_x

        x_sample = x_sample.flatten()

        perturbations = self._generate_perturbations(x_sample, num_samples)
        perturbations = np.vstack([x_sample.reshape(1, -1), perturbations])

        probs     = model.predict_proba(perturbations)
        y_targets = probs[:, target_class]

        scaled_diffs = (perturbations - x_sample) / self.stds
        distances    = np.linalg.norm(scaled_diffs, axis=1)
        weights      = np.exp(-(distances ** 2) / (self.kernel_width ** 2))

        ridge = Ridge(alpha=1.0, fit_intercept=True)
        ridge.fit(perturbations, y_targets, sample_weight=weights)
        coefs = ridge.coef_

        top_indices  = np.argsort(np.abs(coefs))[::-1][:num_features]
        attributions = [(self.feature_names[idx], float(coefs[idx]))
                        for idx in top_indices]
        return attributions

    def explain_batch(self, model_or_X, X_samples=None, target_class=1,
                      num_samples=150, num_features=10):
        if X_samples is None:
            X_samples = model_or_X
            model     = self.model
        else:
            model = model_or_X
        return [
            self.explain(model, X_samples[i], target_class=target_class,
                         num_samples=num_samples, num_features=num_features)
            for i in range(len(X_samples))
        ]
