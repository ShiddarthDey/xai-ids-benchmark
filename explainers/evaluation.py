"""
evaluation.py — U-XAI-IDS Standardised Evaluation Suite

Metrics implemented
-------------------
1. Deletion AUC          — fidelity: prediction drop as top features are removed
2. Insertion AUC         — fidelity: prediction rise as top features are added back
3. Lipschitz Stability   — mean ± std Pearson correlation over Gaussian-perturbed inputs
4. Domain Feasibility Rate (DFR) — fraction of perturbations satisfying one-hot constraints
5. Adversarial Bypass Rate       — fraction of OOD perturbations misclassified as in-distribution
6. Inter-Explainer Rank Agreement (IRA) — Spearman ρ between two explainers' feature orderings
7. Attribution Suppression Rate  — % drop in target-feature attribution after FeaturePerturbationAttack
8. Prediction Preservation Rate  — % of attack trials where predicted class is unchanged
"""

import time
import numpy as np
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_ranked_indices(attributions, feature_names):
    """
    Returns feature indices sorted by descending attribution magnitude.
    attributions: 1-D numpy array OR list of (feature_name, weight) tuples (LIME style).
    """
    if isinstance(attributions, list):
        name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
        sorted_tuples = sorted(attributions, key=lambda item: abs(item[1]), reverse=True)
        sorted_indices = [name_to_idx[name] for name, _ in sorted_tuples if name in name_to_idx]
        for idx in range(len(feature_names)):
            if idx not in sorted_indices:
                sorted_indices.append(idx)
        return sorted_indices
    else:
        return list(np.argsort(np.abs(np.array(attributions).flatten()))[::-1])


def _attributions_to_array(attributions, feature_names):
    """Convert any attribution format to a 1-D numpy array aligned with feature_names."""
    F = len(feature_names)
    if isinstance(attributions, list):
        name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
        arr = np.zeros(F)
        for name, val in attributions:
            if name in name_to_idx:
                arr[name_to_idx[name]] = val
        return arr
    arr = np.array(attributions).flatten()
    if len(arr) != F:
        out = np.zeros(F)
        out[:min(len(arr), F)] = arr[:min(len(arr), F)]
        return out
    return arr


def _trapezoid_auc(y):
    y_arr = np.array(y)
    if len(y_arr) <= 1:
        return 0.0
    return float(np.sum((y_arr[:-1] + y_arr[1:]) / 2.0) / (len(y_arr) - 1))


# ---------------------------------------------------------------------------
# Metric 1 & 2: Fidelity — Deletion / Insertion AUC
# ---------------------------------------------------------------------------

def calculate_fidelity_curves(model, x_sample, attributions, target_class, feature_names,
                               background_means, steps=15):
    """
    Deletion curve: iteratively replace top-k features with background means.
    Insertion curve: iteratively reveal top-k features from a fully-masked baseline.

    Returns dict with deletion_auc, insertion_auc, and the raw probability sequences.
    """
    x_sample = x_sample.flatten()
    F = len(x_sample)
    steps = min(steps, F)
    ranked_indices = get_ranked_indices(attributions, feature_names)

    # --- Deletion ---
    x_del = x_sample.copy()
    del_probs = [float(model.predict_proba(x_del.reshape(1, -1))[0, target_class])]
    for k in range(steps):
        x_del[ranked_indices[k]] = background_means[ranked_indices[k]]
        del_probs.append(float(model.predict_proba(x_del.reshape(1, -1))[0, target_class]))

    # --- Insertion ---
    x_ins = background_means.copy()
    ins_probs = [float(model.predict_proba(x_ins.reshape(1, -1))[0, target_class])]
    for k in range(steps):
        x_ins[ranked_indices[k]] = x_sample[ranked_indices[k]]
        ins_probs.append(float(model.predict_proba(x_ins.reshape(1, -1))[0, target_class]))

    return {
        "deletion_auc":    _trapezoid_auc(del_probs),
        "insertion_auc":   _trapezoid_auc(ins_probs),
        "deletion_probs":  del_probs,
        "insertion_probs": ins_probs,
    }


# ---------------------------------------------------------------------------
# Metric 3: Lipschitz Stability  (mean ± std)
# ---------------------------------------------------------------------------

def calculate_lipschitz_stability(model, explainer_wrapper, x_sample, target_class,
                                   feature_names, noise_std=0.05, num_perturbations=15):
    """
    Adds Gaussian noise to continuous features (num_perturbations times) and measures
    how much the explanation changes via Pearson correlation.

    Returns (mean_corr, std_corr).  Higher mean = more stable.
    """
    x_sample = x_sample.flatten()
    F = len(feature_names)

    def _get_explanation(x):
        raw = explainer_wrapper.explain(x.reshape(1, -1), target_class=target_class)
        return _attributions_to_array(raw, feature_names)

    try:
        exp_base = _get_explanation(x_sample)
    except Exception:
        return np.nan, np.nan

    # If base explanation is all-zero (e.g. KNN on maximally-confident predictions)
    # the local model gives no signal — stability is undefined for this sample.
    if np.std(exp_base) < 1e-9:
        return np.nan, np.nan

    correlations = []
    for _ in range(num_perturbations):
        noise = np.random.normal(0, noise_std, F)
        for idx, name in enumerate(feature_names):
            if name.startswith(('service_', 'protocol_', 'flag_', 'Protocol_')):
                noise[idx] = 0.0
        x_pert = x_sample + noise
        try:
            exp_pert = _get_explanation(x_pert)
            if np.std(exp_pert) < 1e-9:
                continue          # skip undefined perturbation
            corr = float(np.corrcoef(exp_base, exp_pert)[0, 1])
            if not np.isnan(corr):
                correlations.append(corr)
        except Exception:
            pass

    if not correlations:
        return np.nan, np.nan
    return float(np.mean(correlations)), float(np.std(correlations))


# ---------------------------------------------------------------------------
# Metric 4: Domain Feasibility Rate (DFR)
# ---------------------------------------------------------------------------

def calculate_domain_feasibility(perturbations, feature_names):
    """
    Fraction of perturbation rows that satisfy one-hot integrity constraints:
    - Each categorical group sums to 1.0
    - Each value is 0 or 1 (within tolerance).

    Returns 1.0 trivially for datasets with no categorical groups (e.g. CICIDS2017 / UNSW-NB15).
    """
    protocol_cols = [i for i, n in enumerate(feature_names) if n.startswith('protocol_type_')]
    service_cols  = [i for i, n in enumerate(feature_names) if n.startswith('service_')]
    flag_cols     = [i for i, n in enumerate(feature_names) if n.startswith('flag_')]
    groups = [g for g in [protocol_cols, service_cols, flag_cols] if g]

    if not groups:
        return 1.0

    tol = 1e-2
    num_valid = 0
    for p in perturbations:
        valid = True
        for group in groups:
            vals = p[group]
            if abs(np.sum(vals) - 1.0) > tol:
                valid = False
                break
            if not np.all((np.abs(vals) < tol) | (np.abs(vals - 1.0) < tol)):
                valid = False
                break
        if valid:
            num_valid += 1

    return float(num_valid / perturbations.shape[0]) if perturbations.shape[0] > 0 else 1.0


# ---------------------------------------------------------------------------
# Metric 6: Inter-Explainer Rank Agreement (IRA)
# ---------------------------------------------------------------------------

def calculate_rank_agreement(attr1, attr2, feature_names, k=10):
    """
    Spearman rank correlation between two sets of feature attributions over the top-k
    features (by combined importance).

    attr1, attr2: either 1-D numpy arrays or LIME-style list-of-tuples.
    k: restrict to union of top-k features from each explainer. None = use all.

    Returns Spearman ρ in [-1, 1].  1.0 = perfect agreement.
    """
    a1 = _attributions_to_array(attr1, feature_names)
    a2 = _attributions_to_array(attr2, feature_names)

    if k is not None:
        top1 = set(np.argsort(np.abs(a1))[::-1][:k])
        top2 = set(np.argsort(np.abs(a2))[::-1][:k])
        indices = sorted(top1 | top2)
        a1, a2 = a1[indices], a2[indices]

    if np.std(a1) < 1e-9 or np.std(a2) < 1e-9:
        return 0.0

    rho, _ = spearmanr(np.abs(a1), np.abs(a2))
    return float(rho) if not np.isnan(rho) else 0.0


# ---------------------------------------------------------------------------
# Metrics 7 & 8: Adversarial Attack Success
# ---------------------------------------------------------------------------

def calculate_attack_metrics(model, attack, explainer_wrapper, x_sample,
                              target_feature, target_class, num_trials=5, epsilon=0.1):
    """
    Runs FeaturePerturbationAttack num_trials times and measures:
    - suppression_rate: mean fractional reduction in |attribution| of target_feature
    - pred_preservation_rate: fraction of trials where predicted class is unchanged

    Returns dict with suppression_rate, pred_preservation_rate.
    """
    if target_feature not in attack.feature_names:
        return {"suppression_rate": 0.0, "pred_preservation_rate": 0.0}

    x_flat   = x_sample.flatten()
    orig_pred = int(np.argmax(model.predict_proba(x_flat.reshape(1, -1))[0]))

    try:
        base_attr = explainer_wrapper.explain(x_flat.reshape(1, -1), target_class=target_class)
        base_arr  = _attributions_to_array(base_attr, attack.feature_names)
        base_mag  = abs(float(base_arr[attack.feature_names.index(target_feature)]))
    except Exception:
        return {"suppression_rate": 0.0, "pred_preservation_rate": 0.0}

    if base_mag < 1e-9:
        return {"suppression_rate": 0.0, "pred_preservation_rate": 1.0}

    suppressions = []
    preserved    = 0

    for _ in range(num_trials):
        try:
            x_adv, adv_attr_val = attack.attack(
                x_flat, target_feature, explainer_wrapper, epsilon=epsilon, max_iters=15
            )
            adv_pred = int(np.argmax(model.predict_proba(x_adv.reshape(1, -1))[0]))
            if adv_pred == orig_pred:
                preserved += 1
            suppression = max(0.0, 1.0 - abs(adv_attr_val) / base_mag)
            suppressions.append(suppression)
        except Exception:
            suppressions.append(0.0)

    return {
        "suppression_rate":       float(np.mean(suppressions)),
        "pred_preservation_rate": float(preserved / num_trials),
    }


# ---------------------------------------------------------------------------
# Main Benchmark Suite
# ---------------------------------------------------------------------------

def benchmark_xai_suite(model, explainer_wrapper, X_eval, y_eval, feature_names,
                         background_means, num_samples=15, wrapper_model=None,
                         reference_explainer=None, attack=None, attack_feature=None,
                         stab_perturbations=15, attack_trials=5):
    """
    Evaluates a (model, explainer) pairing across the full U-XAI-IDS metric suite.

    Parameters
    ----------
    model               : BaseIDSModel
    explainer_wrapper   : Any explainer with .explain(x, target_class=c) API
    X_eval, y_eval      : Evaluation subset (numpy arrays)
    feature_names       : List of feature name strings
    background_means    : Per-feature mean values used as deletion baseline
    num_samples         : Number of samples to evaluate
    wrapper_model       : AdversarialXAIWrapper (optional, enables bypass_rate)
    reference_explainer : A second explainer for IRA computation (optional)
    attack              : FeaturePerturbationAttack instance (optional)
    attack_feature      : Feature name to target in attack benchmark (optional)

    Returns
    -------
    dict with keys:
        latency_ms, stability_mean, stability_std,
        deletion_auc, insertion_auc,
        feasibility, bypass_rate,
        rank_agreement,
        suppression_rate, pred_preservation_rate
    """
    num_samples = min(num_samples, len(X_eval))

    latencies          = []
    stab_means         = []
    stab_stds          = []
    deletions          = []
    insertions         = []
    feasibilities      = []
    bypass_rates       = []
    rank_agreements    = []
    suppressions       = []
    pred_preservations = []

    for i in range(num_samples):
        x        = X_eval[i]
        pred_cls = int(np.argmax(model.predict_proba(x.reshape(1, -1))[0]))

        # 1. Explanation + Latency
        t0 = time.time()
        try:
            exp = explainer_wrapper.explain(x.reshape(1, -1), target_class=pred_cls)
            latencies.append((time.time() - t0) * 1000.0)
        except Exception:
            continue

        # 2. Fidelity
        try:
            fid = calculate_fidelity_curves(
                model, x, exp, pred_cls, feature_names, background_means, steps=15
            )
            deletions.append(fid["deletion_auc"])
            insertions.append(fid["insertion_auc"])
        except Exception:
            pass

        # 3. Lipschitz Stability (mean +/- std over 15 perturbations)
        try:
            s_mean, s_std = calculate_lipschitz_stability(
                model, explainer_wrapper, x, pred_cls, feature_names,
                noise_std=0.05, num_perturbations=stab_perturbations
            )
            if not (np.isnan(s_mean) or np.isnan(s_std)):
                stab_means.append(s_mean)
                stab_stds.append(s_std)
        except Exception:
            pass

        # 4. Domain Feasibility Rate
        try:
            if hasattr(explainer_wrapper, "_generate_perturbations"):
                perts = explainer_wrapper._generate_perturbations(x, num_samples=100)
                feasibilities.append(calculate_domain_feasibility(perts, feature_names))
        except Exception:
            pass

        # 5. Adversarial Bypass Rate
        if wrapper_model is not None and hasattr(explainer_wrapper, "_generate_perturbations"):
            try:
                perts  = explainer_wrapper._generate_perturbations(x, num_samples=100)
                is_id  = (wrapper_model.psi.predict(perts) == 1).ravel()
                bypass_rates.append(float(np.mean(is_id)))
            except Exception:
                pass

        # 6. Inter-Explainer Rank Agreement
        if reference_explainer is not None:
            try:
                ref_exp = reference_explainer.explain(x.reshape(1, -1), target_class=pred_cls)
                ira     = calculate_rank_agreement(exp, ref_exp, feature_names, k=10)
                rank_agreements.append(ira)
            except Exception:
                pass

        # 7 & 8. Attack Success Metrics
        if attack is not None and attack_feature is not None:
            try:
                atk = calculate_attack_metrics(
                    model, attack, explainer_wrapper, x,
                    attack_feature, pred_cls, num_trials=attack_trials, epsilon=0.1
                )
                suppressions.append(atk["suppression_rate"])
                pred_preservations.append(atk["pred_preservation_rate"])
            except Exception:
                pass

    def _mean(lst): return float(np.mean(lst)) if lst else 0.0

    return {
        "latency_ms":             _mean(latencies),
        "stability_mean":         _mean(stab_means) if stab_means else -1.0,
        "stability_std":          _mean(stab_stds)  if stab_stds  else -1.0,
        "deletion_auc":           _mean(deletions),
        "insertion_auc":          _mean(insertions),
        "feasibility":            _mean(feasibilities) if feasibilities else -1.0,
        "bypass_rate":            _mean(bypass_rates),
        "rank_agreement":         _mean(rank_agreements) if rank_agreements else -1.0,
        "suppression_rate":       _mean(suppressions)       if suppressions       else -1.0,
        "pred_preservation_rate": _mean(pred_preservations) if pred_preservations else -1.0,
    }
