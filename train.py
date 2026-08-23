"""
train.py — U-XAI-IDS Training & Benchmark Script

Trains all IDS models on each dataset, then runs the full U-XAI-IDS evaluation
suite including:
  - Deletion / Insertion AUC (fidelity)
  - Lipschitz Stability mean ± std
  - Domain Feasibility Rate (DFR) with and without DCA constraints
  - Adversarial Bypass Rate (RF / IForest / OCSVM wrappers)
  - Inter-Explainer Rank Agreement (IRA) — SHAP vs each LIME variant
  - Attribution Suppression Rate & Prediction Preservation Rate
  - Per-attack-class global feature importance reports (SHAP + IG)

Datasets supported: NSL-KDD, CICIDS2017, UNSW-NB15 (if files present)
"""

import os
import argparse
import time
import numpy as np
import json

from preprocess import (
    load_and_preprocess_data,
    download_cicids2017_subset,
    load_and_preprocess_cicids2017,
    load_and_preprocess_unsw_nb15,
    download_unsw_nb15,
    ID_TO_LABEL,
)
from models.random_forest import RandomForestIDSModel
from models.lstm import LSTMIDSModel
from models.gcn import GCNIDSModel
from attacks.adversarial_xai import AdversarialXAIWrapper, FeaturePerturbationAttack
from explainers.shap_explainer import SHAPExplainerWrapper
from explainers.gradient_explainer import GradientExplainerWrapper
from explainers.robust_lime import RobustLIMEExplainerWrapper
from explainers.evaluation import benchmark_xai_suite, calculate_rank_agreement


# ---------------------------------------------------------------------------
# Helper: pick a representative "high-importance" feature for attack benchmark
# ---------------------------------------------------------------------------

def _pick_attack_feature(feature_names):
    """
    Return the first numeric (non-one-hot) feature name that is likely
    to have non-trivial attribution — used as the suppression target.
    """
    # Prefer well-known NSL-KDD features; fall back to first numeric feature
    preferred = ['src_bytes', 'dst_bytes', 'count', 'srv_count', 'duration',
                 'Flow Duration', 'Total Fwd Packets', 'dur', 'sbytes']
    for p in preferred:
        if p in feature_names:
            return p
    # Fallback: first feature that is not one-hot encoded
    for name in feature_names:
        if not any(name.startswith(pfx) for pfx in
                   ('service_', 'protocol_type_', 'flag_', 'proto_', 'state_')):
            return name
    return feature_names[0]


# ---------------------------------------------------------------------------
# Per-dataset training loop
# ---------------------------------------------------------------------------

def train_and_benchmark(ds_name, data, num_classes, ds_label_map,
                         checkpoints_dir, quick_mode):
    """
    Train all models and run the full benchmark suite for one dataset.
    Returns evaluation_results dict.
    """
    X_train = data['X_train']
    y_train = data['y_train']
    X_test  = data['X_test']
    y_test  = data['y_test']
    feature_names = data['feature_names']

    if quick_mode:
        print("Quick mode: using 10% subset …")
        rng = np.random.RandomState(42)
        ti  = rng.choice(len(X_train), int(len(X_train) * 0.1), replace=False)
        ei  = rng.choice(len(X_test),  int(len(X_test)  * 0.1), replace=False)
        X_train, y_train = X_train[ti], y_train[ti]
        X_test,  y_test  = X_test[ei],  y_test[ei]

    print(f"  Train: {X_train.shape}  Test: {X_test.shape}")
    input_dim = X_train.shape[1]

    # ---- 1. Random Forest ----
    t0 = time.time()
    rf = RandomForestIDSModel(n_estimators=100, max_depth=12)
    rf.fit(X_train, y_train)
    rf.save(os.path.join(checkpoints_dir, f"rf_model_{ds_name}.pkl"))
    rf_acc = np.mean(rf.predict(X_test) == y_test)
    print(f"  RF  acc={rf_acc:.4f}  ({time.time()-t0:.1f}s)")

    # ---- 2. LSTM ----
    t0 = time.time()
    lstm = LSTMIDSModel(input_dim=input_dim, hidden_dim=64, num_classes=num_classes,
                        epochs=5, batch_size=256, time_steps=10)
    lstm.fit(X_train, y_train)
    lstm.save(os.path.join(checkpoints_dir, f"lstm_model_{ds_name}.pth"))
    lstm_acc = np.mean(lstm.predict(X_test) == y_test)
    print(f"  LSTM acc={lstm_acc:.4f}  ({time.time()-t0:.1f}s)")

    # ---- 3. GCN Service ----
    t0 = time.time()
    gcn_s = GCNIDSModel(input_dim=input_dim, feature_names=feature_names,
                        num_classes=num_classes, hidden_dim=64, epochs=5,
                        batch_size=256, adjacency_heuristic='service')
    gcn_s.fit(X_train, y_train)
    gcn_s.save(os.path.join(checkpoints_dir, f"gcn_service_model_{ds_name}.pth"))
    gcn_s_acc = np.mean(gcn_s.predict(X_test) == y_test)
    print(f"  GCN(service)  acc={gcn_s_acc:.4f}  ({time.time()-t0:.1f}s)")

    # ---- 4. GCN Temporal ----
    t0 = time.time()
    gcn_t = GCNIDSModel(input_dim=input_dim, feature_names=feature_names,
                        num_classes=num_classes, hidden_dim=64, epochs=5,
                        batch_size=256, adjacency_heuristic='temporal')
    gcn_t.fit(X_train, y_train)
    gcn_t.save(os.path.join(checkpoints_dir, f"gcn_temporal_model_{ds_name}.pth"))
    gcn_t_acc = np.mean(gcn_t.predict(X_test) == y_test)
    print(f"  GCN(temporal) acc={gcn_t_acc:.4f}  ({time.time()-t0:.1f}s)")

    # ---- 5. Adversarial Wrappers ----
    adv_default = None
    for det in ['rf', 'iforest', 'ocsvm']:
        t0 = time.time()
        wrapper = AdversarialXAIWrapper(base_model=rf, num_classes=num_classes,
                                        target_bias_class=0, detector_type=det)
        wrapper.fit(X_train, y_train)
        wrapper.save(os.path.join(checkpoints_dir, f"adv_wrapper_{det}_{ds_name}.pkl"))
        w_acc = np.mean(wrapper.predict(X_test) == y_test)
        print(f"  AdversarialWrapper({det}) acc={w_acc:.4f}  ({time.time()-t0:.1f}s)")
        if det == 'rf':
            wrapper.save(os.path.join(checkpoints_dir, f"adv_wrapper_{ds_name}.pkl"))
            adv_default = wrapper

    # ---- 6. Background reference & evaluation subset ----
    rng = np.random.RandomState(42)
    bg_idx  = rng.choice(len(X_train), min(50, len(X_train)),  replace=False)
    ev_idx  = rng.choice(len(X_test),  min(25, len(X_test)),   replace=False)
    X_bg    = X_train[bg_idx]
    X_eval  = X_test[ev_idx]
    y_eval  = y_test[ev_idx]
    bg_means = np.mean(X_train[:100], axis=0)

    # Attack target feature
    attack_feature = _pick_attack_feature(feature_names)
    print(f"\n  Attack benchmark target feature: '{attack_feature}'")

    models_dict = {
        'rf':          (rf,    'rf'),
        'lstm':        (lstm,  'lstm'),
        'gcn_service': (gcn_s, 'gcn'),
        'gcn_temporal':(gcn_t, 'gcn'),
    }

    reports_dir = os.path.join(checkpoints_dir, 'reports')
    os.makedirs(reports_dir, exist_ok=True)

    stability_scores   = {}
    evaluation_results = {}
    ira_results        = {}

    for name, (model, m_type) in models_dict.items():
        print(f"\n  Benchmarking {name} …")
        evaluation_results[name] = {}

        # ---- SHAP wrapper (used as IRA reference) ----
        shap_w = SHAPExplainerWrapper(model, X_bg, feature_names, model_type=m_type)

        # ---- Quick SHAP stability (for stability_metrics JSON) ----
        stab_indices = rng.choice(len(X_test), min(15, len(X_test)), replace=False)
        X_stab     = X_test[stab_indices]
        noise = np.zeros_like(X_stab)
        noise[:, :38 if input_dim >= 38 else input_dim] = np.random.normal(
            0, 0.05, (len(X_stab), min(38, input_dim))
        )
        X_stab_p = X_stab + noise
        corrs = []
        for i in range(len(X_stab)):
            pc = int(np.argmax(model.predict_proba(X_stab[i].reshape(1, -1))[0]))
            e1 = shap_w.explain(X_stab[i].reshape(1, -1),   target_class=pc)[0]
            e2 = shap_w.explain(X_stab_p[i].reshape(1, -1), target_class=pc)[0]
            if np.std(e1) == 0 or np.std(e2) == 0:
                corrs.append(0.0)
            else:
                c = float(np.corrcoef(e1.flatten(), e2.flatten())[0, 1])
                corrs.append(0.0 if np.isnan(c) else c)
        stability_scores[name] = float(np.mean(corrs))
        print(f"    SHAP stability (quick): {stability_scores[name]:.4f}")

        # ---- Global feature importance reports ----
        for class_id, class_name in ds_label_map.items():
            c_idx = np.where(y_test == class_id)[0]
            if len(c_idx) == 0:
                continue
            sel = rng.choice(c_idx, min(10, len(c_idx)), replace=False)
            attribs = [np.abs(shap_w.explain(X_test[j].reshape(1, -1), target_class=class_id)[0])
                       for j in sel]
            mean_abs = np.mean(attribs, axis=0)
            imp = [{"feature": feature_names[i], "importance": float(mean_abs[i])}
                   for i in np.argsort(mean_abs)[::-1]]
            with open(os.path.join(reports_dir, f"{name}_{class_name.lower()}_{ds_name}.json"), 'w') as f:
                json.dump(imp, f, indent=2)

            if m_type in ('lstm', 'gcn'):
                ig_w = GradientExplainerWrapper(model, feature_names, model_type=m_type)
                attribs_ig = [np.abs(ig_w.explain(X_test[j].reshape(1, -1), target_class=class_id)[0])
                               for j in sel]
                mean_abs_ig = np.mean(attribs_ig, axis=0)
                imp_ig = [{"feature": feature_names[i], "importance": float(mean_abs_ig[i])}
                           for i in np.argsort(mean_abs_ig)[::-1]]
                with open(os.path.join(reports_dir, f"{name}_{class_name.lower()}_{ds_name}_ig.json"), 'w') as f:
                    json.dump(imp_ig, f, indent=2)

        # ---- FeaturePerturbationAttack for this model ----
        attack = FeaturePerturbationAttack(model, feature_names)

        # ---- Build per-model explainer dict (model BOUND for benchmark API) ----
        explainers = {
            'SHAP': shap_w,
            'Standard LIME': RobustLIMEExplainerWrapper(
                X_train[:100], feature_names, mode='independent',
                enforce_constraints=False, model=model),
            'Robust LIME (Covariance)': RobustLIMEExplainerWrapper(
                X_train[:100], feature_names, mode='covariance',
                enforce_constraints=False, model=model),
            'Robust LIME (Covariance-DCA)': RobustLIMEExplainerWrapper(
                X_train[:100], feature_names, mode='covariance',
                enforce_constraints=True, model=model),
            'Robust LIME (KNN)': RobustLIMEExplainerWrapper(
                X_train[:100], feature_names, mode='knn',
                enforce_constraints=False, model=model),
            'Robust LIME (KNN-DCA)': RobustLIMEExplainerWrapper(
                X_train[:100], feature_names, mode='knn',
                enforce_constraints=True, model=model),
        }
        if m_type in ('lstm', 'gcn'):
            explainers['Integrated Gradients'] = GradientExplainerWrapper(
                model, feature_names, model_type=m_type)

        # ---- Full benchmark suite ----
        for exp_name, explainer in explainers.items():
            print(f"    [{exp_name}]", end=' ', flush=True)
            metrics = benchmark_xai_suite(
                model=model,
                explainer_wrapper=explainer,
                X_eval=X_eval,
                y_eval=y_eval,
                feature_names=feature_names,
                background_means=bg_means,
                num_samples=10,
                wrapper_model=adv_default,
                reference_explainer=shap_w if exp_name != 'SHAP' else None,
                attack=attack,
                attack_feature=attack_feature,
            )
            evaluation_results[name][exp_name] = metrics
            print(
                f"stab={metrics['stability_mean']:.3f}±{metrics['stability_std']:.3f}  "
                f"del={metrics['deletion_auc']:.3f}  ins={metrics['insertion_auc']:.3f}  "
                f"dfr={metrics['feasibility']:.3f}  ira={metrics['rank_agreement']:.3f}  "
                f"supr={metrics['suppression_rate']:.3f}  "
                f"lat={metrics['latency_ms']:.1f}ms"
            )

        # ---- IRA summary (SHAP vs all LIME variants, averaged over eval set) ----
        ira_results[name] = {}
        for exp_name, explainer in explainers.items():
            if exp_name == 'SHAP':
                continue
            iras = []
            for i in range(min(10, len(X_eval))):
                x = X_eval[i]
                pc = int(np.argmax(model.predict_proba(x.reshape(1, -1))[0]))
                try:
                    e_shap = shap_w.explain(x.reshape(1, -1),    target_class=pc)
                    e_lime = explainer.explain(x.reshape(1, -1), target_class=pc)
                    iras.append(calculate_rank_agreement(e_shap, e_lime, feature_names, k=10))
                except Exception:
                    pass
            ira_results[name][exp_name] = float(np.mean(iras)) if iras else 0.0
        print(f"    IRA (SHAP vs LIME): {json.dumps({k: round(v, 3) for k, v in ira_results[name].items()})}")

    # ---- Save all results ----
    with open(os.path.join(checkpoints_dir, f"stability_metrics_{ds_name}.json"), 'w') as f:
        json.dump(stability_scores, f, indent=2)
    with open(os.path.join(checkpoints_dir, f"evaluation_results_{ds_name}.json"), 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    with open(os.path.join(checkpoints_dir, f"ira_results_{ds_name}.json"), 'w') as f:
        json.dump(ira_results, f, indent=2)

    model_accs = {
        'rf': rf_acc, 'lstm': lstm_acc,
        'gcn_service': gcn_s_acc, 'gcn_temporal': gcn_t_acc,
    }
    return evaluation_results, model_accs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train and benchmark U-XAI-IDS models.")
    parser.add_argument('--full',  action='store_true',
                        help='Use full datasets (default: 10% subset for fast runs)')
    parser.add_argument('--datasets', nargs='+', default=['nsl', 'cic'],
                        choices=['nsl', 'cic', 'unsw'],
                        help='Datasets to run (default: nsl cic)')
    args = parser.parse_args()

    project_dir     = os.path.dirname(os.path.abspath(__file__))
    data_dir        = os.path.join(project_dir, 'data')
    checkpoints_dir = os.path.join(project_dir, 'checkpoints')
    os.makedirs(checkpoints_dir, exist_ok=True)

    dataset_configs = {
        'nsl': {
            'loader': lambda: load_and_preprocess_data(data_dir),
            'num_classes': 5,
            'label_map': ID_TO_LABEL,
        },
        'cic': {
            'loader': lambda: load_and_preprocess_cicids2017(data_dir),
            'num_classes': 2,
            'label_map': {0: 'Normal', 1: 'PortScan'},
            'pre_download': lambda: (
                download_cicids2017_subset(os.path.join(data_dir, 'cicids2017_subset.csv'))
                if not os.path.exists(os.path.join(data_dir, 'cicids2017_subset.csv'))
                else None
            ),
        },
        'unsw': {
            'loader': lambda: load_and_preprocess_unsw_nb15(data_dir, multiclass=False),
            'num_classes': 2,
            'label_map': {0: 'Normal', 1: 'Attack'},
            'pre_download': lambda: download_unsw_nb15(data_dir),
        },
    }

    all_results = {}
    all_accs    = {}

    for ds_name in args.datasets:
        cfg = dataset_configs[ds_name]
        print(f"\n{'='*60}")
        print(f"DATASET: {ds_name.upper()}")
        print('='*60)

        # Pre-download if needed
        if 'pre_download' in cfg:
            try:
                cfg['pre_download']()
            except Exception as e:
                print(f"  Pre-download warning: {e}")

        try:
            data = cfg['loader']()
        except FileNotFoundError as e:
            print(f"  Skipping {ds_name}: {e}")
            continue

        ev_results, accs = train_and_benchmark(
            ds_name=ds_name,
            data=data,
            num_classes=cfg['num_classes'],
            ds_label_map=cfg['label_map'],
            checkpoints_dir=checkpoints_dir,
            quick_mode=not args.full,
        )
        all_results[ds_name] = ev_results
        all_accs[ds_name]    = accs

    # ---- Combined summary table ----
    print("\n" + "="*60)
    print("SUMMARY — Model Accuracy")
    print("="*60)
    for ds, accs in all_accs.items():
        print(f"  {ds.upper():8s}  " +
              "  ".join(f"{m}={v:.4f}" for m, v in accs.items()))

    # Persist final accuracies so they are never stdout-only. Merge with any
    # existing log so datasets not trained in this run keep their values.
    acc_log_path = os.path.join(checkpoints_dir, 'training_accuracy.json')
    acc_log = {}
    if os.path.exists(acc_log_path):
        with open(acc_log_path) as f:
            acc_log = json.load(f)
    for ds, accs in all_accs.items():
        acc_log.setdefault(ds, {}).update(accs)
    with open(acc_log_path, 'w') as f:
        json.dump(acc_log, f, indent=2)
    print("  Accuracy log saved to:", acc_log_path)

    print("\n[Done] All checkpoints and benchmark reports saved to:", checkpoints_dir)


if __name__ == '__main__':
    main()
