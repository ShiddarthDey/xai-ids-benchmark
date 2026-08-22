"""
benchmark_multiseed.py — Publication-grade, RESUMABLE multi-seed evaluation for U-XAI-IDS.

Key features
------------
* Multi-seed CIs: every metric aggregated as mean +/- 95% CI (Student-t over seeds).
* RESUMABLE: results are saved after EVERY (model, explainer) cell. If the machine
  sleeps/shuts down, just re-run the same command -- completed cells are skipped and
  the run continues where it stopped. Nothing is recomputed.
* Speed knobs: --fast preset, --samples, --seeds, --stab-perturbations,
  --attack-trials, --skip-shap-deep (skip the slow SHAP-on-LSTM/GCN cells).
* Adaptive: skips torch models / SHAP automatically if those deps are missing.

Typical usage
-------------
  # First pass, quick (~15-25 min), still 3 seeds:
  python benchmark_multiseed.py --fast

  # Full rigor (run it as many times as needed -- it resumes):
  python benchmark_multiseed.py --datasets nsl cic --samples 200 --seeds 42 1 7 123 2024

  # Force a clean re-run:
  python benchmark_multiseed.py --fresh ...

Output: <out>/evaluation_multiseed_<ds>.json
"""
import os, sys, json, time, argparse, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath("."))

from scipy import stats

from preprocess import load_and_preprocess_data, load_and_preprocess_cicids2017
from models.random_forest import RandomForestIDSModel
from explainers.robust_lime import RobustLIMEExplainerWrapper
from explainers.evaluation import benchmark_xai_suite
from attacks.adversarial_xai import FeaturePerturbationAttack

HAVE_TORCH = True
try:
    from models.lstm import LSTMIDSModel
    from models.gcn import GCNIDSModel
    from explainers.gradient_explainer import GradientExplainerWrapper
except Exception as e:
    HAVE_TORCH = False
    print(f"[info] torch/deep models unavailable -> RF-only mode ({e})")

HAVE_SHAP = True
try:
    from explainers.shap_explainer import SHAPExplainerWrapper
except Exception as e:
    HAVE_SHAP = False
    print(f"[info] shap unavailable -> SHAP explainer skipped ({e})")

def _keep_awake(enable=True):
    """Prevent Windows from sleeping/hibernating while the benchmark runs.
    No-op on non-Windows platforms."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


METRIC_KEYS = ["latency_ms", "stability_mean", "stability_std", "deletion_auc",
               "insertion_auc", "feasibility", "bypass_rate", "rank_agreement",
               "suppression_rate", "pred_preservation_rate"]


def _pick_attack_feature(feature_names):
    for p in ["src_bytes", "dst_bytes", "count", "srv_count", "duration",
              "Flow Duration", "Total Fwd Packets", "dur", "sbytes"]:
        if p in feature_names:
            return p
    for n in feature_names:
        if not any(n.startswith(pfx) for pfx in
                   ("service_", "protocol_type_", "flag_", "proto_", "state_")):
            return n
    return feature_names[0]


def load_models(ds, input_dim, num_classes, feature_names, ckpt):
    models = {}
    rf = RandomForestIDSModel(num_classes=num_classes)
    rf.load(os.path.join(ckpt, f"rf_model_{ds}.pkl"))
    models["rf"] = (rf, "rf")
    if HAVE_TORCH:
        try:
            lstm = LSTMIDSModel(input_dim=input_dim, num_classes=num_classes)
            lstm.load(os.path.join(ckpt, f"lstm_model_{ds}.pth"))
            models["lstm"] = (lstm, "lstm")
        except Exception as e:
            print(f"  [skip] lstm ({e})")
        for tag in ["service", "temporal"]:
            try:
                g = GCNIDSModel(input_dim=input_dim, feature_names=feature_names,
                                num_classes=num_classes, adjacency_heuristic=tag)
                g.load(os.path.join(ckpt, f"gcn_{tag}_model_{ds}.pth"))
                models[f"gcn_{tag}"] = (g, "gcn")
            except Exception as e:
                print(f"  [skip] gcn_{tag} ({e})")
    return models


def build_explainers(model, m_type, X_train, X_bg, feature_names, skip_shap_deep):
    expl = {}
    if HAVE_SHAP and not (skip_shap_deep and m_type in ("lstm", "gcn")):
        expl["SHAP"] = SHAPExplainerWrapper(model, X_bg, feature_names, model_type=m_type)
    expl["Standard LIME"] = RobustLIMEExplainerWrapper(
        X_train[:100], feature_names, mode="independent", enforce_constraints=False, model=model)
    expl["Robust LIME (Covariance)"] = RobustLIMEExplainerWrapper(
        X_train[:100], feature_names, mode="covariance", enforce_constraints=False, model=model)
    expl["Robust LIME (Covariance-DCA)"] = RobustLIMEExplainerWrapper(
        X_train[:100], feature_names, mode="covariance", enforce_constraints=True, model=model)
    expl["Robust LIME (KNN)"] = RobustLIMEExplainerWrapper(
        X_train[:100], feature_names, mode="knn", enforce_constraints=False, model=model)
    expl["Robust LIME (KNN-DCA)"] = RobustLIMEExplainerWrapper(
        X_train[:100], feature_names, mode="knn", enforce_constraints=True, model=model)
    if HAVE_TORCH and m_type in ("lstm", "gcn"):
        expl["Integrated Gradients"] = GradientExplainerWrapper(model, feature_names, model_type=m_type)
    return expl


def aggregate(per_seed_runs):
    out = {}
    for k in METRIC_KEYS:
        vals = [r[k] for r in per_seed_runs if r.get(k) is not None]
        defined = [v for v in vals if v > -0.999]
        if not defined:
            out[k] = {"mean": -1.0, "ci95": 0.0, "std": 0.0, "n_seeds": 0,
                      "per_seed": [round(v, 5) for v in vals]}
            continue
        arr = np.array(defined, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        ci95 = float(stats.t.ppf(0.975, len(arr) - 1) * std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        out[k] = {"mean": round(mean, 5), "ci95": round(ci95, 5),
                  "std": round(std, 5), "n_seeds": len(arr),
                  "per_seed": [round(v, 5) for v in vals]}
    return out


def run_dataset(ds, data, num_classes, args):
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    feature_names = data["feature_names"]
    input_dim = X_train.shape[1]
    bg_means = np.mean(X_train[:100], axis=0)
    X_bg = X_train[:50]
    attack_feature = _pick_attack_feature(feature_names)
    out_path = os.path.join(args.out, f"evaluation_multiseed_{ds}.json")

    # ---- Resume: load any existing results ----
    results = {}
    if os.path.exists(out_path) and not args.fresh:
        try:
            results = json.load(open(out_path))
            done = sum(len(v) for v in results.values())
            print(f"[resume] {out_path}: {done} cells already done -> skipping them")
        except Exception:
            results = {}

    models = load_models(ds, input_dim, num_classes, feature_names, args.ckpt)
    print(f"\n=== {ds.upper()} | models: {list(models)} | N={args.samples} x {len(args.seeds)} seeds ===")

    for mname, (model, m_type) in models.items():
        explainers = build_explainers(model, m_type, X_train, X_bg, feature_names, args.skip_shap_deep)
        attack = FeaturePerturbationAttack(model, feature_names)
        shap_ref = explainers.get("SHAP")
        results.setdefault(mname, {})
        for ename, expl in explainers.items():
            if ename in results[mname]:      # <-- resume: skip completed cell
                print(f"  [done] {mname}/{ename}")
                continue
            t0 = time.time()
            try:
                per_seed = []
                for sd in args.seeds:
                    rng = np.random.RandomState(sd)
                    np.random.seed(sd)
                    n = min(args.samples, len(X_test))
                    idx = rng.choice(len(X_test), n, replace=False)
                    m = benchmark_xai_suite(
                        model=model, explainer_wrapper=expl,
                        X_eval=X_test[idx], y_eval=y_test[idx],
                        feature_names=feature_names, background_means=bg_means,
                        num_samples=n,
                        reference_explainer=shap_ref if ename != "SHAP" else None,
                        attack=attack, attack_feature=attack_feature,
                        stab_perturbations=args.stab_perturbations,
                        attack_trials=args.attack_trials,
                    )
                    per_seed.append(m)
                agg = aggregate(per_seed)
            except Exception as e:
                print(f"  [FAIL] {mname}/{ename}: {e} -- recording sentinel, will not retry")
                agg = {k: {"mean": -1.0, "ci95": 0.0, "std": 0.0, "n_seeds": 0,
                           "per_seed": [], "error": str(e)} for k in METRIC_KEYS}
            results[mname][ename] = agg
            # ---- SAVE AFTER EVERY CELL (crash/shutdown safe) ----
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"  [ok {time.time()-t0:5.0f}s] {mname:13s}/{ename:28s} "
                  f"stab={agg['stability_mean']['mean']:.3f}+/-{agg['stability_mean']['ci95']:.3f} "
                  f"del={agg['deletion_auc']['mean']:.3f} dfr={agg['feasibility']['mean']:.3f} "
                  f"ira={agg['rank_agreement']['mean']:.3f}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nsl", "cic"])
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 7, 123, 2024])
    ap.add_argument("--stab-perturbations", type=int, default=15,
                    help="perturbations per sample for stability (lower = faster)")
    ap.add_argument("--attack-trials", type=int, default=5,
                    help="attack trials per sample (lower = faster)")
    ap.add_argument("--skip-shap-deep", action="store_true",
                    help="skip the slow SHAP-on-LSTM/GCN cells (keeps SHAP on RF)")
    ap.add_argument("--fast", action="store_true",
                    help="preset: samples=100, seeds=42 1 7, stab=8, trials=3, skip-shap-deep")
    ap.add_argument("--fresh", action="store_true", help="ignore existing results and recompute")
    ap.add_argument("--ckpt", default="checkpoints", help="dir to LOAD trained models from")
    ap.add_argument("--out", default="checkpoints", help="dir to WRITE results to")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    if args.fast:
        args.samples = min(args.samples, 100)
        args.seeds = [42, 1, 7]
        args.stab_perturbations = 8
        args.attack_trials = 3
        args.skip_shap_deep = True
        print("[fast] samples=100 seeds=[42,1,7] stab=8 trials=3 skip-shap-deep=on")

    os.makedirs(args.out, exist_ok=True)
    _keep_awake(True)          # keep the machine awake for the duration
    import atexit; atexit.register(lambda: _keep_awake(False))
    for ds in args.datasets:
        if ds == "nsl":
            data = load_and_preprocess_data(args.data); nc = 5
        elif ds == "cic":
            data = load_and_preprocess_cicids2017(args.data); nc = 2
        else:
            print(f"[skip] unknown dataset {ds}"); continue
        t0 = time.time()
        run_dataset(ds, data, nc, args)
        print(f"  {ds} done in {time.time()-t0:.1f}s -> {args.out}/evaluation_multiseed_{ds}.json")
    print("BENCHMARK COMPLETE")


if __name__ == "__main__":
    main()
