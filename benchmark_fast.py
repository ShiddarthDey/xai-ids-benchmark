"""
benchmark_fast.py — Fast single-pass evaluation with per-sample 95% CIs.

Why this is faster AND more rigorous than the 5-seed design
-----------------------------------------------------------
The IDS models are fixed checkpoints, so the real variance is across evaluation
*samples*, not random seeds. We therefore run ONE pass and compute each metric's
95% CI directly from the per-sample spread (Student-t, df = n-1). One pass with
n=200 gives df=199 -- far tighter than 5 seeds (df=4) -- at ~1/5 the cost.

We further exploit that the expensive metrics don't need all 200 samples:
  * fidelity / latency / IRA : cheap  -> use all --n-fidelity samples (default 200)
  * stability / DFR          : medium -> --n-stability samples (default 40)
  * attack (suppression/pres): the 75x-per-sample killer -> --n-attack (default 20)

Output schema is identical to benchmark_multiseed.py (mean/ci95/std leaves), so
make_figures_ci.py consumes it unchanged. RESUMABLE and keep-awake, same as before.

Usage:
  python benchmark_fast.py --datasets nsl cic          # ~40-90 min on a laptop
  python benchmark_fast.py --datasets nsl cic --skip-shap-deep   # drop slow SHAP-deep cells
"""
import os, sys, json, time, argparse, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath("."))
from scipy import stats

from preprocess import load_and_preprocess_data, load_and_preprocess_cicids2017
from models.random_forest import RandomForestIDSModel
from explainers.robust_lime import RobustLIMEExplainerWrapper
from explainers.evaluation import (calculate_fidelity_curves, calculate_lipschitz_stability,
                                   calculate_domain_feasibility, calculate_rank_agreement,
                                   calculate_attack_metrics, _attributions_to_array)
from attacks.adversarial_xai import FeaturePerturbationAttack

HAVE_TORCH = True
try:
    from models.lstm import LSTMIDSModel
    from models.gcn import GCNIDSModel
    from explainers.gradient_explainer import GradientExplainerWrapper
except Exception as e:
    HAVE_TORCH = False; print(f"[info] torch unavailable -> RF-only ({e})")
HAVE_SHAP = True
try:
    from explainers.shap_explainer import SHAPExplainerWrapper
except Exception as e:
    HAVE_SHAP = False; print(f"[info] shap unavailable -> SHAP skipped ({e})")


def _keep_awake(enable=True):
    if sys.platform != "win32": return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if enable else 0))
    except Exception: pass


def _ci(vals):
    """mean, 95% CI half-width, std over a list of per-sample values (drop -1 sentinels)."""
    d = [v for v in vals if v is not None and v > -0.999]
    if not d: return -1.0, 0.0, 0.0, 0
    a = np.array(d, float); mu = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    ci = float(stats.t.ppf(0.975, len(a)-1) * sd/np.sqrt(len(a))) if len(a) > 1 else 0.0
    return round(mu,5), round(ci,5), round(sd,5), len(a)


def _leaf(vals):
    mu, ci, sd, n = _ci(vals)
    return {"mean": mu, "ci95": ci, "std": sd, "n": n}


def _pick_attack_feature(fn):
    for p in ["src_bytes","dst_bytes","count","srv_count","duration","Flow Duration",
              "Total Fwd Packets","dur","sbytes"]:
        if p in fn: return p
    for n in fn:
        if not any(n.startswith(x) for x in ("service_","protocol_type_","flag_","proto_","state_")):
            return n
    return fn[0]


def load_models(ds, d, nc, fn, ckpt):
    models = {}
    rf = RandomForestIDSModel(num_classes=nc); rf.load(os.path.join(ckpt, f"rf_model_{ds}.pkl"))
    models["rf"] = (rf, "rf")
    if HAVE_TORCH:
        try:
            l = LSTMIDSModel(input_dim=d, num_classes=nc); l.load(os.path.join(ckpt, f"lstm_model_{ds}.pth"))
            models["lstm"] = (l, "lstm")
        except Exception as e: print(f"  [skip] lstm ({e})")
        for tag in ["service","temporal"]:
            try:
                g = GCNIDSModel(input_dim=d, feature_names=fn, num_classes=nc, adjacency_heuristic=tag)
                g.load(os.path.join(ckpt, f"gcn_{tag}_model_{ds}.pth")); models[f"gcn_{tag}"] = (g, "gcn")
            except Exception as e: print(f"  [skip] gcn_{tag} ({e})")
    return models


def build_explainers(model, mt, Xtr, Xbg, fn, skip_shap_deep):
    e = {}
    if HAVE_SHAP and not (skip_shap_deep and mt in ("lstm","gcn")):
        e["SHAP"] = SHAPExplainerWrapper(model, Xbg, fn, model_type=mt)
    e["Standard LIME"]                = RobustLIMEExplainerWrapper(Xtr[:100], fn, mode="independent", enforce_constraints=False, model=model)
    e["Robust LIME (Covariance)"]     = RobustLIMEExplainerWrapper(Xtr[:100], fn, mode="covariance",  enforce_constraints=False, model=model)
    e["Robust LIME (Covariance-DCA)"] = RobustLIMEExplainerWrapper(Xtr[:100], fn, mode="covariance",  enforce_constraints=True,  model=model)
    e["Robust LIME (KNN)"]            = RobustLIMEExplainerWrapper(Xtr[:100], fn, mode="knn",         enforce_constraints=False, model=model)
    e["Robust LIME (KNN-DCA)"]        = RobustLIMEExplainerWrapper(Xtr[:100], fn, mode="knn",         enforce_constraints=True,  model=model)
    if HAVE_TORCH and mt in ("lstm","gcn"):
        e["Integrated Gradients"] = GradientExplainerWrapper(model, fn, model_type=mt)
    return e


def eval_cell(model, expl, ename, X, y, fn, bg, ref, attack, atk_feat, args):
    """One pass; returns metric->leaf dict with per-sample CIs."""
    N = len(X)
    nf, nstab, natk = min(args.n_fidelity, N), min(args.n_stability, N), min(args.n_attack, N)
    lat=[]; dele=[]; ins=[]; ira=[]; stab=[]; feas=[]; supp=[]; pres=[]; byp=[]

    # --- cheap pass: fidelity + latency + IRA over nf samples ---
    for i in range(nf):
        x = X[i]; pc = int(np.argmax(model.predict_proba(x.reshape(1,-1))[0]))
        t0 = time.time()
        try: exp = expl.explain(x.reshape(1,-1), target_class=pc)
        except Exception: continue
        lat.append((time.time()-t0)*1000.0)
        try:
            f = calculate_fidelity_curves(model, x, exp, pc, fn, bg, steps=15)
            dele.append(f["deletion_auc"]); ins.append(f["insertion_auc"])
        except Exception: pass
        if ref is not None:
            try:
                re = ref.explain(x.reshape(1,-1), target_class=pc)
                ira.append(calculate_rank_agreement(exp, re, fn, k=10))
            except Exception: pass

    # --- medium pass: stability + DFR over nstab samples ---
    for i in range(nstab):
        x = X[i]; pc = int(np.argmax(model.predict_proba(x.reshape(1,-1))[0]))
        try:
            sm, _ = calculate_lipschitz_stability(model, expl, x, pc, fn,
                                                  noise_std=0.05, num_perturbations=args.stab_perturbations)
            if not np.isnan(sm): stab.append(sm)
        except Exception: pass
        if hasattr(expl, "_generate_perturbations"):
            try:
                perts = expl._generate_perturbations(x.flatten(), num_samples=100)
                feas.append(calculate_domain_feasibility(perts, fn))
            except Exception: pass

    # --- expensive pass: attack over natk samples ---
    if attack is not None and atk_feat is not None:
        for i in range(natk):
            x = X[i]; pc = int(np.argmax(model.predict_proba(x.reshape(1,-1))[0]))
            try:
                a = calculate_attack_metrics(model, attack, expl, x, atk_feat, pc,
                                             num_trials=args.attack_trials, epsilon=0.1)
                supp.append(a["suppression_rate"]); pres.append(a["pred_preservation_rate"])
            except Exception: pass

    return {
        "latency_ms":             _leaf(lat),
        "stability_mean":         _leaf(stab),
        "stability_std":          _leaf([]),      # kept for schema compat
        "deletion_auc":           _leaf(dele),
        "insertion_auc":          _leaf(ins),
        "feasibility":            _leaf(feas),
        "bypass_rate":            _leaf(byp),
        "rank_agreement":         _leaf(ira),
        "suppression_rate":       _leaf(supp),
        "pred_preservation_rate": _leaf(pres),
    }


def run_dataset(ds, data, nc, args):
    Xtr = data["X_train"]; Xte, yte = data["X_test"], data["y_test"]; fn = data["feature_names"]
    bg = np.mean(Xtr[:100], axis=0); Xbg = Xtr[:50]; atk_feat = _pick_attack_feature(fn)
    out_path = os.path.join(args.out, f"evaluation_multiseed_{ds}.json")

    results = {}
    if os.path.exists(out_path) and not args.fresh:
        try:
            results = json.load(open(out_path))
            print(f"[resume] {out_path}: {sum(len(v) for v in results.values())} cells done -> skipping")
        except Exception: results = {}

    models = load_models(ds, Xtr.shape[1], nc, fn, args.ckpt)
    print(f"\n=== {ds.upper()} | models: {list(models)} | "
          f"fid={args.n_fidelity} stab={args.n_stability} atk={args.n_attack} (single-pass CI) ===")

    for mname, (model, mt) in models.items():
        expls = build_explainers(model, mt, Xtr, Xbg, fn, args.skip_shap_deep)
        attack = FeaturePerturbationAttack(model, fn); shap_ref = expls.get("SHAP")
        results.setdefault(mname, {})
        # fixed eval order for reproducibility
        rng = np.random.RandomState(args.seed)
        idx = rng.choice(len(Xte), min(max(args.n_fidelity, 1), len(Xte)), replace=False)
        Xev, yev = Xte[idx], yte[idx]
        for ename, expl in expls.items():
            if ename in results[mname]:
                print(f"  [done] {mname}/{ename}"); continue
            t0 = time.time()
            try:
                cell = eval_cell(model, expl, ename, Xev, yev, fn, bg,
                                 shap_ref if ename != "SHAP" else None, attack, atk_feat, args)
            except Exception as e:
                print(f"  [FAIL] {mname}/{ename}: {e}")
                cell = {k: {"mean": -1.0, "ci95": 0.0, "std": 0.0, "n": 0, "error": str(e)}
                        for k in ["latency_ms","stability_mean","stability_std","deletion_auc",
                                  "insertion_auc","feasibility","bypass_rate","rank_agreement",
                                  "suppression_rate","pred_preservation_rate"]}
            results[mname][ename] = cell
            with open(out_path, "w") as f: json.dump(results, f, indent=2)
            print(f"  [ok {time.time()-t0:5.0f}s] {mname:13s}/{ename:28s} "
                  f"stab={cell['stability_mean']['mean']:.3f}+/-{cell['stability_mean']['ci95']:.3f} "
                  f"del={cell['deletion_auc']['mean']:.3f}+/-{cell['deletion_auc']['ci95']:.3f} "
                  f"dfr={cell['feasibility']['mean']:.3f} ira={cell['rank_agreement']['mean']:.3f}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nsl","cic"])
    ap.add_argument("--n-fidelity", type=int, default=200)
    ap.add_argument("--n-stability", type=int, default=40)
    ap.add_argument("--n-attack", type=int, default=20)
    ap.add_argument("--stab-perturbations", type=int, default=10)
    ap.add_argument("--attack-trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-shap-deep", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    _keep_awake(True); import atexit; atexit.register(lambda: _keep_awake(False))

    for ds in args.datasets:
        if ds == "nsl": data = load_and_preprocess_data(args.data); nc = 5
        elif ds == "cic": data = load_and_preprocess_cicids2017(args.data); nc = 2
        else: print(f"[skip] {ds}"); continue
        t0 = time.time(); run_dataset(ds, data, nc, args)
        print(f"  {ds} done in {time.time()-t0:.1f}s -> {args.out}/evaluation_multiseed_{ds}.json")
    print("BENCHMARK COMPLETE")


if __name__ == "__main__":
    main()
