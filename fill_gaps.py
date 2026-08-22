"""
fill_gaps.py — Fill only the missing deep-model cells in evaluation_multiseed_*.json.

Two gaps left by the main run:
  1. CICIDS deep models (LSTM/GCN) skipped SHAP entirely.
  2. Inter-Explainer Rank Agreement (IRA) was not computed for deep-model LIME/IG
     cells (rank_agreement == -1.0).

This script fixes ONLY those, leaving every other (correct) cell untouched:
  * computes any missing SHAP cell on a deep model (full metric suite);
  * for each existing non-SHAP deep cell with rank_agreement == -1, computes IRA
    vs SHAP and patches just that one metric.

Efficiency: the (slow) SHAP explanation for each sample is computed ONCE and
reused across all LIME/IG explainers.

Requires PyTorch (deep models) -> run on the machine that trained the checkpoints.

Usage:
  python fill_gaps.py --datasets nsl cic            # ~10-30 min
  python fill_gaps.py --datasets cic --n-ira 40
"""
import os, sys, json, time, argparse, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath("."))

import benchmark_fast as bf   # reuse load_models / build_explainers / eval_cell / _leaf
from explainers.evaluation import calculate_rank_agreement

DEEP = ["lstm", "gcn_service", "gcn_temporal"]


def fill(ds, args):
    if ds == "nsl":
        from preprocess import load_and_preprocess_data
        data = load_and_preprocess_data(args.data); nc = 5
    else:
        from preprocess import load_and_preprocess_cicids2017
        data = load_and_preprocess_cicids2017(args.data); nc = 2

    Xtr = data["X_train"]; Xte, yte = data["X_test"], data["y_test"]; fn = data["feature_names"]
    bg = np.mean(Xtr[:100], axis=0); Xbg = Xtr[:50]
    atk_feat = bf._pick_attack_feature(fn)
    out_path = os.path.join(args.out, f"evaluation_multiseed_{ds}.json")

    if not os.path.exists(out_path):
        print(f"[skip] {out_path} not found -- run the benchmark first"); return
    results = json.load(open(out_path))

    models = bf.load_models(ds, Xtr.shape[1], nc, fn, args.ckpt)
    rng = np.random.RandomState(args.seed)
    idx = rng.choice(len(Xte), min(args.n_ira, len(Xte)), replace=False)
    Xev, yev = Xte[idx], yte[idx]

    for mname in DEEP:
        if mname not in models:
            print(f"[skip] {ds}/{mname} model not loadable"); continue
        model, mt = models[mname]
        expls = bf.build_explainers(model, mt, Xtr, Xbg, fn, skip_shap_deep=False)
        shap = expls.get("SHAP")
        results.setdefault(mname, {})

        # ---- (1) fill a missing SHAP cell (full metric suite) ----
        if shap is not None and "SHAP" not in results[mname]:
            t0 = time.time()
            attack = bf.FeaturePerturbationAttack(model, fn)
            cell = bf.eval_cell(model, shap, "SHAP", Xev, yev, fn, bg, None, attack, atk_feat, args)
            results[mname]["SHAP"] = cell
            json.dump(results, open(out_path, "w"), indent=2)
            print(f"  [+SHAP  {time.time()-t0:5.0f}s] {ds}/{mname}")

        if shap is None:
            print(f"  [warn] no SHAP available for {ds}/{mname}; cannot compute IRA"); continue

        # ---- (2) cache SHAP explanation per sample (once) ----
        shap_cache = {}
        for i in range(len(Xev)):
            x = Xev[i]; pc = int(np.argmax(model.predict_proba(x.reshape(1, -1))[0]))
            try: shap_cache[i] = (pc, shap.explain(x.reshape(1, -1), target_class=pc))
            except Exception: shap_cache[i] = (pc, None)

        # ---- (3) patch IRA on existing non-SHAP cells ----
        for ename, expl in expls.items():
            if ename == "SHAP" or ename not in results[mname]:
                continue
            cur = results[mname][ename].get("rank_agreement", {})
            if isinstance(cur, dict) and cur.get("mean", -1.0) > -0.999:
                continue                      # already has a real IRA -> leave it
            t0 = time.time(); ra_vals = []
            for i in range(len(Xev)):
                pc, se = shap_cache[i]
                if se is None: continue
                x = Xev[i]
                try:
                    e = expl.explain(x.reshape(1, -1), target_class=pc)
                    ra_vals.append(calculate_rank_agreement(e, se, fn, k=10))
                except Exception:
                    pass
            results[mname][ename]["rank_agreement"] = bf._leaf(ra_vals)
            json.dump(results, open(out_path, "w"), indent=2)
            leaf = results[mname][ename]["rank_agreement"]
            print(f"  [~IRA  {time.time()-t0:5.0f}s] {ds}/{mname}/{ename:26s} "
                  f"= {leaf['mean']:.3f}+/-{leaf['ci95']:.3f} (n={leaf['n']})")

    print(f"  {ds}: gaps filled -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nsl", "cic"])
    ap.add_argument("--n-ira", type=int, default=40, help="samples for IRA / SHAP-fill CI")
    ap.add_argument("--seed", type=int, default=42)
    # eval_cell knobs (used only when a missing SHAP cell must be computed)
    ap.add_argument("--n-fidelity", type=int, default=40)
    ap.add_argument("--n-stability", type=int, default=40)
    ap.add_argument("--n-attack", type=int, default=20)
    ap.add_argument("--stab-perturbations", type=int, default=10)
    ap.add_argument("--attack-trials", type=int, default=3)
    ap.add_argument("--ckpt", default="checkpoints")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    # keep the SHAP-fill pass aligned with the IRA sample budget
    args.n_fidelity = max(args.n_fidelity, args.n_ira)
    bf._keep_awake(True)
    import atexit; atexit.register(lambda: bf._keep_awake(False))
    for ds in args.datasets:
        fill(ds, args)
    print("GAP FILL COMPLETE")


if __name__ == "__main__":
    main()
