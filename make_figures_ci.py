"""
make_figures_ci.py — Figures & tables from the multi-seed benchmark
(checkpoints/evaluation_multiseed_<ds>.json), with 95% CI error bars.

Run after benchmark_multiseed.py. Writes PDFs + PNGs + tables_ci.txt to figures/.
"""
import os, json, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

CKPT, FIG = "checkpoints", "figures"
os.makedirs(FIG, exist_ok=True)

MODEL_DISP = {"rf": "RF", "lstm": "LSTM", "gcn_service": "GCN-Service",
              "gcn_temporal": "GCN-Temporal"}
DS = {"nsl": "NSL-KDD", "cic": "CICIDS2017"}


def load(tag):
    path = os.path.join(CKPT, f"evaluation_multiseed_{tag}.json")
    if not os.path.exists(path):
        return None
    raw = json.load(open(path))
    return {MODEL_DISP.get(m, m): exps for m, exps in raw.items()}


def mean(cell, key):
    v = cell.get(key)
    return v["mean"] if isinstance(v, dict) else (v if v is not None else -1.0)


def ci(cell, key):
    v = cell.get(key)
    return v.get("ci95", 0.0) if isinstance(v, dict) else 0.0


all_bench = {DS[t]: load(t) for t in ["nsl", "cic"] if load(t) is not None}
if not all_bench:
    raise SystemExit("No evaluation_multiseed_*.json found. Run benchmark_multiseed.py first.")

# ---------------- Tables (mean +/- ci95) ----------------
buf = io.StringIO()
def out(*a):
    line = " ".join(str(x) for x in a); print(line); buf.write(line + "\n")

def table(bench, key):
    models = list(bench.keys())
    exps = []
    for m in models:
        for e in bench[m]:
            if e not in exps: exps.append(e)
    w = max(len(e) for e in exps) + 2
    out(" " * w + "".join(f"{m:>18}" for m in models))
    for e in exps:
        row = f"{e:<{w}}"
        for m in models:
            if e not in bench[m]:
                row += f"{'-':>18}"; continue
            mu, c = mean(bench[m][e], key), ci(bench[m][e], key)
            row += (f"{'N/A':>18}" if mu < -0.999 else f"{mu:>10.3f}+/-{c:<5.3f}")
        out(row)

for ds, bench in all_bench.items():
    out(f"\n=== Deletion AUC ({ds}) ==="); table(bench, "deletion_auc")
    out(f"\n=== Lipschitz Stability ({ds}) ==="); table(bench, "stability_mean")
    out(f"\n=== Domain Feasibility Rate ({ds}) ==="); table(bench, "feasibility")
    out(f"\n=== IRA vs SHAP ({ds}) ==="); table(bench, "rank_agreement")
open(os.path.join(FIG, "tables_ci.txt"), "w").write(buf.getvalue())

# ---------------- Figure 2: stability vs fidelity, X+Y error bars ----------------
markers = {"RF": "o", "LSTM": "s", "GCN-Service": "^", "GCN-Temporal": "D"}
c_map = {"SHAP": "#3498db", "Standard LIME": "#e74c3c", "Robust LIME (Covariance)": "#e67e22",
         "Robust LIME (Covariance-DCA)": "#27ae60", "Robust LIME (KNN)": "#9b59b6",
         "Robust LIME (KNN-DCA)": "#1abc9c", "Integrated Gradients": "#f39c12"}
fig, axes = plt.subplots(1, len(all_bench), figsize=(5 * len(all_bench), 4), squeeze=False)
for ax, (ds, bench) in zip(axes[0], all_bench.items()):
    for mname, exps in bench.items():
        for ename, cell in exps.items():
            s, d = mean(cell, "stability_mean"), mean(cell, "deletion_auc")
            if s > 0 and d > 0:
                ax.errorbar(s, d, xerr=ci(cell, "stability_mean"), yerr=ci(cell, "deletion_auc"),
                            fmt=markers.get(mname, "x"), color=c_map.get(ename, "gray"),
                            markersize=7, alpha=0.85, elinewidth=1, capsize=2)
    ax.set_xlabel("Lipschitz Stability (mean rho)"); ax.set_ylabel("Deletion AUC")
    ax.set_title(ds, fontweight="bold"); ax.set_xlim(-0.05, 1.1); ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
leg1 = [Line2D([0],[0], marker=v, color="gray", ms=8, ls="None", label=k) for k, v in markers.items()]
leg2 = [Patch(facecolor=v, label=k) for k, v in c_map.items()]
fig.legend(handles=leg1+leg2, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.18))
fig.suptitle("Figure 2 - Stability vs Fidelity (error bars = 95% CI over seeds)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig2_stability_vs_fidelity_ci.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(FIG, "fig2_stability_vs_fidelity_ci.png"), bbox_inches="tight", dpi=150)
plt.close()

# ---------------- Figure 3: DFR bars ----------------
fig, axes = plt.subplots(1, len(all_bench), figsize=(6*len(all_bench), 4), squeeze=False)
series = [("Robust LIME (Covariance)", "#e67e22"), ("Robust LIME (Covariance-DCA)", "#27ae60"),
          ("Robust LIME (KNN)", "#9b59b6"), ("Robust LIME (KNN-DCA)", "#1abc9c")]
for ax, (ds, bench) in zip(axes[0], all_bench.items()):
    models = list(bench.keys()); x = np.arange(len(models)); w = 0.2
    for i, (name, color) in enumerate(series):
        vals = [max(0, mean(bench[m].get(name, {}), "feasibility")) for m in models]
        ax.bar(x + (i-1.5)*w, vals, w, label=name.replace("Robust LIME ", ""), color=color,
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=8, rotation=15)
    ax.set_ylabel("Domain Feasibility Rate"); ax.set_ylim(0, 1.1)
    ax.set_title(ds, fontweight="bold"); ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7)
fig.suptitle("Figure 3 - DFR: DCA Restores One-Hot Feasibility", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig3_dfr_comparison_ci.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(FIG, "fig3_dfr_comparison_ci.png"), bbox_inches="tight", dpi=150)
plt.close()

# ---------------- Figure 4: IRA heatmap ----------------
fig, axes = plt.subplots(1, len(all_bench), figsize=(6*len(all_bench), 4.5), squeeze=False)
for ax, (ds, bench) in zip(axes[0], all_bench.items()):
    models = list(bench.keys())
    exps = [e for e in c_map if any(e in bench[m] for m in models) and e != "SHAP"]
    mat = np.full((len(exps), len(models)), np.nan)
    for j, m in enumerate(models):
        for i, e in enumerate(exps):
            if e in bench[m]:
                v = mean(bench[m][e], "rank_agreement")
                if v > -0.999: mat[i, j] = v
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, fontsize=8, rotation=20)
    ax.set_yticks(range(len(exps)))
    ax.set_yticklabels([e.replace("Robust LIME ", "") for e in exps], fontsize=8)
    for i in range(len(exps)):
        for j in range(len(models)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(ds, fontweight="bold"); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.suptitle("Figure 4 - Inter-Explainer Rank Agreement vs SHAP (Spearman rho)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig4_ira_heatmap_ci.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(FIG, "fig4_ira_heatmap_ci.png"), bbox_inches="tight", dpi=150)
plt.close()

print("Saved figures (fig2/3/4 _ci) and tables_ci.txt to figures/")
