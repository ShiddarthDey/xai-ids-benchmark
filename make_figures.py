"""
make_figures.py — Generate all paper figures & tables from cached evaluation_results_*.json
Avoids re-running the (slow) benchmark; uses the verified results on disk.
"""
import os, sys, json, warnings
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
warnings.filterwarnings('ignore')
plt.rcParams.update({'font.size': 10, 'figure.dpi': 120})

CKPT = 'checkpoints'
FIG  = 'figures'
os.makedirs(FIG, exist_ok=True)

# Map JSON model keys -> display names
MODEL_DISP = {'rf': 'RF', 'lstm': 'LSTM', 'gcn_service': 'GCN-Service', 'gcn_temporal': 'GCN-Temporal'}
# Map JSON explainer keys -> short display names
EXP_DISP = {
    'SHAP': 'SHAP',
    'Standard LIME': 'Std LIME',
    'Robust LIME (Covariance)': 'LIME-Cov',
    'Robust LIME (Covariance-DCA)': 'LIME-Cov-DCA',
    'Robust LIME (KNN)': 'LIME-KNN',
    'Robust LIME (KNN-DCA)': 'LIME-KNN-DCA',
    'Integrated Gradients': 'Integ. Grad.',
}
DS = {'nsl': 'NSL-KDD', 'cic': 'CICIDS2017'}

def load(tag):
    """Load and remap one dataset's results into {ModelDisp: {ExpDisp: metrics}}."""
    with open(os.path.join(CKPT, f'evaluation_results_{tag}.json')) as f:
        raw = json.load(f)
    out = {}
    for mk, exps in raw.items():
        md = MODEL_DISP.get(mk, mk)
        out[md] = {EXP_DISP.get(ek, ek): m for ek, m in exps.items()}
    return out

all_bench = {DS[t]: load(t) for t in ['nsl', 'cic']}

# ---------------------------------------------------------------------------
# TABLES (printed to stdout + saved to tables.txt)
# ---------------------------------------------------------------------------
import io
buf = io.StringIO()
def out(*a):
    line = ' '.join(str(x) for x in a)
    print(line); buf.write(line + '\n')

def table(bench, key, fmt='{:.4f}', undefined_neg=True):
    models = list(bench.keys())
    exps   = []
    for m in models:
        for e in bench[m]:
            if e not in exps: exps.append(e)
    w = max(len(e) for e in exps) + 2
    hdr = ' ' * w + ''.join(f'{m:>14}' for m in models)
    out(hdr)
    for e in exps:
        row = f'{e:<{w}}'
        for m in models:
            v = bench[m].get(e, {}).get(key, None)
            if v is None:
                row += f'{"-":>14}'
            elif undefined_neg and v < -0.999:
                row += f'{"N/A":>14}'
            else:
                row += f'{fmt.format(v):>14}'
        out(row)

for ds_name, bench in all_bench.items():
    out(f'\n=== Table 2a — Deletion AUC ({ds_name}) ==='); table(bench, 'deletion_auc')
    out(f'\n=== Table 2b — Insertion AUC ({ds_name}) ==='); table(bench, 'insertion_auc')

for ds_name, bench in all_bench.items():
    out(f'\n=== Table 3 — Lipschitz Stability mean (ρ) ({ds_name}) ==='); table(bench, 'stability_mean')

# Table 4 — DFR headline contribution: naive vs DCA
out('\n=== Table 4 — Domain Feasibility Rate (DFR): naive LIME vs DCA ===')
for ds_name, bench in all_bench.items():
    out(f'\n  {ds_name}:')
    for m in bench:
        cov     = bench[m].get('LIME-Cov', {}).get('feasibility')
        cov_dca = bench[m].get('LIME-Cov-DCA', {}).get('feasibility')
        knn     = bench[m].get('LIME-KNN', {}).get('feasibility')
        knn_dca = bench[m].get('LIME-KNN-DCA', {}).get('feasibility')
        def fmt(v): return 'N/A' if v is None or v < 0 else f'{v:.3f}'
        out(f'    {m:<14} Cov={fmt(cov)} -> Cov-DCA={fmt(cov_dca)}   KNN={fmt(knn)} -> KNN-DCA={fmt(knn_dca)}')

for ds_name, bench in all_bench.items():
    out(f'\n=== Table 5 — Inter-Explainer Rank Agreement vs SHAP (Spearman ρ) ({ds_name}) ===')
    table(bench, 'rank_agreement')

for ds_name, bench in all_bench.items():
    out(f'\n=== Table 6 — Adversarial Bypass & Suppression ({ds_name}) ===')
    out(f'{"Explainer":<16}{"bypass":>10}{"suppress":>10}{"pred-pres":>11}')
    for m in bench:
        out(f'  -- {m} --')
        for e, mm in bench[m].items():
            byp = mm.get('bypass_rate', 0)
            sup = mm.get('suppression_rate', -1)
            ppr = mm.get('pred_preservation_rate', -1)
            sup_s = 'N/A' if sup < 0 else f'{sup:.3f}'
            ppr_s = 'N/A' if ppr < 0 else f'{ppr:.3f}'
            out(f'  {e:<14}{byp:>10.3f}{sup_s:>10}{ppr_s:>11}')

with open(os.path.join(FIG, 'tables.txt'), 'w', encoding='utf-8') as f:
    f.write(buf.getvalue())

# ---------------------------------------------------------------------------
# FIGURE 2 — Stability vs Fidelity scatter
# ---------------------------------------------------------------------------
markers = {'RF': 'o', 'LSTM': 's', 'GCN-Service': '^', 'GCN-Temporal': 'D'}
c_map   = {'SHAP': '#3498db', 'Std LIME': '#e74c3c', 'LIME-Cov': '#e67e22',
           'LIME-Cov-DCA': '#27ae60', 'LIME-KNN': '#9b59b6', 'LIME-KNN-DCA': '#1abc9c',
           'Integ. Grad.': '#f39c12'}

fig, axes = plt.subplots(1, len(all_bench), figsize=(5 * len(all_bench), 4), squeeze=False)
for ax, (ds_name, bench) in zip(axes[0], all_bench.items()):
    for mname, exps in bench.items():
        for ename, m in exps.items():
            s, d = m['stability_mean'], m['deletion_auc']
            if s > 0 and d > 0:
                ax.errorbar(s, d, xerr=m['stability_std'],
                            fmt=markers.get(mname, 'x'),
                            color=c_map.get(ename, 'gray'),
                            markersize=7, alpha=0.85, elinewidth=1, capsize=2)
    ax.set_xlabel('Lipschitz Stability (mean ρ)')
    ax.set_ylabel('Deletion AUC')
    ax.set_title(ds_name, fontsize=11, fontweight='bold')
    ax.set_xlim(-0.05, 1.1); ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)

leg1 = [Line2D([0],[0], marker=v, color='gray', ms=8, ls='None', label=k) for k, v in markers.items()]
leg2 = [Patch(facecolor=v, label=k) for k, v in c_map.items()]
fig.legend(handles=leg1+leg2, loc='lower center', ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.14))
fig.suptitle('Figure 2 — Stability–Fidelity Trade-off (error bars = ±1σ)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig2_stability_vs_fidelity.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(FIG, 'fig2_stability_vs_fidelity.png'), bbox_inches='tight', dpi=150)
plt.close()
print('Saved -> figures/fig2_stability_vs_fidelity.pdf/.png')

# ---------------------------------------------------------------------------
# FIGURE 3 — DFR comparison bar chart (naive vs DCA)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(all_bench), figsize=(6*len(all_bench), 4), squeeze=False)
for ax, (ds_name, bench) in zip(axes[0], all_bench.items()):
    models = list(bench.keys())
    x = np.arange(len(models))
    width = 0.2
    series = [('LIME-Cov','#e67e22'),('LIME-Cov-DCA','#27ae60'),
              ('LIME-KNN','#9b59b6'),('LIME-KNN-DCA','#1abc9c')]
    for i,(name,color) in enumerate(series):
        vals = [max(0, bench[m].get(name,{}).get('feasibility',0)) for m in models]
        ax.bar(x + (i-1.5)*width, vals, width, label=name, color=color, edgecolor='black', linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=8, rotation=15)
    ax.set_ylabel('Domain Feasibility Rate'); ax.set_ylim(0,1.1)
    ax.set_title(ds_name, fontsize=11, fontweight='bold'); ax.grid(True, axis='y', alpha=0.3)
    ax.legend(fontsize=7)
fig.suptitle('Figure 3 — DFR: DCA Restores One-Hot Feasibility', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig3_dfr_comparison.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(FIG, 'fig3_dfr_comparison.png'), bbox_inches='tight', dpi=150)
plt.close()
print('Saved -> figures/fig3_dfr_comparison.pdf/.png')

# ---------------------------------------------------------------------------
# FIGURE 4 — IRA heatmap (explainers x models, per dataset)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, len(all_bench), figsize=(6*len(all_bench), 4.5), squeeze=False)
for ax, (ds_name, bench) in zip(axes[0], all_bench.items()):
    models = list(bench.keys())
    exps = [e for e in EXP_DISP.values() if any(e in bench[m] for m in models) and e != 'SHAP']
    mat = np.full((len(exps), len(models)), np.nan)
    for j,m in enumerate(models):
        for i,e in enumerate(exps):
            v = bench[m].get(e,{}).get('rank_agreement')
            if v is not None and v > -0.999: mat[i,j] = v
    im = ax.imshow(mat, cmap='RdYlGn', vmin=-1, vmax=1, aspect='auto')
    ax.set_xticks(range(len(models))); ax.set_xticklabels(models, fontsize=8, rotation=20)
    ax.set_yticks(range(len(exps))); ax.set_yticklabels(exps, fontsize=8)
    for i in range(len(exps)):
        for j in range(len(models)):
            if not np.isnan(mat[i,j]):
                ax.text(j,i,f'{mat[i,j]:.2f}', ha='center', va='center', fontsize=7)
    ax.set_title(ds_name, fontsize=11, fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.suptitle('Figure 4 — Inter-Explainer Rank Agreement vs SHAP (Spearman ρ)', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig4_ira_heatmap.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(FIG, 'fig4_ira_heatmap.png'), bbox_inches='tight', dpi=150)
plt.close()
print('Saved -> figures/fig4_ira_heatmap.pdf/.png')

# ---------------------------------------------------------------------------
# FIGURE 5 — Per-attack-class feature importance (NSL-KDD RF)
# ---------------------------------------------------------------------------
REPORTS = os.path.join(CKPT, 'reports')
classes = ['normal','dos','probe','r2l','u2r']
fig, axes = plt.subplots(1, len(classes), figsize=(16,5))
for ax, cls in zip(axes, classes):
    # try _nsl suffix first, then bare
    cand = [f'rf_{cls}_nsl.json', f'rf_{cls}.json']
    fpath = next((os.path.join(REPORTS,c) for c in cand if os.path.exists(os.path.join(REPORTS,c))), None)
    if fpath is None:
        ax.text(0.5,0.5,'missing', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(cls.upper(), fontsize=10); continue
    with open(fpath) as f: data = json.load(f)[:10]
    feats = [d['feature'][:18] for d in data][::-1]
    imps  = [d['importance'] for d in data][::-1]
    ax.barh(feats, imps, color='steelblue', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Mean |SHAP|', fontsize=8)
    ax.set_title(cls.upper(), fontsize=10, fontweight='bold')
    ax.tick_params(axis='y', labelsize=7)
fig.suptitle('Figure 5 — Global Feature Importance by Attack Class (NSL-KDD, RF)', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIG, 'fig5_nsl_rf_feature_importance.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(FIG, 'fig5_nsl_rf_feature_importance.png'), bbox_inches='tight', dpi=150)
plt.close()
print('Saved -> figures/fig5_nsl_rf_feature_importance.pdf/.png')

print('\nDONE — all figures and tables generated.')
