# U-XAI-IDS

**A benchmark for explainable AI in network intrusion detection: when do explanations survive distribution shift?**

U-XAI-IDS evaluates post-hoc explanation methods (LIME, Integrated Gradients, and variants) for IDS classifiers under controlled distribution shift, using a dedicated **DCA (distribution-controlled adversarial) perturbation** protocol and the **DFR (decision-flip robustness) metric** — asking not "does the explanation look plausible?" but "does it survive when the data moves?"

## Key findings

- **Decision-flip robustness spans the full scale:** DFR ranges from **0.00 (standard LIME — explanations collapse under perturbation) to 1.00 (Cov-DCA / KNN-DCA variants — fully stable)**, across models and datasets.
- **Rank instability is the norm:** explanation importance rankings invert (IRA ρ < 0) in **39 of 40** model × dataset × explainer configurations; the sole exception (0.03±0.05) is statistically indistinguishable from zero.
- **Faithfulness is achievable but not free:** IG-based agreement reaches +0.53 (NSL-KDD, LSTM), +0.65 (CICIDS2017, LSTM), +0.60 (CICIDS2017, GCN-T).
- **IG stability:** 0.998±0.000 across seeds — instability is a property of the explainer, not the training run.

## Models and datasets

| Dataset | RF | LSTM | GCN-S | GCN-T |
|---|---|---|---|---|
| NSL-KDD (test acc) | 0.7437 | 0.7223 | 0.6611 | 0.4516 |
| CICIDS2017 (test acc) | 0.9997 | 0.9950 | 0.9790 | 0.6485 |

CICIDS2017 uses a balanced 7,500/7,500 stratified subset (seed 42). All accuracies are stored in `checkpoints/training_accuracy.json`. GCN-Temporal's weakness on NSL-KDD is acknowledged in the paper's limitations — lightweight detectors are part of the benchmark's honest scope.

## Repository layout

```
paper/main.tex        # Paper source (IEEE format)
data/                 # NSL-KDD train/test + balanced CICIDS2017 subset
checkpoints/          # Trained models + training_accuracy.json
  (incl. adv_wrapper*.pk1 adversarial wrappers)
scripts/              # Training, perturbation (DCA), and evaluation harness
```

## Security note on checkpoints

Checkpoints are Python **pickle** files. Only load them (`pickle`/`torch.load`) from sources you trust — i.e., this repository, cloned from the official URL. Never load `.pkl` files from mirrors or re-uploads.

## Reproducing

1. `pip install -r requirements.txt`
2. Training, perturbation sweeps, and metric computation (DFR, IRA, stability, IG agreement) are driven by the scripts under `scripts/`; every table number in the paper regenerates from the included checkpoints — no retraining required for the headline results.
3. See the paper (§Experimental Setup and Reproducibility) for exact configurations.

## Citation

```bibtex
@misc{uxaiids2026,
  author = {Tusar, Shiddarth Dey},
  title  = {U-XAI-IDS: A Benchmark for Explainable AI in Network Intrusion Detection Under Distribution Shift},
  year   = {2026},
  howpublished = {\url{https://github.com/ShiddarthDey/xai-ids-benchmark}}
}
```

## Contact

Shiddarth Dey Tusar — Charles Sturt University, NSW, Australia — tusardey77@gmail.com
