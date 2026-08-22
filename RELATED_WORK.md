# Related Work and Novelty Positioning — U-XAI-IDS

*Prepared June 2026. This section positions U-XAI-IDS against the most recent
(2024–2026) literature and states precisely which contributions remain defensible
after a current-literature review. Citations are listed at the end and can be
dropped into a BibTeX file.*

## 1. The gap U-XAI-IDS targets

Multiple 2025–2026 systematic reviews independently converge on the same open
problem: there is **no standardized, multi-metric benchmark for explainability in
intrusion detection**. The reviews state that "the lack of standardized
benchmarking protocols, including unified datasets, attack taxonomies, and
evaluation metrics, remains a major obstacle to reproducible and fair comparisons"
[Info-2025; Sensors-2026; ETJ-2025], and explicitly call for "standardized
evaluation metrics for XAI in IDS." One 2025 review even proposes the name
*Unified Explainable IDS Evaluation Framework* (UXIEF) for the trilemma between
detection performance, efficiency, and explanation quality [ETJ-2025].

U-XAI-IDS answers this call by unifying, in one reproducible harness across four
model families (RF, LSTM, GCN-Service, GCN-Temporal) and multiple datasets
(NSL-KDD, CICIDS2017, optionally UNSW-NB15), eight metrics spanning four axes:
fidelity (Deletion/Insertion AUC), stability (Lipschitz mean ± CI), **domain
feasibility (DFR)**, inter-explainer agreement (IRA), and **adversarial robustness**
(attribution suppression, prediction preservation, OOD bypass).

## 2. Closest prior work and how we differ

### 2.1 LIME perturbation design for IDS
Bacevičius et al. [MAKE-2025] is the closest neighbour to our perturbation study.
They replace LIME's default Gaussian sampling with Weibull/Gamma/Beta/Pareto
distributions on CIC-IDS and measure fidelity (R²) and stability (S), concluding
that data-aligned distributions improve fidelity for simpler models.

*Difference.* (i) We sample with **covariance-aware** (correlation-matrix) and
**KNN-manifold** neighbourhoods rather than parametric univariate distributions;
(ii) we introduce **Domain-Constraint-Aware (DCA) post-processing** that repairs
one-hot protocol/service/flag groups so perturbations remain valid network records;
(iii) we quantify this with a new **Domain Feasibility Rate (DFR)** metric. The MAKE
paper does not address categorical-constraint validity at all — its perturbations
can produce infeasible records — which is exactly the gap DCA/DFR closes.

### 2.2 Adversarial attacks on XAI in cybersecurity
Mia & Pritom [TPS-2025] is the most recent adversarial-XAI-in-security paper. It is
a **case study replaying six published attacks** (Slack's Scaffolding-OOD, Makrut,
Biased-Sampling, Data-Poisoning, Black-Box, Output-Shuffling) on simple models
(LR/XGB/MLP) and a small binary Kaggle IDS set, using Spearman rank correlation as
the manipulation metric.

*Difference.* We do not merely replay attacks; we fold robustness into a **standing
benchmark**. We include the canonical Slack et al. Scaffolding-OOD attack
(`ScaffoldingOODAttack`) for comparability **and** a constraint-respecting
`FeaturePerturbationAttack`, and we report attribution-suppression and
prediction-preservation as metrics alongside fidelity/stability/feasibility on deep
and graph models (LSTM, GCN) and multi-class NSL/CICIDS — none of which TPS-2025
covers. Our IRA metric uses the same Spearman statistic, which we cite explicitly.

### 2.3 Explainability of GNN-based NIDS
Galli et al. [CEUR-2026] evaluate five XAI methods on GNN-NIDS, judging explainer
quality by how well highlighted graph components enable *structural/topological*
evasion, and conclude **Integrated Gradients is the most accurate explainer**.

*Relationship.* This work **independently corroborates our headline finding** that
IG is the strongest explainer for graph/GCN IDS (our IG stability is 0.98–0.998 with
the best attack-robustness among gradient methods), which strengthens our results'
external validity. *Difference.* Galli et al. use a single attack-severity axis and
edge-level structural attacks; we evaluate a **multi-metric suite** (fidelity +
stability + feasibility + IRA + feature-attribution robustness) and add a
**temporal-adjacency** GCN variant. We therefore position our GCN results as
*complementary breadth*, not as a claim to first-explain-GCN-IDS.

### 2.4 XAI as an adversarial *defense*
A parallel 2025–2026 thread uses XAI to *defend* IDS: SHAP-fingerprinting to detect
adversarial inputs on IoT IDS [arXiv-2511.06197], SHAP+strategic-sampling threat
detection [arXiv-2602.19087], and knockoff-imputed Shapley values for robustness
[Baniecki-2024]. These *use* explanations to harden detection; U-XAI-IDS instead
*measures how robust the explanations themselves are*. We state this distinction
explicitly to avoid conflation.

### 2.5 Realistic-constraint adversarial examples
A2PM and related realistic-perturbation methods enforce protocol constraints when
generating adversarial **examples** that evade the classifier. Our DCA enforces the
same class of constraints but on **explanation perturbations**, a setting these
works do not consider. To our knowledge no prior work applies one-hot-integrity
repair to XAI perturbation neighbourhoods or proposes a DFR metric for them.

## 3. Defensible novelty after current-literature review

1. **DCA + DFR (primary).** Domain-constraint-aware explanation perturbations and a
   Domain Feasibility Rate metric appear genuinely uncontested in the 2024–2026
   XAI-IDS literature. On NSL-KDD, DCA lifts feasibility from 0.0 → 1.0 while
   improving stability (e.g., GCN-Service Covariance 0.77 → Covariance-DCA 0.94).
2. **Unified multi-metric benchmark** matching the explicit "standardized metrics"
   gap the reviews name, across RF/LSTM/GCN and multiple datasets, with multi-seed
   confidence intervals.
3. **Empirical finding: stability ≠ robustness.** IG is most stable yet remains
   moderately suppressible; KNN-LIME is high-fidelity but its stability is *undefined*
   on confident predictions (a manifold-constraint artifact we report, not hide).
4. **Systematic SHAP–LIME disagreement.** IRA is consistently negative across every
   model/dataset, a concrete argument for why a unified benchmark is needed.

## 4. Threats to novelty we must disclose

The benchmark "unification" framing overlaps conceptually with the proposed UXIEF
name [ETJ-2025]; GCN-explainability and "XAI-is-vulnerable" each have 2025–2026
neighbours [CEUR-2026; TPS-2025]. We therefore lead with DCA/DFR and the multi-metric
integration, cite all neighbours, and avoid first-to-do claims on GCN explanation or
adversarial-XAI existence.

## References

- [MAKE-2025] M. Bacevičius et al., "Comparative Analysis of Perturbation Techniques in LIME for Intrusion Detection Enhancement," *Machine Learning and Knowledge Extraction* 7(1):21, 2025. https://www.mdpi.com/2504-4990/7/1/21
- [TPS-2025] M. Mia and M. M. A. Pritom, "Explainable but Vulnerable: Adversarial Attacks on XAI Explanation in Cybersecurity Applications," *IEEE TPS* 2025. arXiv:2510.03623. https://arxiv.org/abs/2510.03623
- [CEUR-2026] D. Galli, A. Venturi, I. Marasco, M. Marchetti, "Evaluating Explainability of Graph Neural Networks for Network Intrusion Detection with Structural Attacks," CEUR-WS Vol-3962, paper 50. https://ceur-ws.org/Vol-3962/paper50.pdf
- [Slack-2020] D. Slack, S. Hilgard, E. Jia, S. Singh, H. Lakkaraju, "Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods," *AAAI/ACM AIES* 2020.
- [Baniecki-2024] H. Baniecki and P. Biecek, "Adversarial Attacks and Defenses in Explainable Artificial Intelligence: A Survey," *Information Fusion* 107:102303, 2024. https://www.sciencedirect.com/science/article/abs/pii/S1566253524000812
- [arXiv-2511.06197] "Enhancing Adversarial Robustness of IoT Intrusion Detection via SHAP-based Fingerprinting," 2025. https://arxiv.org/abs/2511.06197
- [arXiv-2602.19087] "Detecting Cybersecurity Threats by Integrating Explainable AI with SHAP Interpretability and Strategic Data Sampling," 2026. https://arxiv.org/html/2602.19087v1
- [Info-2025] "Explainable AI-Based Intrusion Detection Systems for Industry 5.0 and Adversarial XAI: A Systematic Review," *Information* 16(12):1036, 2025. https://www.mdpi.com/2078-2489/16/12/1036
- [Sensors-2026] "Performance Analysis of Explainable Deep Learning-Based IDS for IoT Networks: A Systematic Review," *Sensors* 26(2):363, 2026. https://www.mdpi.com/1424-8220/26/2/363
- [ETJ-2025] "Trade-off Between Performance, Efficiency, and Explainability in AI-Based IDS: A Systematic Review (UXIEF)," *Engineering and Technology Journal*, 2025. https://everant.org/index.php/etj/article/view/2875
- [Sundararajan-2017] M. Sundararajan, A. Taly, Q. Yan, "Axiomatic Attribution for Deep Networks (Integrated Gradients)," *ICML* 2017.
- [TE-G-SAGE-2025] "TE-G-SAGE: Explainable Edge-Aware Graph Neural Networks for Network Intrusion Detection," *MDPI* 2025. https://www.mdpi.com/2673-3951/6/4/165
