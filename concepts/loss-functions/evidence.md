# Scientific Evidence and Provenance Record: Loss Functions

- **Concept ID:** `artificial-intelligence.fundamentals.loss-functions`
- **Version:** `0.1.0`
- **Validation Level:** `L0`
- **License:** `NOASSERTION`
- **Access / Generation Date:** `2026-12-17`

## 1. Research Methodology and Source Provenance

All formulations, derivations, and numerical stability methods were synthesized in original language from verified optimization, statistical learning, and information-theory sources checked on `2026-12-17`.

## 2. Claim-to-Reference Mapping

| Major Scientific Claim | Supporting Key(s) | Verified Locator | Assumptions / Scope |
| --- | --- | --- | --- |
| Loss vs. empirical cost vs. expected risk; distinction between optimization and learning | `vapnik1999slt`, `goodfellow2016dl`, `murphy2022pml` | Vapnik pp. 988–999; Goodfellow et al. Sec. 8.1 (p. 272); Murphy Sec. 4.3 (p. 111) | Empirical loss minimization does not guarantee generalization. |
| MSE vs. MAE outlier sensitivity and Gaussian vs. Laplace statistical assumptions | `bishop2006prml`, `murphy2022pml`, `chai2014rmse` | Bishop Sec. 1.5.5 (p. 46); Murphy Sec. 11.6.1 (p. 396); Chai & Draxler pp. 1247–1250 | Residual convention $r_i = \hat{y}_i - y_i$. |
| Information-theoretic foundations of cross-entropy and KL divergence; natural-log nats | `shannon1948communication`, `kullback1951information`, `bishop2006prml`, `goodfellow2016dl` | Shannon pp. 379–423; Kullback & Leibler pp. 79–86; Bishop Sec. 1.6 (p. 48); Goodfellow et al. Sec. 3.13 (p. 71) | Discrete distributions with strictly positive predicted probabilities. |
| Convexity, subgradients, gradient descent convergence, numerical overflow/log-sum-exp | `boyd2004convex`, `goodfellow2016dl`, `murphy2022pml` | Boyd & Vandenberghe Sec. 3.1 (p. 67), Sec. 9.3 (p. 466); Goodfellow et al. Sec. 4.1–4.3 (pp. 78–90); Murphy Sec. 8.1–8.2 (pp. 269–282) | Constant step size on strongly convex smooth quadratic gives $0 < \eta < 2/a$. |
| $L_2$ ridge shrinkage and $L_1$ lasso sparsity penalties | `hoerl1970ridge`, `tibshirani1996lasso`, `hastie2009esl`, `ma2026cs229` | Hoerl & Kennard pp. 55–67; Tibshirani pp. 267–288; Hastie et al. Sec. 3.4 (pp. 61–73); Ma & Ng Sec. 9.1 | Bias term excluded from norm penalty by convention. |

## 3. Mathematical and Computational Verification

- **Independent Expected-Value Reasoning:** Outlier comparison (`MSE = 25.0`, `MAE = 2.5`), exact cross-entropy values (`-ln(0.8)`, `ln(3)`, `ln(1 + e^-2)`), quadratic GD trajectory `[7, 5, 4, 3.5]`, critical oscillation `[5, 1, 5]`, and Indonesian exercises (`x1 = 2.0` vs. divergent `-3.60, 9.84`) were verified independently by hand and Python exact arithmetic.
- **Actual Test Execution Status (Pre-Export Sandbox):** In Python 3.11.8, `examples.py` passed AST, compile, stdlib-only check (`__future__`, `math`, `typing`), and zero-side-effect import tests. All **12/12** cases in `test_cases.json` passed within `1e-12`. `concept.json` passed Core Schema `1.2.0` (`Draft202012Validator`).
- **Post-Serialization / Repository CI Status:** `NOT RUN` on committed repository files.

## 4. Verified Findings vs. Proposed Explanations vs. Outstanding Uncertainties

- **Verified Findings:** All 12 bibliographic records, logit-BCE and quadratic-GD stability derivations, and 12/12 pre-export test passes.
- **Proposed Explanations:** Foggy-hill descent analogy (`learn.id.md`) and small numerical examples are original pedagogical constructions.
- **Known Numerical Limitations and Unresolved Questions:** Stochastic, mini-batch, momentum, and adaptive-rate optimizers (SGD, Adam) lie outside this introductory module. In `gradient_descent_quadratic_1d`, large diverging step counts can exceed double-precision range (`> 1.8e308`) and are explicitly caught with `OverflowError`.

## 5. Governance and Disclosure

- **AI-Generated Research Disclosure:** Drafted and computationally pre-verified for AZWORXSCIENCE Mission 08.
- **Pending Independent Human Scientific Review:** Deferred (`L0`).
- **Pending Formal Rights Clearance:** Deferred (`NOASSERTION`).
