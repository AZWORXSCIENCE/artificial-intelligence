# Scientific Evidence and Provenance Record: Supervised Learning

- **Concept ID:** `artificial-intelligence.fundamentals.supervised-learning`
- **Version:** `0.1.0`
- **Validation Level:** `L0`
- **License:** `NOASSERTION`
- **Access / Generation Date:** `2026-12-17`

## 1. Research Methodology and Source Provenance

All derivations, algorithms, and educational examples were written in original language from verified primary papers and authoritative textbooks accessed and checked on `2026-12-17`.

## 2. Claim-to-Reference Mapping

| Major Scientific Claim | Supporting Key(s) | Verified Locator | Assumptions / Scope |
| --- | --- | --- | --- |
| Supervised learning formulation, regression vs. classification, parametric vs. nonparametric | `hastie2009esl`, `murphy2022pml`, `shalevshwartz2014uml` | Hastie et al. Ch. 2 (Sec. 2.2–2.3, from p. 9); Murphy Sec. 1.2 (pp. 1–13) | Labeled observations from unknown joint distribution. |
| Ordinary least squares normal equations, rank condition, Gauss–Markov context | `hastie2009esl`, `bishop2006prml`, `ma2026cs229`, `murphy2022pml` | Hastie et al. Sec. 3.2 (pp. 44–56); Bishop Ch. 3 (p. 137), Sec. 3.1; Ma & Ng Sec. 1.2; Murphy Sec. 11.2 (pp. 365–374) | Full column rank $\operatorname{rank}(\mathbf{X}) = p$. |
| Logistic regression, sigmoid, log-odds linearity, complete separation divergence | `cox1958binary`, `bishop2006prml`, `hastie2009esl`, `murphy2022pml`, `shalevshwartz2014uml` | Cox pp. 215–232; Bishop Sec. 4.3.2 (p. 205); Hastie et al. Sec. 4.4 (p. 119); Murphy Sec. 10.2 (pp. 333–343); Shalev-Shwartz Sec. 9.3 (p. 126) | Binary Bernoulli targets; finite unregularized MLE requires overlapping classes. |
| Nearest-neighbor classification and asymptotic $2R^*$ Bayes error bound | `cover1967nn`, `hastie2009esl` | Cover & Hart pp. 21–27; Hastie et al. Sec. 2.3.2 (p. 14), Sec. 2.5 (p. 22), Ch. 13 | Metric space with posterior continuity; curse of dimensionality in high $d$. |
| Distinction between statistical explanatory estimation and out-of-sample prediction | `shmueli2010explain`, `geman1992biasvariance` | Shmueli pp. 289–310; Geman et al. pp. 1–58 | Explanatory unbiasedness vs. predictive MSE minimization. |

## 3. Mathematical and Computational Verification

- **Independent Expected-Value Reasoning:** Simple OLS (`w0 = 1/2, w1 = 11/5, MSE = 9/20, R^2 = 121/130`), multivariate OLS (`beta = [3/2, 2, -3]`), 1-step logistic GD (`w = 0.5, b = 0, loss = ln(1 + e^-0.5)`), and Indonesian exercise OLS (`w0 = 2/3, w1 = 3/2`) were independently verified using `fractions.Fraction` and `sympy` exact linear algebra.
- **Actual Test Execution Status (Pre-Export Sandbox):** In Python 3.11.8, `examples.py` passed AST, compile, stdlib-only audit (`__future__`, `math`, `typing`), and zero-side-effect import checks. All **12/12** cases in `test_cases.json` passed within `1e-12`. `concept.json` passed Core Schema `1.2.0` (`Draft202012Validator`).
- **Post-Serialization / Repository CI Status:** `NOT RUN` on committed repository files.

## 4. Verified Findings vs. Proposed Explanations vs. Outstanding Uncertainties

- **Verified Findings:** Exact closed-form normal-equation derivations, logistic gradient formula, all 9 bibliographic records, and 12/12 pre-export test results.
- **Proposed Explanations:** Pedagogical analogies (ruler over nails, dimmer switch, neighborhood voting in `learn.id.md`) and small synthetic datasets are original educational constructions.
- **Known Numerical Limitations and Unresolved Questions:** Explicitly forming $\mathbf{X}^{\top}\mathbf{X}$ squares the condition number $\kappa(\mathbf{X})$; QR or SVD solvers are preferable for ill-conditioned matrices. Gaussian elimination with partial pivoting and `pivot_tol = 1e-12` is used strictly for small educational matrices. Multiclass softmax regression is deferred to `loss-functions` and future modules.

## 5. Governance and Disclosure

- **AI-Generated Research Disclosure:** Drafted and computationally pre-verified via AI research pipeline for AZWORXSCIENCE Mission 08.
- **Pending Independent Human Scientific Review:** Deferred (`L0`).
- **Pending Formal Rights Clearance:** Deferred (`NOASSERTION`).
