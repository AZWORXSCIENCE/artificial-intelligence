# Scientific Evidence and Provenance Record: Model Evaluation

- **Concept ID:** `artificial-intelligence.fundamentals.model-evaluation`
- **Version:** `0.1.0`
- **Validation Level:** `L0`
- **License:** `NOASSERTION`
- **Access / Generation Date:** `2026-12-17`

## 1. Research Methodology and Source Provenance

Original educational material grounded in peer-reviewed evaluation methodology papers (Stone, Kohavi, Kaufman et al., Fawcett, Sokolova & Lapalme, Saito & Rehmsmeier, Kvålseth, Chai & Draxler, Brier, Guo et al., Mitchell et al., Pineau et al.) and canonical ML textbooks verified on `2026-12-17`.

## 2. Claim-to-Reference Mapping

| Major Scientific Claim | Supporting Key(s) | Verified Locator | Assumptions / Scope |
| --- | --- | --- | --- |
| Holdout splits, validation sets, $K$-fold cross-validation bias–variance | `stone1974cv`, `kohavi1995cv`, `hastie2009esl`, `goodfellow2016dl`, `bishop2006prml` | Stone pp. 111–147; Kohavi pp. 1137–1145; Hastie et al. Sec. 7.10 (p. 241); Goodfellow et al. Sec. 5.3 (p. 118); Bishop Sec. 1.3 (p. 32) | Stratified 10-fold CV recommended empirically by Kohavi on tested benchmarks. |
| Formal definition, taxonomy, and prevention of data leakage | `kaufman2012leakage`, `hastie2009esl` | Kaufman et al. pp. 15:1–15:21; Hastie et al. Sec. 7.10.2 | Leakage invalidates out-of-sample risk estimates. |
| Confusion-matrix metrics, invariance properties, tie-aware ROC/AUC, imbalanced PRC caveat | `fawcett2006roc`, `sokolova2009measures`, `saito2015prc`, `murphy2022pml` | Fawcett pp. 861–874; Sokolova & Lapalme pp. 427–437; Saito & Rehmsmeier e0118432; Murphy Sec. 5.1.3–5.1.4 (pp. 167–170) | Undefined zero-denominator cases represented explicitly as `None`. |
| Regression metrics: MAE vs. RMSE properties and negative/undefined $R^2$ caveats | `chai2014rmse`, `kvalseth1985r2`, `murphy2022pml` | Chai & Draxler pp. 1247–1250; Kvålseth pp. 279–285; Murphy Sec. 11.2.4 (p. 374) | $R^2$ undefined when target variance is zero; can be negative on test sets. |
| Brier score, confidence calibration, ECE, finite-sample CI, responsible reporting | `brier1950probability`, `guo2017calibration`, `mitchell1997ml`, `mitchell2019modelcards`, `pineau2021reproducibility` | Brier pp. 1–3; Guo et al. pp. 1321–1330; Mitchell Ch. 5; Mitchell et al. pp. 220–229; Pineau et al. pp. 1–20 | Normal CI asymptotic only; ECE sensitive to bin width on small $n$. |

## 3. Mathematical and Computational Verification

- **Independent Expected-Value Reasoning:** Confusion-matrix metrics (`acc=7/10, prec=3/4, rec=3/5, spec=4/5, f1=2/3`), tie-aware ROC-AUC (`7/8 = 0.875`), regression metrics (`R^2 = 0.7`, negative `R^2 = -13.5`), perfect calibration (`Brier = 0.16, ECE = 0.0`), binomial SE (`sqrt(0.016)`), and Indonesian exercise (`TP=6, FP=2, TN=10, FN=2`) were independently checked by hand and exact rational arithmetic.
- **Actual Test Execution Status (Pre-Export Sandbox):** In Python 3.11.8, `examples.py` passed AST, compile, stdlib-only check (`__future__`, `math`, `random`, `typing`), and zero-side-effect import tests. All **13/13** cases in `test_cases.json` passed within `1e-12`. `concept.json` passed Core Schema `1.2.0` (`Draft202012Validator`).
- **Post-Serialization / Repository CI Status:** `NOT RUN` on committed repository files.

## 4. Verified Findings vs. Proposed Explanations vs. Outstanding Uncertainties

- **Verified Findings:** All 17 bibliographic records, tie-aware ROC-AUC trapezoidal equivalence, MAE–RMSE bounds, and 13/13 pre-export computational tests.
- **Proposed Explanations:** Exam-leakage and weather-forecast calibration analogies (`learn.id.md`) and small synthetic evaluation cases are original instructional examples.
- **Known Numerical Limitations and Unresolved Questions:** Exact Clopper–Pearson or Wilson score binomial intervals outperform asymptotic Wald normal intervals (`accuracy_standard_error`) for small $n$ or $\hat{p} \in \{0, 1\}$. Stratified $K$-fold partitioning and Precision–Recall AUC computation are documented conceptually and recommended for future extensions.

## 5. Governance and Disclosure

- **AI-Generated Research Disclosure:** Drafted and computationally pre-checked for AZWORXSCIENCE Mission 08.
- **Pending Independent Human Scientific Review:** Deferred (`L0`).
- **Pending Formal Rights Clearance:** Deferred (`NOASSERTION`).
