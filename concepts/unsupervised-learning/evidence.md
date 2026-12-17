# Scientific Evidence and Provenance Record: Unsupervised Learning

- **Concept ID:** `artificial-intelligence.fundamentals.unsupervised-learning`
- **Version:** `0.1.0`
- **Validation Level:** `L0`
- **License:** `NOASSERTION`
- **Access / Generation Date:** `2026-12-17`

## 1. Research Methodology and Source Provenance

Original synthesis grounded in foundational clustering and PCA literature verified via publisher records, DOIs, and official university lecture notes on `2026-12-17`.

## 2. Claim-to-Reference Mapping

| Major Scientific Claim | Supporting Key(s) | Verified Locator | Assumptions / Scope |
| --- | --- | --- | --- |
| Lloyd's alternating least-squares quantization and K-means partitioning | `lloyd1982pcm`, `macqueen1967kmeans`, `bishop2006prml`, `hastie2009esl`, `ma2026cs229` | Lloyd pp. 129–137; MacQueen pp. 281–297; Bishop Sec. 9.1 (p. 424); Hastie et al. Sec. 14.3.6; Ma & Ng Sec. 10 | Euclidean squared-error distortion; finite termination to local stationary partition. |
| Arbitrarily poor K-means local minima vs. $O(\log K)$ seeding via k-means++ | `arthur2007kmeanspp` | Arthur & Vassilvitskii Theorem 1.1, Sec. 2–4 (pp. 1027–1035) | Non-convex WCSS landscape. |
| PCA minimum orthogonal distance (Pearson) and maximum variance (Hotelling) equivalence | `pearson1901pca`, `hotelling1933pca`, `jolliffe2016pca`, `bishop2006prml`, `hastie2009esl`, `ma2026cs229` | Pearson pp. 559–572; Hotelling pp. 417–441; Jolliffe & Cadima Vol. 374, No. 2065, Art. 20150202; Bishop Sec. 12.1 (p. 561); Hastie et al. Sec. 14.5.1; Ma & Ng Sec. 12 | Linear projections of mean-centered real vectors; scale-sensitive. |
| Absence of domain-independent "true" clustering; context-dependent cluster validity | `vonluxburg2012clustering` | von Luxburg et al. pp. 65–79 | Clustering is evaluated relative to end-use, not internal geometry alone. |

## 3. Mathematical and Computational Verification

- **Independent Expected-Value Reasoning:** K-means rectangle optima (`WCSS = 4` vs. local minimum `36`), exact 2D PCA (`S = [[10/3, 8/3], [8/3, 10/3]]`, eigenvalues `6` and `2/3`, `EVR = [0.9, 0.1]`, rank-1 `MSE = 0.5`), and collinear PCA exercise (`eigenvalues = [40/3, 0]`) were independently derived via `sympy` and `fractions.Fraction`.
- **Actual Test Execution Status (Pre-Export Sandbox):** In Python 3.11.8, `examples.py` passed AST, compile, stdlib-only check (`__future__`, `math`, `typing`), and zero-side-effect import checks. All **12/12** cases in `test_cases.json` passed within `1e-12`, including tie-boundary, empty-cluster, duplicate-point, isotropic-tie, zero-variance, and invalid cases. `concept.json` passed Core Schema `1.2.0` (`Draft202012Validator`).
- **Post-Serialization / Repository CI Status:** `NOT RUN` on committed repository files.

## 4. Verified Findings vs. Proposed Explanations vs. Outstanding Uncertainties

- **Verified Findings:** Bibliographic metadata for all 10 sources, centroid optimality and 2D eigendecomposition proofs, and 12/12 pre-export test results.
- **Proposed Explanations:** Pedagogical analogies (fire-station placement and camera projection angle in `learn.id.md`) and 4-point geometric examples are original instructional constructions.
- **Known Numerical Limitations and Unresolved Questions:** `pca_2d` intentionally restricts dimensionality to $d = 2$ for closed-form stdlib exactness; general $d$-dimensional PCA requires iterative SVD/Jacobi solvers. Floating-point thresholds `1e-14 * max(1.0, trace)` and `1e-15` separate isotropic ties and zero-variance clouds under IEEE-754 double precision; coordinates scaled below `1e-150` may underflow squared norms.

## 5. Governance and Disclosure

- **AI-Generated Research Disclosure:** Drafted and computationally pre-checked for AZWORXSCIENCE Mission 08.
- **Pending Independent Human Scientific Review:** Deferred (`L0`).
- **Pending Formal Rights Clearance:** Deferred (`NOASSERTION`).
