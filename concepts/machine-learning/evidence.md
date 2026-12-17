# Scientific Evidence and Provenance Record: Machine Learning

- **Concept ID:** `artificial-intelligence.fundamentals.machine-learning`
- **Version:** `0.1.0`
- **Validation Level:** `L0`
- **License:** `NOASSERTION`
- **Access / Generation Date:** `2026-12-17`

## 1. Research Methodology and Source Provenance

All definitions, mathematical formulations, and pedagogical examples were authored in original prose from verified primary papers, peer-reviewed textbooks, and official university educational publications. Bibliographic identifiers (DOIs, ISBNs, volume/issue/page numbers, and section locators) were checked against publisher catalogs, table-of-contents records, and primary PDFs on `2026-12-17`. No copyrighted text, figures, or external code were copied.

## 2. Claim-to-Reference Mapping

| Major Scientific Claim | Supporting Key(s) | Verified Locator | Assumptions / Scope |
| --- | --- | --- | --- |
| AI framed via rational agents vs. ML and DL scopes | `russell2020aima`, `goodfellow2016dl` | Russell & Norvig Ch. 1; Goodfellow et al. Ch. 1 (p. 1) & Ch. 5 (p. 96) | Conceptual taxonomy of fields. |
| Formal definition of ML via tasks $T$, performance $P$, experience $E$; early checkers learning | `mitchell1997ml`, `samuel1959checkers` | Mitchell Sec. 1.1; Samuel Vol. 3(3), pp. 210–229 | Operational task-performance definition. |
| Supervised, unsupervised, and reinforcement learning paradigms | `bishop2006prml`, `hastie2009esl`, `murphy2022pml`, `sutton2018rl` | Bishop Ch. 1 (p. 1); Hastie et al. Ch. 1–2 (p. 9); Murphy Sec. 1.1–1.3; Sutton & Barto Ch. 1 (Sec. 1.1–1.4) | High-level paradigm separation. |
| Hypothesis space, ERM, inductive bias, excess risk decomposition | `vapnik1999slt`, `shalevshwartz2014uml`, `mitchell1997ml` | Vapnik pp. 988–999; Shalev-Shwartz & Ben-David Sec. 2.2–2.3 (pp. 35–36), Ch. 5 (p. 60); Mitchell Ch. 2 | Assumes i.i.d. sampling from stationary $P(\mathbf{x}, y)$. |
| No Free Lunch theorem (no assumption-free universal learner) | `wolpert1996nfl`, `shalevshwartz2014uml`, `murphy2022pml` | Wolpert pp. 1341–1390; Shalev-Shwartz Sec. 5.1 (p. 61); Murphy Sec. 1.2.4 (p. 13) | Uniform averaging over target functions; off-training-set error. |
| Squared-error bias–variance–noise decomposition and double-descent caveat | `geman1992biasvariance`, `hastie2009esl`, `bishop2006prml`, `ma2026cs229` | Geman et al. pp. 1–58; Hastie et al. Sec. 7.3 (p. 223); Bishop Sec. 3.2 (p. 147); Ma & Ng Sec. 8.1–8.2 | Additive zero-mean independent noise under squared loss. |
| Data provenance, model reporting, reproducibility, and responsible AI pedagogy | `gebru2021datasheets`, `mitchell2019modelcards`, `pineau2021reproducibility`, `mitocw2020ml` | Gebru et al. pp. 86–92; Mitchell et al. pp. 220–229; Pineau et al. pp. 1–20; MIT 6.036/SERC | Governance and scientific reporting standards. |

## 3. Mathematical and Computational Verification

- **Independent Expected-Value Reasoning:** All expected outputs in `test_cases.json` and exercises in `learn.id.md` were derived analytically via exact rational arithmetic (`fractions.Fraction`): squared empirical risk = `1/4`, bias–variance sum = `1/4 + 5/4 + 1/4 = 7/4`, non-separable 1D stump minimum 0–1 risk = `1/3`, and Indonesian exercises = `1.0` and `3.5`.
- **Actual Test Execution Status (Pre-Export Sandbox):** Executed in Python 3.11.8 (`jsonschema` 4.17.3). `examples.py` passed AST parse, compile, stdlib-only audit (`__future__`, `math`, `random`, `typing`), and zero-side-effect import tests. All **12/12** cases in `test_cases.json` passed within `1e-12`. `concept.json` passed Core Schema `1.2.0` (`Draft202012Validator`).
- **Post-Serialization / Repository CI Status:** `NOT RUN` on committed repository files; CI re-verification required upon integration.

## 4. Verified Findings vs. Proposed Explanations vs. Outstanding Uncertainties

- **Verified Findings:** Bibliographic metadata for all 17 sources, algebraic bias–variance identity under stated assumptions, and pre-export pass of all 12 computational test cases.
- **Proposed Explanations:** Pedagogical analogies (20-problem math exam in `learn.id.md`) and 1D decision-stump educational examples are original instructional constructions designed to illustrate ERM and restriction bias.
- **Known Numerical Limitations and Unresolved Questions:** `deterministic_train_test_split` relies on Python's Mersenne Twister (`random.Random(seed).shuffle`), deterministic across Python 3.x but not portable across different RNG implementations; theoretical mechanisms of overparameterized double descent remain an active research topic outside beginner scope.

## 5. Governance and Disclosure

- **AI-Generated Research Disclosure:** Drafted and computationally pre-checked using an AI research workflow under AZWORXSCIENCE Mission 08 instructions.
- **Pending Independent Human Scientific Review:** Deferred; validation level remains `L0`.
- **Pending Formal Rights Clearance:** Deferred; license remains `NOASSERTION`, and third-party rights remain with original copyright holders.
