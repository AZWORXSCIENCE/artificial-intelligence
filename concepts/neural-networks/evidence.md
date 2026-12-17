# Scientific Evidence and Provenance Record: Neural Networks

- **Concept ID:** `artificial-intelligence.fundamentals.neural-networks`
- **Version:** `0.1.0`
- **Validation Level:** `L0`
- **License:** `NOASSERTION`
- **Access / Generation Date:** `2026-12-17`

## 1. Research Methodology and Source Provenance

Synthesized in original prose from landmark primary papers (McCulloch & Pitts, Rosenblatt, Minsky & Papert, Rumelhart et al., Cybenko, Hornik et al., Bengio et al., Glorot et al., Lillicrap et al.) and authoritative textbooks verified on `2026-12-17`.

## 2. Claim-to-Reference Mapping

| Major Scientific Claim | Supporting Key(s) | Verified Locator | Assumptions / Scope |
| --- | --- | --- | --- |
| Mathematical threshold neuron and single-layer perceptron | `mcculloch1943logical`, `rosenblatt1958perceptron`, `minsky1969perceptrons` | McCulloch & Pitts pp. 115–133; Rosenblatt pp. 386–408; Minsky & Papert Ch. 3 (parity/XOR) | Linear threshold units cannot separate non-linearly separable patterns like XOR. |
| Feedforward MLPs, XOR ReLU solution, backpropagation via chain rule | `rumelhart1986backprop`, `bishop2006prml`, `goodfellow2016dl`, `murphy2022pml`, `mitchell1997ml`, `ma2026cs229` | Rumelhart et al. pp. 533–536; Bishop Sec. 5.1 & 5.3 (pp. 227, 241); Goodfellow et al. Sec. 6.1 & 6.5 (pp. 167, 200); Murphy Sec. 13.2–13.3 (pp. 420–439); Mitchell Ch. 4; Ma & Ng Sec. 7.4 | Smooth or subdifferentiable activations on acyclic graphs. |
| ReLU sparsity and non-saturating positive regime | `glorot2011relu`, `goodfellow2016dl` | Glorot et al. pp. 315–323; Goodfellow et al. Sec. 6.3 (p. 187) | Subgradient convention needed at $z = 0$. |
| Vanishing and exploding gradient scaling across depth | `bengio1994longterm`, `murphy2022pml` | Bengio et al. pp. 157–166; Murphy Sec. 13.4.2 (p. 441) | Repeated Jacobian multiplication across layers/time. |
| Universal approximation theorems and existential limitations | `cybenko1989approximation`, `hornik1989universal`, `goodfellow2016dl` | Cybenko pp. 303–314; Hornik et al. pp. 359–366; Goodfellow et al. Sec. 6.4 (p. 193) | Compact domain $[0, 1]^d$; no guarantee on width, optimization, or generalization. |
| Regularization and biological plausibility limitations | `hastie2009esl`, `murphy2022pml`, `rumelhart1986backprop`, `lillicrap2020brain` | Hastie et al. Ch. 11; Murphy Sec. 13.2.7 (p. 429) & 13.5 (p. 448); Lillicrap et al. pp. 335–346 | Artificial neurons omit biological spiking, dendritic integration, and local plasticity constraints. |

## 3. Mathematical and Computational Verification

- **Independent Expected-Value Reasoning:** Exact rational backpropagation on the 2–2–1 ReLU MLP (`y_hat = 3`, `loss = 2`, `y_hat_new = 939/200 = 4.695`, `loss_new = 3721/80000 = 0.0465125`) and the Indonesian exercises (`sigma(ln 3) = 3/4`, `sigma'(ln 3) = 3/16`) were verified independently via `fractions.Fraction`.
- **Actual Test Execution Status (Pre-Export Sandbox):** In Python 3.11.8, `examples.py` passed AST, compile, stdlib-only audit (`__future__`, `math`, `typing`), and zero-side-effect import tests. All **12/12** cases in `test_cases.json` passed, with central finite-difference gradient check `NN_M01` achieving max absolute error `2.460e-11` (`< 1e-8`). `concept.json` passed Core Schema `1.2.0` (`Draft202012Validator`).
- **Post-Serialization / Repository CI Status:** `NOT RUN` on committed repository files.

## 4. Verified Findings vs. Proposed Explanations vs. Outstanding Uncertainties

- **Verified Findings:** All 15 bibliographic records, linear-collapse and chain-rule derivations, and 12/12 pre-export test passes including finite-difference verification.
- **Proposed Explanations:** Factory assembly-line analogy (`learn.id.md`) and 2–2–1 exact rational update example are original instructional constructions.
- **Known Numerical Limitations and Unresolved Questions:** Central finite-difference verification (`finite_difference_grad_check_2_2_1`) is invalid directly across the ReLU kink $z = 0$ where left and right derivatives differ. Networks are restricted to tiny 2–2–1 CPU stdlib examples without batching, convolutions, or attention; biologically plausible credit assignment in cortical circuits remains an active neuroscience research area (`lillicrap2020brain`).

## 5. Governance and Disclosure

- **AI-Generated Research Disclosure:** Drafted and computationally pre-checked for AZWORXSCIENCE Mission 08.
- **Pending Independent Human Scientific Review:** Deferred (`L0`).
- **Pending Formal Rights Clearance:** Deferred (`NOASSERTION`).
