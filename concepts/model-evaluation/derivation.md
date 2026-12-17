# Mathematical Derivations: Model Evaluation

- **Concept ID:** `artificial-intelligence.fundamentals.model-evaluation`
- **Version:** `0.1.0`

## Derivation 1: Equivalence of Trapezoidal ROC Area and Tie-Aware Pairwise Concordance (AUC)

### Starting Equation, Symbols, and Assumptions
Suppose a test sample contains $P \ge 1$ positives ($y_i = 1$) and $N_{\text{neg}} \ge 1$ negatives ($y_j = 0$) with finite real scores $s$. Group observations by distinct sorted score values $v_1 > v_2 > \dots > v_G$, where group $g$ has $p_g$ positives and $n_g$ negatives ($\sum_g p_g = P$, $\sum_g n_g = N_{\text{neg}}$). Let cumulative counts be $P_g = \sum_{r=1}^{g} p_r$ and $N_g = \sum_{r=1}^{g} n_r$ ($P_0 = N_0 = 0$).

### Step-by-Step Derivation
1. At threshold $v_g$, ROC coordinates are $\text{FPR}_g = N_g / N_{\text{neg}}$ and $\text{TPR}_g = P_g / P$, with step width $\Delta \text{FPR}_g = n_g / N_{\text{neg}}$.
2. The trapezoidal area over segment $g - 1 \to g$ is:
   $$A_g = \frac{1}{2}(\text{TPR}_{g-1} + \text{TPR}_g)\,\Delta \text{FPR}_g = \frac{1}{2}\left(\frac{2P_{g-1} + p_g}{P}\right)\frac{n_g}{N_{\text{neg}}} = \frac{P_{g-1} n_g + \frac{1}{2} p_g n_g}{P \cdot N_{\text{neg}}}.$$
3. Here $P_{g-1} n_g$ counts all strictly concordant pairs $(i, j)$ with $s_i > s_j$ and $j$ in group $g$, while $p_g n_g$ counts all tied pairs ($s_i = s_j$) inside group $g$ weighted by 1/2.
4. Summing across $g = 1, \dots, G$ partitions all $P \cdot N_{\text{neg}}$ pairs uniquely.

### Domain Restrictions, Final Result, and Special Cases
Undefined when $P = 0$ or $N_{\text{neg}} = 0$. Final result:
$$\text{AUC} = \sum_{g=1}^{G} A_g = \frac{1}{P \cdot N_{\text{neg}}}\sum_{i: y_i = 1}\sum_{j: y_j = 0}\left(\mathbb{I}(s_i > s_j) + \frac{1}{2}\mathbb{I}(s_i = s_j)\right).$$
When all scores are tied ($G = 1$), $P_0 = 0, p_1 = P, n_1 = N_{\text{neg}} \implies \text{AUC} = 0.5$ [`fawcett2006roc`].

---

## Derivation 2: Inequality $\text{MAE} \le \text{RMSE} \le \sqrt{n}\,\text{MAE}$ and Unboundedness of $R^2$

### Starting Equations, Assumptions, and Derivation
Let absolute errors be $e_i = |y_i - \hat{y}_i| \ge 0$ for $n \ge 1$ finite observations. By Cauchy–Schwarz, $\big(\sum_{i=1}^{n} 1\cdot e_i\big)^2 \le n\sum_{i=1}^{n} e_i^2$; dividing by $n^2$ and taking square roots yields $\text{MAE} \le \text{RMSE}$ (equality iff all $e_i$ are equal). Conversely, $\sum e_i^2 \le (\sum e_i)^2 \implies \text{RMSE} \le \sqrt{n}\,\text{MAE}$ [`chai2014rmse`]. For $R^2 = 1 - \text{SSE}/\text{SST}$ (domain restriction $\text{SST} > 0$), predicting the sample mean gives $\text{SSE} = \text{SST}$ ($R^2 = 0$); any model with $\text{SSE} > \text{SST}$ produces $R^2 < 0$ [`kvalseth1985r2`].

---

## Derivation 3: Binomial Standard Error of Holdout Accuracy

### Starting Model, Final Result, and Limitations
Model indicator correctness outcomes $Z_i = \mathbb{I}(\hat{y}_i = y_i)$ on $n \ge 1$ independent test observations as i.i.d. $\text{Bernoulli}(p)$. The empirical accuracy $\hat{p} = \frac{1}{n}\sum_{i=1}^{n} Z_i$ satisfies $\mathbb{E}[\hat{p}] = p$ and $\operatorname{Var}(\hat{p}) = \frac{1}{n^2}\sum_{i=1}^{n} p(1 - p) = \frac{p(1 - p)}{n}$, yielding plug-in standard error:
$$\widehat{\text{SE}} = \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}.$$
Its $O(n^{-1/2})$ decay quantifies why small test sets carry large uncertainty; asymptotic Wald intervals $\hat{p} \pm 1.96\,\widehat{\text{SE}}$ degenerate at $\hat{p} \in \{0, 1\}$ and are unreliable for small $n$ [`mitchell1997ml`, Ch. 5; `kohavi1995cv`].

### References
`fawcett2006roc`, `sokolova2009measures`, `chai2014rmse`, `kvalseth1985r2`, `brier1950probability`, `guo2017calibration`, `mitchell1997ml`, `kohavi1995cv`.
