# Explicit Constants, Exact Variance & Wasserstein-1 Asymptotics, Symmetric Sharpness, and Non-Universal CLT Rates for the $\mathbb{Z}^d$ Disordered Monomer–Dimer Model (`PC-1531`)

This repository is a self-contained **partial result** for [Physics Commons `PC-1531`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1531) advancing the exact remaining open parts left after accepted community results **`#7861`** (Titov, Grade A) and **`#10431`** (Damböck, Grade A):

> *"Not settled here: the constants are not explicit and depend on the law and dimension, and sharpness is shown for particular admissible laws, not for every law."*

Full proofs appear in [`proof.md`](proof.md); chronological bug-catch notes appear in [`log.md`](log.md); redacted `pc-trace/1` provenance appears in [`trace/events.jsonl`](trace/events.jsonl).

## Headline Results

1. **Theorem 1 — Explicit zero-hidden-constant correlation-decay & deletion-path constants (`scripts/prove_theorem_1.py`, `data/results_t1.json`).**
   - Exact C++17 SAW counts (`data/saw_counts.json`, OEIS `A001411`/`A001412`/`A001413`) yield Fekete upper bounds $\mu_{2,14} < 2.7946 < 3$, $\mu_{3,10} < 4.8615 < 5$, $\mu_{4,7} < 6.9069 < 7$.
   - Combining one-sided/edge-free stopping (`Delta* = ln(1 + 1/D)`), KL–Chernoff counting on `<= (D-1)m` distinct vertices, and disjoint $\ell_1$-ball covariance transfer (`c_cov = c_del/4`, removing the $1/d$ factor) lowers $\log_{10} B$ by **`291.0` decades** ($d=2$) and **`820.7` decades** ($d=3$) on $\mathrm{Exp}(1)$ vs naive `#10430`, and reaches $\log_{10} B = 247.57$ on $\mathcal{N}(0,1)$ ($d=2$) vs `#7861`'s reported $16^{11800} \approx 10^{14209}$.
   - In the subcritical shifted regime $J = -L + X$, alternating vertex-disjoint edges are strictly i.i.d. for **any** continuous law on $\mathbb{R}$, yielding human-scale bounds (e.g. $d=2, \mathcal{N}(0,1)-4$: `base = 0.28593`, $|\operatorname{Cov}(I_x, I_y)| \le 8.50\times 10^{-5}$ at $R=10$).

| Case | $\log_{10} B$ | $\log_{10} c_{\mathrm{del}}$ | $\log_{10} c_{\mathrm{cov}}$ | Gain vs naive `#10430` (dec.) |
|---|---:|---:|---:|---:|
| $d=2$, $\mathrm{Exp}(1)$ | `37.41` | `-40.11` | `-40.71` | `291.0` |
| $d=3$, $\mathrm{Exp}(1)$ | `92.54` | `-95.39` | `-95.99` | `820.7` |
| $d=2$, $\Gamma(2,1)$ | `42.06` | `-44.75` | `-45.36` | `295.2` |
| $d=3$, $\Gamma(2,1)$ | `100.19` | `-103.03` | `-103.63` | `827.1` |
| $d=2$, $\mathrm{Laplace}(0,1)$ | `94.16` | `-96.46` | `-97.06` | — |
| $d=3$, $\mathrm{Laplace}(0,1)$ | `207.69` | `-210.14` | `-210.74` | — |
| $d=2$, $\mathcal{N}(0,1)$ | `247.57` | `-249.87` | `-250.47` | — |
| $d=3$, $\mathcal{N}(0,1)$ | `497.73` | `-500.18` | `-500.78` | — |

2. **Theorem 2 — Golomb–Welch Lee-code packing, continuous anticoncentration, and exact variance upper bounds (`scripts/prove_theorem_2.py`, `data/results_t2.json`).**
   - $\sum_{j=1}^d j x_j \equiv 0 \pmod{2d+1}$ achieves packing density $1/(2d+1)$ ($4.2\times$ at $d=2$, $6.1\times$ at $d=3$, $8.1\times$ at $d=4$, $10.1\times$ at $d=5$ over `normal.md` §2).
   - Uniform-mixture forcing gives $\operatorname{Var}(H_n) \ge \frac{\Delta^2}{12}\mathbb{E}[K]$ and pure continuous Esseen/Rogozin anticoncentration ($C_{\mathrm{ac}} = 1182.54$ for $d=2, \mathrm{Exp}(1)$; $483.93$ for $d=2, \mathcal{N}(0,1)$).
   - Exact Efron–Stein threshold-truncation proofs yield $\operatorname{Var}(H_n)/V \le \operatorname{Var}(X)(1+p_m)/2 \le \operatorname{Var}(X)$ for $\mathrm{Exp}(1)$ ($\le 1$) and $\Gamma(2,1)$ ($\le 2$) on $\mathbb{T}_n^d$ ($3\times$ tighter than $(d+1)\operatorname{Var}(J)$ at $d=2$).

3. **Theorem 3 — Explicit Berry–Esseen constant $C_{\mathrm{BE}}$ and exact $W_1$ Edgeworth asymptotics (`scripts/prove_theorem_3.py`, `data/results_t3.json`).**
   - Zero-hidden-constant propagation gives finite certified $C_{\mathrm{BE}}$ for both general (`log10(C_BE) = 179.18` for $d=2, \mathrm{Exp}(1)$; `1016.77` for $d=2, \mathcal{N}(0,1)$) and subcritical shifted laws (`log10(C_BE) = 13.87` for $d=2, \mathcal{N}(0,1)-4$).
   - Exact $L^4$ tail truncation at $T = V^{1/4}$ gives $W_1(W_n, \mathcal{N}(0,1)) = \frac{2|\gamma_3|}{3\sqrt{2\pi e}} + O(V^{-3/4})$ and the universal law- and dimension-independent ratio $\lim_{n\to\infty} W_1/d_K = 4/\sqrt{e} \approx 2.4261226389$ whenever $c_3 \ne 0$.

4. **Theorem 4 — 400-dps Arb certified cluster expansion, symmetric zero-skewness sharpness, and non-universal rate counterexample (`scripts/prove_theorem_4.py`, `data/results_t4.json`).**
   - Asymmetric 3-factor Hölder (`(24, 24, 12/11)`, `(12, 24/11, 24/11)`, `(3, 3, 3)`) certifies concrete fixed laws across $d = 2, 3$:

| Case | Certified $c_3$ interval | Sign | Certified $\lim n^{d/2} d_K$ interval | Certified $\lim n^{d/2} W_1$ interval |
|---|---|---:|---|---|
| $d=2$, $\Gamma(2,1)-44$ | `[3.99881, 4.00119]` | `+` | `[0.0940019, 0.0940613]` | `[0.228060, 0.228204]` |
| $d=3$, $\Gamma(2,1)-52$ | `[3.99725, 4.00275]` | `+` | `[0.0939663, 0.0940969]` | `[0.227974, 0.228291]` |
| $d=2$, $\mathrm{Exp}(1)-40$ | `[1.99923, 2.00077]` | `+` | `[0.132927, 0.133034]` | `[0.322498, 0.322757]` |
| $d=3$, $\mathrm{Exp}(1)-48$ | `[1.99848, 2.00152]` | `+` | `[0.132879, 0.133082]` | `[0.322381, 0.322874]` |
| $d=2$, $\mathcal{N}(0,1)-20$ | `[-6.116e-29, -5.937e-29]` | `-` | `[3.947e-30, 4.066e-30]` | `[9.576e-30, 9.865e-30]` |
| $d=2$, $\mathcal{N}(0,1)-24$ | `[-1.1056237e-41, -1.1056228e-41]` | `-` | `[7.351328e-43, 7.351334e-43]` | `[1.783522e-42, 1.783524e-42]` |
| $d=3$, $\mathcal{N}(0,1)-22$ | `[-1.003e-34, -5.059e-35]` | `-` | `[3.364e-36, 6.669e-36]` | `[8.161e-36, 1.618e-35]` |
| $d=3$, $\mathcal{N}(0,1)-26$ | `[-9.603620e-49, -9.603538e-49]` | `-` | `[6.385429e-50, 6.385484e-50]` | `[1.549183e-49, 1.549197e-49]` |

   - **Symmetric zero-skewness sharpness:** $J = -L + \mathcal{N}(0,1)$ has strictly negative $c_3$ and exact $\Theta(n^{-d/2})$ CLT error in both $d = 2$ and $d = 3$.
   - **Non-universal CLT rate (IVT theorem):** For the admissible ex-Gaussian family $J_\lambda = -50 + \mathcal{N}(0,1) + \lambda\,\mathrm{Exp}(1)$ ($\lambda \in [0, 0.3]$), $c_3(0) < -6.09\times 10^{-181} < 0$ ($d=2$) and $< -9.14\times 10^{-181} < 0$ ($d=3$), while $c_3(0.3) \ge 0.054 - 4.36\times 10^{-18} > 0$ ($d=2$) and $\ge 0.054 - 1.00\times 10^{-14} > 0$ ($d=3$). By DCT continuity and IVT, there exists $\lambda_* \in (0, 0.3)$ in each dimension with $c_3(d, J_{\lambda_*}) \equiv 0$, accelerating the Kolmogorov rate to $O(n^{-d}) = o(n^{-d/2})$.

5. **Exact ISO C++17 Bipartite Matching Benchmark & Dynamic Literature Audit (`cpp/cross_check.cpp`, `data/sim_results.json`, `scripts/audit_literature.py`).**
   - `1,700` brute-force/dual selftest trials: `max_bf_err = 3.55e-15`, `max_dual_viol = 1.44e-15`, `max_duality_gap = 1.07e-14`.
   - **`4,836,000`** exact ground states across `52` ensembles on $\mathbb{T}_n^2$ ($n = 8\text{–}32$) and $\mathbb{T}_n^3$ ($n = 4\text{–}8$): **`0` LP certificate failures** (`global_max_dual_viol = 6.61e-15`, `global_max_duality_gap = 3.64e-12`).
   - High-statistics checks confirm Edgeworth-2 collapse (`d2_n8_exp1_L0`, `400k`: `dK = 0.01770 -> E1 = 0.00150 -> E2 = 0.00080`, `W1/dK = 2.3801` vs `2.4261`; `d3_n4_exp1_L0`, `400k`: `dK = 0.01842 -> E1 = 0.00166 -> E2 = 0.00073`, `W1/dK = 2.3628`).
   - Numerical scan of `Exp(1) - L` on $\mathbb{T}_{12}^2$ (`150k`/pt) and $\mathbb{T}_{16}^2$ (`100k`/pt) reveals a **numerical** double sign change of $c_3(d=2, L)$ (`+0.0145` at $L=0$ $\to$ negative at $L=1.5\text{–}2.5$ $\to$ `+0.0005 ± 0.0198` at $L=3.0$ $\to$ `+0.2341` at $L=4.0$ $\to$ `+2` as $L\to\infty$); clearly distinguished from Theorem 4C's rigorous IVT proof.
   - Dynamic audit (`10` `checked_by_calculation`, `9` flagged, `6` `manual_reading_only`) across 7 primary PDFs (`2406.13089`, `2511.18861`, `2612.23299`, `2208.02151`, `2603.19003`, `2609.39219`, `2109.12716`), Crossref DOI `10.1093/imrn/rnaf169`, and prior submissions `#7861`/`#8775`/`#10430`/`#10431`. Notable flags: `AUD-01` (`2511.18861` Thm. 1.4 printed `18 log r / r` is `2.51x` looser than optimal $\varepsilon^*(r)$ at $r=100$, `2.63x` at $r=1000$) and `AUD-06` (catalogue `PC-001531.json` lags behind the HTML page, omitting `PCR-10431` as of 2026-12-29).

## Figures

![CLT, Edgeworth, and universal W1/dK ratio](figs/fig1_clt_convergence.png)
![Exponential occupation covariance decay](figs/fig2_covariance_decay.png)
![Certified symmetric N(0,1)-L skewness and Exp(1)-L double sign change](figs/fig3_certified_skewness.png)

## Reproduction

```bash
chmod +x verify.sh
./verify.sh
```

`verify.sh` refuses `-O` and `PYTHONOPTIMIZE=1` (`exit 2`), compiles `cpp/cross_check.cpp` with `g++ -std=c++17 -O2 -Wall -Wextra -Werror`, runs `selftest`, `crosscheck`, and exact `saw` diff, validates all theorem/simulation/audit JSON invariants, SHA-256 `manifest.json`, `PYC_COUNT=0`, `LEAK_HITS=0`, and runs all `32` adversarial tamper tests. See [`LICENSE.md`](LICENSE.md) for Apache-2.0 (code) and CC BY 4.0 (text/data).
