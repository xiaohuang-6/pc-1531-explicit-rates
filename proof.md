# Explicit Constants, Exact Variance & Wasserstein-1 Asymptotics, Symmetric Sharpness, and Non-Universal CLT Rates for the $\mathbb{Z}^d$ Disordered Monomer–Dimer Model

This document gives self-contained proofs of Theorems 1–4 advancing the exact remaining open items on **Physics Commons `PC-1531`** after accepted community results **`#7861`** (Titov) and **`#10431`** (Damböck):

1. **Explicit, zero-hidden-constant constants** $(B, \gamma, C_{\mathrm{del}}, c_{\mathrm{del}}, C_{\mathrm{cov}}, c_{\mathrm{cov}}, c_{2,\mathrm{lb}}, c_{2,\mathrm{ub}}, C_{\mathrm{ac}}, C_{\mathrm{BE}})$ across canonical admissible laws ($\mathrm{Exp}(1)$, $\Gamma(2,1)$, $\mathcal{N}(0,1)$, $\mathrm{Laplace}(0,1)$) in $d = 2, 3$ — plus human-scale subcritical eligible-edge constants.
2. **Exact Wasserstein-1 Edgeworth asymptotics** and the universal law- and dimension-independent ratio $\lim_{n\to\infty} W_1/d_K = 4/\sqrt{e}$.
3. **Sharpness beyond shifted Gamma**: rigorous 400-dps Arb proofs that **symmetric zero-skewness** Gaussian disorder $J = -L + \mathcal{N}(0,1)$ still has strictly negative $c_3 < 0$ and exact $\Theta(n^{-d/2})$ CLT error in $d = 2, 3$.
4. **Refutation of universal sharpness across all admissible laws**: a rigorous IVT proof (ex-Gaussian family $J_\lambda = -50 + \mathcal{N}(0,1) + \lambda\,\mathrm{Exp}(1)$, $\lambda \in [0, 0.3]$) that in both $d = 2$ and $d = 3$ there exist admissible fixed laws with $c_3 \equiv 0$ and accelerated Kolmogorov rate $O(n^{-d}) = o(n^{-d/2})$.

We build on `#10430` (uniform single-vertex deletion comparison) and `#10431` (Eq. (16) two-term Edgeworth expansion and Stein replacement framework); we do **not** claim to invent those qualitative asymptotic results.

---

## Setup and Admissibility (Verified in `scripts/prove_theorem_1.py`)

On the nearest-neighbor torus $\mathbb{T}_n^d = (\mathbb{Z}/n\mathbb{Z})^d$ ($d \ge 2$, $D = 2d$, $V = n^d$, $M = (d+1)V$ items), let $(J_x)_{x \in V \cup E}$ be i.i.d. with continuous density $p_J > 0$ on $(a, \infty)$ ($a \in [-\infty, \infty)$), finite moment $\mathbb{E}|J|^{4+\delta} < \infty$, and $\alpha$-shift integrability
$$
I_\alpha(z) := \int_a^\infty \left[\frac{p_J(t-z)}{p_J(t)}\right]^\alpha p_J(t)\,dt < \infty
$$
continuous in $z > 0$ for some $\alpha > 1$ (with $p_J(t) = 0$ for $t \le a$).

SymPy verifies all five canonical families satisfy every hypothesis:
- **$\mathrm{Exp}(1)$** ($a = 0$): $I_\alpha(z) = e^{(\alpha-1)z}$, all $\alpha > 1$.
- **Shifted $\Gamma(k,1)$** ($a = -L$): for $k \ge 1$, $p(t-z)/p(t) = e^z (1 - z/(t+L))_+^{k-1} \le e^z$ gives all $\alpha > 1$ (at $k=2, \alpha=2$, $I_2(z) \le (1+z)e^z < e^{2z}$); for $0 < k < 1$, $(x-z)^{\alpha(k-1)}$ is integrable iff $1 < \alpha < (1-k)^{-1}$ (e.g., `AUD-09`: at $k = 1/2$, $\alpha = 2$ diverges while $\alpha = 3/2$ converges).
- **$\mathcal{N}(0,1)$** ($a = -\infty$): $I_\alpha(z) = \exp\!\big(\alpha(\alpha-1)z^2/2\big)$, all $\alpha > 1$.
- **$\mathrm{Laplace}(0,1)$** ($a = -\infty$): by triangle inequality $|t| - |t-z| \le z$, $p(t-z)/p(t) \le e^z$, all $\alpha > 1$ (exact $I_2(z)$ verified in SymPy).
- **$\mathrm{Logistic}(0,1)$** ($a = -\infty$): $p(t-z)/p(t) = e^z \big((1+e^{-t})/(1+e^{z-t})\big)^2 \in [e^{-z}, e^z]$, all $\alpha > 1$.

All five have finite moments of every order.

---

## Theorem 1 — Explicit Correlation-Decay & Deletion-Path Constants

### 1A. Submultiplicative SAW Bound (`cpp/cross_check.cpp saw`, `scripts/prove_theorem_1.py`)

Let $c_r(\mathbb{Z}^d)$ be the number of self-avoiding walks of length $r$ from the origin, and $q_r := c_r / D$ ($r \ge 1$) those with fixed first step $+e_1$. Splitting a length-$(m+n)$ walk after step $m$ leaves at most $D-1$ non-backtracking directions for step $m+1$, and by lattice symmetry at most $q_n$ continuations of length $n$ starting with step $m+1$. Thus $\tilde{q}_r := (D-1)q_r$ satisfies $\tilde{q}_{m+n} \le \tilde{q}_m \tilde{q}_n$ (with $\tilde{q}_0 := 1$). For any fixed exact enumeration horizon $k \ge 1$, writing $r = tk + \mathrm{rem}$ yields the rigorous bound
$$
c_r(\mathbb{Z}^d) \le C_{d,k}\,\mu_{d,k}^r \quad (\forall r \ge 1), \qquad
\mu_{d,k} := \big((D-1)q_k\big)^{1/k}, \qquad
C_{d,k} := \frac{D}{D-1}\max_{0 \le \mathrm{rem} < k} \frac{\tilde{q}_{\mathrm{rem}}}{\mu_{d,k}^{\mathrm{rem}}}.
$$
Exact C++17 DFS enumeration (`data/saw_counts.json`, matching OEIS `A001411`, `A001412`, `A001413`) gives strictly tighter bases than $D-1$:
- $d=2, k=14$: $c_{14} = 2{,}374{,}444$, $\mu_{2,14} < 2.7946 < 3$.
- $d=3, k=10$: $c_{10} = 8{,}809{,}878$, $\mu_{3,10} < 4.8615 < 5$.
- $d=4, k=7$: $c_7 = 871{,}256$, $\mu_{4,7} < 6.9069 < 7$.

### 1B. Tightened Zero-Hidden-Constant Dual-Certificate Constants

We trace the single-vertex stopping argument of `#10430` (`proof.md` §§1–4) with three exact tightenings:

1. **One-sided / edge-free good vertices.** Along the alternating disagreement path $o = v_0, \dots, v_L$ on any finite simple bipartite graph of maximum degree $\le D$, LP duality yields potentials $z_v \le c_v$ ($c_o = \tau$, $c_v = J_v$ for $v \ne o$) and $z_v + z_w \le J_{vw}$, tight on both optima, with $z_{v_L} = J_{v_L}$ and $z_{v_i} = J_{v_i v_{i+1}} - z_{v_{i+1}}$. Call an internal vertex $x = v_i$ ($\mathrm{dist}(x, o) \ge 2$) *good* if:
   - *For $\mathrm{Exp}(1)$ and $\Gamma(k,1)$ ($k \ge 1$, support $(0, \infty)$):* $J_x \le T$ and $J_b \le T$ for all $b \sim x$ (**no lower bounds on vertices and no conditions on edges**). Then $z_x \le J_x \le T$, $z_b \le J_b \le T$, and $z_x = J_f - z_w \ge -T$ (since $J_f > 0$). Resampling $u \sim \nu|_{(T, T+\Delta)}$, setting $J_e' = J_e + (u - z_x) > J_e > 0$, and resampling all other edges at $x$ from $\nu|_{(u+T, \infty)}$ preserves dual feasibility and tightness on both constrained optima. For $\Gamma(k,1)$ ($k \ge 1$) and $s = u - z_x \in (0, 2T+\Delta]$,
     $$
     \frac{p_J(J_e)}{p_J(J_e + s)} = \left(\frac{J_e}{J_e + s}\right)^{k-1} e^s \le e^s \le e^{2T+\Delta}
     $$
     holds for **all** $J_e > 0$. Setting $\Delta^* = \ln(1 + 1/D)$ uniquely minimizes $e^{D\Delta}/(1 - e^{-\Delta})$ at $(D+1)(1+1/D)^D$ (for $\mathrm{Exp}(1)$). Since $J_x' = u > T$ and only neighbors of $x$ touch changed vertex tests, the edited output retains between $j-1-D$ and $j-1$ good internal vertices, giving
     $$
     C_0 = \frac{e^{2T+\Delta^*}}{\nu((T, T+\Delta^*))\, \nu((2T+\Delta^*, \infty))^{D-1}}, \qquad B = 2D(D-1)C_0, \qquad \gamma = \frac{B}{1+B},
     $$
     and $P_j := \Pr(N \ge j) \le \gamma^{\lceil j/(D+1)\rceil}$, with the exact underflow-safe lower bound $-\ln\gamma = \ln(1 + 1/B) \ge 1/(B+1)$.
   - *For $\mathcal{N}(0,1)$ and $\mathrm{Laplace}(0,1)$ (support $\mathbb{R}$):* add incident-edge condition $J_f \ge -S_E$ (for $\mathrm{Laplace}(0,1)$, $|J_e+s|-|J_e| \le s$ gives $p(J_e)/p(J_e+s) \le e^s$ for all $J_e \in \mathbb{R}$; for $\mathcal{N}(0,1)$, add $J_e \le S_E$ giving $\exp(s^2/2 + s S_E)$ with $s \le 2T + \Delta + S_E$).

2. **Exact KL–Chernoff bad-vertex/edge bound.** Along any simple path of $m$ edges ($m-1$ internal vertices), $\bigcup_{i=1}^{m-1} N[v_i]$ contains at most $(m+1) + (D-2)(m-1) \le (D-1)m$ distinct vertices (for $D \ge 3$), each tested by at most $D+1$ internal vertices. If $\ge \alpha m$ internal vertices fail the vertex condition, at least $s = \lceil \alpha m / (D+1)\rceil$ distinct vertices have $J_v > T$. Setting $q = \alpha/((D+1)(D-1))$ and $\rho = \Pr(J > T) < q$, the Chernoff–KL inequality and SAW union bound give
   $$
   \Pr(\text{bad path of length } m) \le C_{d,k}\,\Big[\mu_{d,k}\,e^{-(D-1)D_{\mathrm{KL}}(q\|\rho)}\Big]^m.
   $$
   (For symmetric laws, split $\alpha = 0.75\alpha + 0.25\alpha$ between vertex and edge tests; each edge appears in at most $2$ vertex tests, with at most $(D-1)m$ distinct edges.)

3. **$\ell_1$-ball covariance transfer (eliminates $1/d$ exponent loss).** For $x, y \in V \cup E$ at graph distance $\ge 2R$ on $\mathbb{T}_n^d$ ($R < n/2$), the induced $\ell_1$ balls $B_{R-1}^{\ell_1}(u)$ and $B_{R-1}^{\ell_1}(v)$ around chosen endpoints $u \in x, v \in y$ are vertex- and edge-disjoint (any shared vertex gives $\mathrm{dist} \le 2R-2$, any connecting edge gives $\mathrm{dist} \le 2R-1$). Each ball has boundary $|\partial B_{R-1}^{\ell_1}| \le 2d(2R-1)^{d-1}$ at distance $\ge R-3$ from every neighbor of $u$, yielding
   $$
   |\operatorname{Cov}(I_x, I_y)| \le 16\,d\,D\,C_{\mathrm{del}}\,(2R-1)^{d-1} e^{-(c_{\mathrm{del}}/2)(R-3)} \le C_{\mathrm{cov}}\,e^{-c_{\mathrm{cov}} R}, \qquad c_{\mathrm{cov}} = \frac{c_{\mathrm{del}}}{4},
   $$
   using the exact peak bound $t^{d-1}e^{-\eta t} \le ((d-1)/(\eta e))^{d-1}$ with $\eta = c_{\mathrm{del}}/8$ ($t = 2R$).

Every constant is enclosed in 80-dps `python-flint` Arb (`data/results_t1.json`). In particular, on $\mathrm{Exp}(1)$ this lowers $\log_{10} B$ by **`291.0` decades** in $d=2$ and **`820.7` decades** in $d=3$ relative to naive `#10430`, and on $\mathcal{N}(0,1)$ in $d=2$ gives $\log_{10} B = 247.57$ versus `#7861`'s reported $L \approx 16^{11800} \approx 10^{14209}$.

### 1C. Human-Scale Alternating-Edge Decay for $J = -L + X$

For **any** continuous law $X$ on $\mathbb{R}$ (bounded below or not), call an edge $e = uv$ *eligible* if $\Delta_e := L + X_e - X_u - X_v < 0$, and put $p_L := \Pr(\Delta_e < 0)$. Along any simple path of length $r$, the odd-indexed edges $e_1, e_3, \dots$ are mutually vertex- and edge-disjoint, so their eligibility events are **strictly i.i.d.** Hence $\Pr(\text{all } e_i \text{ eligible}) \le p_L^{\lceil r/2\rceil}$. Thus whenever $p_L < \mu_{d,k}^{-2}$ (equivalently $L > L_0(d, X)$), $\mathbb{T}_n^d$ has subcritical eligible-edge percolation and disjoint $\ell_1$-ball predictors of radius $R-1$ yield
$$
|\operatorname{Cov}(I_x, I_y)| \le \frac{4 C_{d,k}}{\mu_{d,k}\sqrt{p_L}}\,\big(\mu_{d,k}\sqrt{p_L}\big)^R \qquad (\mathrm{dist}(x,y) \ge 2R).
$$
Closed-form $p_L$ expressions (SymPy-verified against 500k MC):
- $\mathcal{N}(0,1)$: $\frac{1}{2}\operatorname{erfc}(L/\sqrt{6})$,
- $\mathrm{Exp}(1)$ ($L \ge 0$): $\frac{2L+3}{4}e^{-L}$,
- $\Gamma(2,1)$ ($L \ge 0$): $\frac{2L^3+12L^2+33L+39}{48}e^{-L}$,
- $\mathrm{Laplace}(0,1)$ ($L \ge 0$): $\frac{L^2+5L+8}{16}e^{-L}$.

---

## Theorem 2 — Lee-Code Packing, Continuous Anticoncentration, and Exact Variance Upper Bounds

### 2A. Golomb–Welch Lee-Code Packing (`scripts/prove_theorem_2.py`)

Define $S_d := \{x \in \mathbb{Z}^d : \sum_{j=1}^d j x_j \equiv 0 \pmod{2d+1}\}$. For every codeword $x$, its closed Manhattan radius-1 ball $\{x, x \pm e_1, \dots, x \pm e_d\}$ maps bijectively onto $\mathbb{Z}/(2d+1)\mathbb{Z}$ under $\sum_j j y_j$. Hence distinct codewords have pairwise $\ell_1$ distance $\ge 3$, so their closed neighborhoods are pairwise disjoint with exact lattice density $\frac{1}{2d+1}$ — improving `#10431` `normal.md` §2's greedy density $\frac{1}{1+2d+4d^2}$ by $\frac{1+2d+4d^2}{2d+1} = 4.2\times$ ($d=2$), $6.1\times$ ($d=3$), $8.1\times$ ($d=4$), $10.1\times$ ($d=5$). Deleting any box $\mathcal{B}$ of radius $\le n/8$ (plus its 1-step border) and wraparound hyperplanes when $(2d+1) \nmid n$ leaves $N \ge \frac{V}{2(2d+1)}$ valid centers for all $n \ge n_0(d)$.

### 2B. Continuous Uniform-Mixture Lower Bound & Esseen/Rogozin Anticoncentration

For any interval $[t, t+\Delta] \subset (a, \infty)$, let $p_{\min} := \min_{[t, t+\Delta]} p_J > 0$ and $m_u := p_{\min}\Delta$. Sample each center independently from the mixture containing mass $m_u$ of $U[t, t+\Delta]$. Call a center *successful* if it draws from $U[t, t+\Delta]$, all $D$ neighbors have $J_b \le t+\Delta$, and all $D$ incident edges have $J_{vb} > 2(t+\Delta)$. Then every successful center is forced to be a monomer (any incident dimer costs $> 2(t+\Delta) \ge J_v + J_b$), and conditional on $K$ successes, $H_n$ is a constant plus $\sum_{j=1}^K U_j$ with $U_j \stackrel{\mathrm{i.i.d.}}{\sim} U[t, t+\Delta]$:
- Variance lower bound: $\operatorname{Var}(H_n) \ge \frac{\Delta^2}{12}\,\mathbb{E}[K]$ ($\frac{4}{3}\times$ sharper per center than fair-bit $\Delta^2/16$).
- Pure continuous anticoncentration: using $|\mathrm{sinc}(v)| \le e^{-v^2/6}$ on $[0, \pi]$ and $|\mathrm{sinc}(v)| \le v^{-1}$ on $[\pi, \infty)$,
  $$
  \sup_{x \in \mathbb{R}} f_{S_K}(x) \le \frac{2}{\pi\Delta}\!\left(\sqrt{\frac{3\pi}{2K}} + \frac{\pi^{1-K}}{K-1}\right) \le \frac{2}{\pi\Delta\sqrt{K}}\!\left(\sqrt{\frac{3\pi}{2}} + 2\pi^{-3}\right) \quad (K \ge 4).
  $$
  Together with the Chernoff bound $\Pr(K < qN/2) \le e^{-qN/8}$ ($q = p_{\mathrm{succ}}$, $N \ge V/(2(2d+1))$), this yields
  $$
  \Pr(H_n \in I \mid X_{\mathcal{B}}) \le \frac{C_{\mathrm{ac}}\,|I|}{\sqrt{V}} + \exp\!\left(-\frac{p_{\mathrm{succ}}}{16(2d+1)}\,V\right)
  $$
  with zero discrete atom term.

### 2C. Exact Efron–Stein Threshold-Truncation Variance Upper Bound

Every item $i \in V \cup E$ enters linearly with coefficient $0$ or $1$, so $H(X) = C_i(X_{-i}) + \min(X_i, \tau_i(X_{-i}))$ where $\tau_i$ is independent of $(X_i, X_i')$. Thus Efron–Stein gives
$$
\operatorname{Var}(H_n) \le \frac{1}{2}\sum_i \mathbb{E}\big[(\min(X_i,\tau_i) - \min(X_i',\tau_i))^2\big] = \sum_i \mathbb{E}\big[\operatorname{Var}(\min(X_i,\tau_i) \mid \tau_i)\big].
$$
For **$\mathrm{Exp}(1)$**, SymPy proves $F(t)^2 - \operatorname{Var}(\min(X,t)) = 2(te^t - e^t + 1)e^{-2t} \ge 0$ for all $t \ge 0$ (since $h(t)=te^t-e^t+1$ satisfies $h(0)=0, h'(t)=te^t \ge 0$).
For **$\Gamma(2,1)$**, SymPy proves $2F(t)^2 - \operatorname{Var}(\min(X,t)) = e^{-2t}\big((2t^2 - 2t - 6)e^t + (3t^2 + 8t + 6)\big)$, whose exact Taylor coefficients vanish for $n = 0,1,2,3$ and equal $\frac{2(n-3)(n+1)}{n!} > 0$ for **all** $n \ge 4$.

In both laws, $\operatorname{Var}(\min(X, \tau)) \le \operatorname{Var}(X)\,F(\tau)^2 \le \operatorname{Var}(X)\,F(\tau)$, and $\mathbb{E}[F(\tau_i)] = \mathbb{P}(i \in M_n)$. On $\mathbb{T}_n^d$ ($V$ vertices, $dV$ edges), every vertex is either a monomer or incident to one dimer, so $p_m + 2d\,p_d = 1$, i.e., $d\,p_d = \frac{1}{2}(1 - p_m)$. Therefore
$$
\frac{\operatorname{Var}(H_n)}{V} \le \operatorname{Var}(X)\,\big(p_m + d\,p_d\big) = \operatorname{Var}(X)\,\frac{1 + p_m}{2} \le \operatorname{Var}(X) \le \operatorname{Var}(X)\max\!\left(1, \frac{d}{2}\right)
$$
for **all** $d \ge 2$ and $n \ge 3$: giving $\le 1$ for $\mathrm{Exp}(1)$ and $\le 2$ for $\Gamma(2,1)$ on $\mathbb{T}_n^2$ ($3\times$ tighter than the naive Efron–Stein bound $(d+1)\operatorname{Var}(J)$). (`data/results_t2.json` stores the conservative $\max(1, d/2)$ table.)

---

## Theorem 3 — Explicit Berry–Esseen Constant $C_{\mathrm{BE}}$ and Exact $W_1$ Edgeworth Asymptotics

### 3A. Exact Stein Factors and Zero-Hidden-Constant $C_{\mathrm{BE}}$ (`scripts/prove_theorem_3.py`)

For $f_z(x) = e^{x^2/2}\int_{-\infty}^x (\mathbf{1}_{s \le z} - \Phi(z))e^{-s^2/2}\,ds$ and $g_z(x) = xf_z(x) + \mathbf{1}_{x \le z} - \Phi(z)$, Chen–Goldstein–Shao (2011, Lemma 2.3) gives $|f_z(x)| \le \sqrt{2\pi}/4$, $|xf_z(x)| \le 1$, and $|f_z'(x)| = |g_z(x)| \le 1$ uniformly in $x, z \in \mathbb{R}$. By FTC across $z$, $|f_z(x) - f_z(y)| \le |x - y|$ for all $x, y$, so for $|x - y| \le h$,
$$
|g_z(x) - g_z(y)| \le \min\!\big(2,\,(1 + |x|)h\big) + \mathbf{1}_{\{|x-z| \le h\}}.
$$
Using an independent copy $W^*$ replacing local box costs ($|W - W^*| \le S/\sigma$, $\mathbb{E}|W^*| \le 1$) and $\min(2, x) \le \sqrt{2x}$ ($x \ge 0$), we propagate every constant explicitly through `normal.md` §§3–5 ($\delta = 1$), bounding $\sum_{r=4}^\infty (2r+1)^p e^{-cr} \le 3^p \big(p!/c^{p+1} + (p/(ce))^p\big)$ rigorously via unimodality. This yields completely explicit, finite, Arb-certified $C_{\mathrm{BE}}(d, p_J)$ in $d_K(W_n, \mathcal{N}(0,1)) \le C_{\mathrm{BE}} n^{-d/2}$ (`data/results_t3.json`) for both the general dual-certificate regime ($n \ge 64$) and the human-scale subcritical shifted regime ($n \ge 16$).

### 3B. Exact Wasserstein-1 Edgeworth Expansion and Universal Ratio $W_1/d_K = 4/\sqrt{e}$

By `#10431` Eq. (16) (under $\mathbb{E}|J|^{4+\epsilon} < \infty$), uniformly in $x \in \mathbb{R}$,
$$
F_W(x) = \Phi(x) - \frac{\gamma_3}{6}(x^2 - 1)\phi(x) + O(V^{-1}), \qquad \gamma_3 = \mathbb{E}W^3 = \frac{c_3}{c_2^{3/2}} V^{-1/2} + O(e^{-cn}),
$$
and $\mathbb{E}W^4 = 3 + O(V^{-1})$. Splitting $W_1(W, \mathcal{N}(0,1)) = \int_{\mathbb{R}} |F_W(x) - \Phi(x)|\,dx$ at cutoff $T = V^{1/4}$:
- On $[-T, T]$: the uniform error contributes at most $2 C_1 T V^{-1} = 2 C_1 V^{-3/4}$.
- On $\{|x| > T\}$: by Markov's inequality, $\int_T^\infty \Pr(|W| > x)\,dx \le \frac{\mathbb{E}W^4}{3T^3} = O(V^{-3/4})$, and the Gaussian and $(x^2-1)\phi(x)$ tails decay super-exponentially.

SymPy verifies $\frac{d}{dx}(-x\phi(x)) = (x^2-1)\phi(x)$, hence
$$
\int_{-\infty}^\infty |x^2 - 1|\phi(x)\,dx = 4\phi(1) = \frac{4}{\sqrt{2\pi e}},
$$
and $\sup_{x \in \mathbb{R}} |(x^2-1)\phi(x)| = \phi(0) = \frac{1}{\sqrt{2\pi}}$ (critical points $0, \pm\sqrt{3}$). Therefore
$$
W_1(W_n, \mathcal{N}(0,1)) = \frac{2|\gamma_3|}{3\sqrt{2\pi e}} + O(V^{-3/4}).
$$
Whenever $c_3(d, p_J) \ne 0$, both distances are exact $\Theta(n^{-d/2})$ with the universal ratio
$$
\lim_{n\to\infty} \frac{W_1(W_n, \mathcal{N}(0,1))}{d_K(W_n, \mathcal{N}(0,1))} = \frac{4}{\sqrt{e}} \approx 2.4261226388505337.
$$

---

## Theorem 4 — Certified High-Shift Cluster Expansion, Symmetric Sharpness, and Non-Universal Rate Counterexample (`scripts/prove_theorem_4.py`)

### 4A. Exact Radius-1 Field Decomposition & Asymmetric 3-Factor Hölder

Shift $\tilde{H}_n := H_n + VL = \sum_{v \in V} X_v + \sum_{C \in \mathcal{C}_{\mathrm{elig}}} \Phi(C) = A_n + R_n$, where
$$
A_n := \sum_{v \in V} X_v + \sum_{e \in E} D_e, \quad D_e := \min(0, \Delta_e) \le 0, \qquad
R_n := \sum_{e \in E} r_e, \quad 0 \le r_e := (-D_e)\mathbf{1}_{e \notin M_n} \le w_e := (-D_e)\mathbf{1}_{\{\exists e' \sim e:\, \Delta_{e'} < 0\}}.
$$
Every isolated eligible edge cancels identically from $R_n$. The 1-edge cumulant densities $c_1^{(1)} = \mathbb{E}X + d\,\mathbb{E}D_e$, $c_2^{(1)} = \operatorname{Var}(X) + d[\operatorname{Var}(S+D_e)-\operatorname{Var}(S)]$, and $c_3^{(1)} = \kappa_3(X) + d[\kappa_3(S+D_e)-\kappa_3(S)]$ ($S = X_u + X_v$) are computed in **exact closed form** (zero quadrature) using the exact conditional polynomial moments of $S \mid (S - X_e = t)$ (for $\mathrm{Exp}(1), \Gamma(2,1), \mathrm{Laplace}(0,1)$) and the exact Gaussian recurrence $I_k = 3(k-1)I_{k-2} - L I_{k-1}$ (for $\mathcal{N}(0,1)$).

For the remainder $|c_3 - c_3^{(1)}|$, every multi-edge connected triple in $A_n$ (`6d(2d-1)` terms $D_e D_e D_{e'}$, `18d(2d-1)` terms $X_w D_e D_{e'}$, and `2d(2d-1)(2d-2) + 6d(2d-1)^2` 3-edge stars/paths) contains an adjacent wedge $e \sim e'$. For $3\kappa(A,A,R) + 3\kappa(A,R,R) + \kappa(R,R,R)$, approximating $r_e$ by its radius-$k$ restriction $r_e^{(k)}$ ($0 \le r_e - r_e^{(k)} \le w_e\mathbf{1}_{\mathcal{P}_{e,k}}$) cancels every triple with $\max(d(\alpha, e_0), d(\beta, e_0)) \ge 4k+4$ (so $k = \lfloor (m-4)/4\rfloor$ for $m \ge 8$). Applying **asymmetric 3-factor Hölder**:
- $(24, 24, \frac{12}{11})$ with $q = 11$ to $\kappa(A, A, R)$ ($\|w\|_{12/11} \le \|D\|_{12}\,\Pr(E)^{5/6}$),
- $(12, \frac{24}{11}, \frac{24}{11})$ with $q = 11$ to $\kappa(A, R, R)$ ($\|w\|_{24/11} \le \|D\|_{24}\,\Pr(E)^{5/12}$),
- $(3, 3, 3)$ with $q = 8$ to $\kappa(R, R, R)$ ($\|w\|_3 \le \|D\|_{24}\,\Pr(E)^{7/24}$),

and bounding the analytic tail $m \ge 121$ via exact incomplete gamma sums produces 400-dps Arb certified intervals rigorously proving `c_3` sign and enclosing $\lim_{n\to\infty} n^{d/2} d_K$ and $\lim_{n\to\infty} n^{d/2} W_1$.

*(For $\mathcal{N}(0,1)$ and $L \ge 30$, splitting at $v = L$ and applying Chernoff $\Phi(-(L-v)/\sqrt{2}) \le \frac{1}{2}e^{-(L-v)^2/4}$ yields the exact 3-line bound $p_{\mathrm{wedge}}^{\mathcal{N}(0,1)}(L) \le (\frac{1}{4\sqrt{2}} + \frac{1}{2})e^{-L^2/4} < e^{-L^2/4}$.)*

### 4B. Certified Concrete Laws (400-dps Arb, `data/results_t4.json`)

Concrete numerical enclosures from `data/results_t4.json` are tabulated in `README.md`:
- **Asymmetric ($c_3 > 0$):** certified strictly positive for $J = -L + \Gamma(2,1)$ ($d=2$: $L=40, 44$; $d=3$: $L=52$, matching `#10431`'s $L\to\infty$ limit $1/(6\sqrt{\pi}) = 0.094032$ to $0.03\%$ at $L=44$) and $J = -L + \mathrm{Exp}(1)$ ($d=2$: $L=36, 40$; $d=3$: $L=48$, matching $1/(3\sqrt{2\pi}) = 0.132981$).
- **Symmetric zero-skewness ($c_3 < 0$):** certified strictly negative for $J = -L + \mathcal{N}(0,1)$ ($d=2$: $L=20, 24$; $d=3$: $L=22$, and $L=50$ in both $d=2, 3$), proving that zero skewness of $J$ does **not** eliminate the $n^{-d/2}$ CLT error because dimer formation asymmetrically truncates the upper tail of $X_u + X_v$.

### 4C. Ex-Gaussian IVT Counterexample to Universal Sharpness (`certify_ex_gaussian_ivt`)

Consider the admissible ex-Gaussian family $J_\lambda = -50 + X_\lambda$ with $X_\lambda = Z + \lambda E$ ($Z \sim \mathcal{N}(0,1) \perp E \sim \mathrm{Exp}(1)$, $\lambda \in [0, 0.3]$). Completing the square gives the exact continuous positive density
$$
p_\lambda(t) = \frac{1}{\lambda}\exp\!\left(\frac{1}{2\lambda^2} - \frac{t}{\lambda}\right)\Phi\!\left(t - \frac{1}{\lambda}\right), \qquad \lambda > 0,
$$
satisfying $p_\lambda(t-z)/p_\lambda(t) = e^{z/\lambda}\Phi(t-z-1/\lambda)/\Phi(t-1/\lambda) \le e^{z/\lambda}$ for all $t \in \mathbb{R}, z > 0$, hence $\alpha$-shift-integrability for all $\alpha > 1$ and all moments finite.

Couple all $\lambda \in [0, 0.3]$ on the same i.i.d. field $(Z, E)$. Since $E \ge 0$, $\Delta_e(\lambda) \ge 50 + Z_e - Z_u - Z_v - 0.3(E_u + E_v)$. Balanced-split union bound ($0.54L + 0.46L$) yields $p_{\mathrm{sup}} \le 3.93\times 10^{-32}$ uniformly on $[0, 0.3]$, giving uniform subcritical alternating-edge domination ($\mu_{d,k}\sqrt{p_{\mathrm{sup}}} < 10^{-15}$ in $d = 2, 3$) and uniform $L^p$ site-energy domination. By dominated convergence on the exponentially convergent infinite-volume cumulant series, $\lambda \mapsto c_3(d, J_\lambda)$ is continuous on $[0, 0.3]$.

At the endpoints (400-dps Arb):
- **$\lambda = 0$:** $c_3(2, J_0) \in [-6.095\times 10^{-181},\, -6.095\times 10^{-181}] < 0$ and $c_3(3, J_0) \in [-9.142\times 10^{-181},\, -9.142\times 10^{-181}] < 0$.
- **$\lambda = 0.3$:** $\kappa_3(X_{0.3}) = 2(0.3)^3 = 0.054$, and our closed-form asymmetric Hölder bound gives $|c_3(d, J_{0.3}) - 0.054| \le 4.36\times 10^{-18}$ ($d=2$) and $\le 1.00\times 10^{-14}$ ($d=3$), hence $c_3(d, J_{0.3}) > 0.05399 > 0$.

By the Intermediate Value Theorem, in both $d = 2$ and $d = 3$ there exists $\lambda_* \in (0, 0.3)$ such that $c_3(d, J_{\lambda_*}) \equiv 0$, so by `#10431` Eq. (16) we have $d_K(W_n, \mathcal{N}(0,1)) = O(n^{-d}) = o(n^{-d/2})$.

*(Notice that since $c_3(d, J_{\lambda_*}) = 0$ is obtained via IVT, $\lambda_*$ is proved to exist in $(0, 0.3)$ without claiming its exact decimal value.)*
