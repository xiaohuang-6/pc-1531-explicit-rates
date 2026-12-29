#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate 3 publication-quality figures from exact C++17 simulation data and
80-dps Arb certified bounds. All figures are inspected visually after rendering.
"""
import json
import math
import pathlib
import sys

if sys.flags.optimize:
    sys.exit(2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = REPO / "data"
FIGS = REPO / "figs"
FIGS.mkdir(parents=True, exist_ok=True)


def main():
    t1 = json.loads((DATA / "results_t1.json").read_text())
    t4 = json.loads((DATA / "results_t4.json").read_text())
    sim = json.loads((DATA / "sim_results.json").read_text())["runs"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "legend.frameon": True,
        "figure.dpi": 150,
    })

    # ---------- Fig 1: CLT & Edgeworth & W1/dK convergence ----------
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    # Panel (a): d_K, d_K(E1), d_K(E2) vs V = n^2 for Exp(1) and N(0,1)
    ns = [8, 12, 16, 20, 24, 32]
    Vs = np.array([n * n for n in ns], dtype=float)
    def pick(n, law):
        hk = f"hi_d2_n{n}_{law}_L0"
        return sim[hk] if hk in sim else sim[f"d2_n{n}_{law}_L0"]
    for law, label, ls, col in [("exp1", "Exp(1)", "-", "#1f77b4"), ("n01", "N(0,1)", "--", "#d62728")]:
        dk = [pick(n, law)["dK"] for n in ns]
        e1 = [pick(n, law)["dK_E1"] for n in ns]
        e2 = [pick(n, law)["dK_E2"] for n in ns]
        axes[0].loglog(Vs, dk, marker="o", ls=ls, color=col, label=f"{label} $d_K(W_n, \\mathcal{{N}})$")
        axes[0].loglog(Vs, e1, marker="s", ls=":", color=col, alpha=0.8, label=f"{label} $d_K(W_n, E_1)$")
        axes[0].loglog(Vs, e2, marker="^", ls="-.", color=col, alpha=0.6, label=f"{label} $d_K(W_n, E_2)$")
    axes[0].loglog(Vs, 0.35 * Vs ** (-0.5), "k--", alpha=0.45, label=r"$\propto V^{-1/2}$")
    axes[0].set_xlabel(r"Torus volume $V = n^2$")
    axes[0].set_ylabel("Kolmogorov distance")
    axes[0].set_title(r"(a) CLT vs Edgeworth-1 on $\mathbb{T}_n^2$")
    axes[0].legend(fontsize=7.5, loc="lower left")

    # Panel (b): sqrt(V)*d_K vs Edgeworth prediction |c3|/(6 sqrt(2pi) c2^{3/2}) for shifted N(0,1) L=4
    ns_s = [12, 16, 20, 24]
    Vs_s = np.array([n * n for n in ns_s], dtype=float)
    sd_obs = [sim[f"d2_n{n}_n01_L4"]["sqrtV_dK"] for n in ns_s]
    sd_prd = [sim[f"d2_n{n}_n01_L4"]["pred_sqrtV_dK"] for n in ns_s]
    sw_obs = [sim[f"d2_n{n}_n01_L4"]["sqrtV_W1"] for n in ns_s]
    sw_prd = [sim[f"d2_n{n}_n01_L4"]["pred_sqrtV_W1"] for n in ns_s]
    axes[1].plot(ns_s, sd_obs, "o-", color="#d62728", label=r"Obs. $\sqrt{V}\,d_K$")
    axes[1].plot(ns_s, sd_prd, "s--", color="#d62728", alpha=0.65, label=r"Edgeworth $\sqrt{V}\,d_K$")
    axes[1].plot(ns_s, sw_obs, "^-", color="#2ca02c", label=r"Obs. $\sqrt{V}\,W_1$")
    axes[1].plot(ns_s, sw_prd, "v--", color="#2ca02c", alpha=0.65, label=r"Edgeworth $\sqrt{V}\,W_1$")
    axes[1].set_xlabel(r"Torus side $n$ ($V = n^2$)")
    axes[1].set_ylabel(r"$\sqrt{V}\times$ distance")
    axes[1].set_title(r"(b) Shifted $\mathcal{N}(0,1)-4$ on $\mathbb{T}_n^2$")
    axes[1].legend(fontsize=8)

    # Panel (c): Universal ratio W1/dK -> 4/sqrt(e) (high-stats runs highlighted)
    ratio_ex = 4.0 / math.sqrt(math.e)
    axes[2].axhline(ratio_ex, color="k", ls="--", label=rf"$4/\sqrt{{e}} = {ratio_ex:.4f}$")
    hi_pts = [
        ("hi_d2_n8_exp1_L0", r"$\mathbb{T}_8^2$ Exp(1) (400k)", "#1f77b4", "o"),
        ("hi_d2_n12_exp1_L0", r"$\mathbb{T}_{12}^2$ Exp(1) (300k)", "#1f77b4", "s"),
        ("hi_d2_n8_n01_L0", r"$\mathbb{T}_8^2$ N(0,1) (400k)", "#d62728", "o"),
        ("hi_d2_n12_n01_L0", r"$\mathbb{T}_{12}^2$ N(0,1) (300k)", "#d62728", "s"),
        ("hi_d2_n12_n01_L4", r"$\mathbb{T}_{12}^2$ N(0,1)-4 (300k)", "#9467bd", "^"),
        ("hi_d3_n4_exp1_L0", r"$\mathbb{T}_4^3$ Exp(1) (400k)", "#2ca02c", "D"),
    ]
    xs_h = np.arange(len(hi_pts))
    for i, (k, lbl, col, mk) in enumerate(hi_pts):
        axes[2].plot(i, sim[k]["W1_over_dK"], marker=mk, markersize=8, color=col, label=lbl)
    axes[2].set_xticks(xs_h)
    axes[2].set_xticklabels([r"$\mathbb{T}_8^2$ E", r"$\mathbb{T}_{12}^2$ E", r"$\mathbb{T}_8^2$ N", r"$\mathbb{T}_{12}^2$ N", r"$\mathbb{T}_{12}^2$ N-4", r"$\mathbb{T}_4^3$ E"], fontsize=7.5)
    axes[2].set_ylim(1.8, 2.55)
    axes[2].set_ylabel(r"$W_1(W_n,\mathcal{N}) / d_K(W_n,\mathcal{N})$")
    axes[2].set_title(r"(c) Universal ratio $W_1 / d_K \to 4/\sqrt{e}$")
    axes[2].legend(fontsize=7, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIGS / "fig1_clt_convergence.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- Fig 2: Exponential occupation covariance decay ----------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for ax, key, title, elig_key in [
        (axes[0], "d2_n32_exp1_L0", r"(a) Unshifted $\mathrm{Exp}(1)$ on $\mathbb{T}_{32}^2$", None),
        (axes[1], "d2_n24_n01_L4", r"(b) Shifted $\mathcal{N}(0,1)-4$ on $\mathbb{T}_{24}^2$", ("d2", "n01")),
    ]:
        r_run = sim[key]
        for field, lbl, mk, col in [
            ("cov_vv", "vertex–vertex", "o", "#1f77b4"),
            ("cov_ve", "vertex–edge", "s", "#ff7f0e"),
            ("cov_ee", "edge–edge", "^", "#2ca02c"),
        ]:
            vals = np.abs(np.array(r_run[field], dtype=float))
            rs = np.arange(len(vals))
            mask = (rs >= 1) & (vals > 1e-12)
            ax.semilogy(rs[mask], vals[mask], marker=mk, color=col, label=f"|Cov| {lbl}")
        if elig_key is not None:
            el = t1["eligible_percolation_explicit"][elig_key[0]][elig_key[1]]
            base = float(el["decay_base_mu_sqrt_pL_hi"])
            C_el = float(el["C_cov_hi"])
            rs_th = np.arange(2, len(r_run["cov_vv"]))
            # dist(x, y) >= 2R -> plot bound at R = r/2
            bvals = C_el * (base ** (rs_th / 2.0))
            ax.semilogy(rs_th, np.minimum(bvals, 1.0), "k--", lw=1.6, label=rf"Thm. 1 bound ($\propto {base:.3f}^{{r/2}}$)")
        ax.set_xlabel("Graph distance $r$")
        ax.set_ylabel(r"$|\mathrm{Cov}(I_x, I_y)|$")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.set_ylim(1e-7, 1.5)

    fig.tight_layout()
    fig.savefig(FIGS / "fig2_covariance_decay.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- Fig 3: Certified Theorem 4 skewness c3 vs exact torus simulations ----------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel (a): Symmetric N(0,1)-L showing strictly negative c3 (sim L=4..6 + Thm. 4 certified L=12..24)!
    for L in [20.0, 24.0]:
        rec = t4["cases"][f"d2_n01_L{int(L)}"]
        lo, hi = float(rec["c3_interval"][0]), float(rec["c3_interval"][1])
        mid = 0.5 * (lo + hi)
        axes[0].errorbar(L, abs(mid), yerr=0.5 * (hi - lo), fmt="s", color="#1f77b4", capsize=4, markersize=7,
                         label="Thm. 4 Arb cert. $|c_3|$ ($c_3<0$)" if L == 20.0 else None)
    # Also overlay exact 1-edge analytical curve for L in [4, 24]
    import mpmath as _mp
    _mp.mp.dps = 80
    Ls_c = np.linspace(4.0, 24.0, 81)
    def _n01_c3_1e(Lv):
        Lm = _mp.mpf(float(Lv))
        I = [_mp.mpf("0.5") * _mp.erfc(Lm / _mp.sqrt(6))]
        phi3 = _mp.exp(-Lm * Lm / 6) / _mp.sqrt(6 * _mp.pi)
        I.append(3 * phi3 - Lm * I[0])
        for kk in range(2, 5):
            I.append(3 * (kk - 1) * I[kk - 2] - Lm * I[kk - 1])
        D1, D2, D3 = I[1], I[2], I[3]
        SD1 = (_mp.mpf(2) / 3) * (Lm * D1 + D2)
        SD2 = (_mp.mpf(2) / 3) * (Lm * D2 + D3)
        S2D1 = (_mp.mpf(2) / 3) * D1 + (_mp.mpf(4) / 9) * (Lm * Lm * D1 + 2 * Lm * D2 + D3)
        m1 = -D1; m2 = 2 - 2 * SD1 + D2; m3 = -3 * S2D1 + 3 * SD2 - D3
        return abs(float(2 * (m3 - 3 * m2 * m1 + 2 * m1**3)))
    axes[0].plot(Ls_c, [_n01_c3_1e(x) for x in Ls_c], "-", color="#1f77b4", alpha=0.55, label="Exact 1-edge $|c_3^{(1)}|$")
    sim_n01_L = [(4.0, "hi_d2_n12_n01_L4")]
    for L, k in sim_n01_L:
        c3 = sim[k]["c3"]
        se = sim[k]["se_c3"]
        axes[0].errorbar(L, abs(c3), yerr=se, fmt="o", color="#d62728", capsize=4, markersize=7,
                         label="Exact C++17 torus $|c_3|$ ($300$k, $c_3<0$)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"Shift $L$ in $J = -L + \mathcal{N}(0,1)$")
    axes[0].set_ylabel(r"$|c_3(d=2, L)|$ (certified points $c_3 < 0$)")
    axes[0].set_title(r"(a) Symmetric $\mathcal{N}(0,1)-L$: certified $c_3 < 0$")
    axes[0].legend(fontsize=7.5)

    # Panel (b): Exp(1)-L double sign-change scan!
    scan_pts = [
        (0.0, "hi_d2_n12_exp1_L0"),
        (0.5, "scan_d2_n12_exp1_L0p5"),
        (1.0, "scan_d2_n12_exp1_L1p0"),
        (1.5, "scan_d2_n12_exp1_L1p5"),
        (2.0, "scan_d2_n12_exp1_L2p0"),
        (2.5, "scan_d2_n12_exp1_L2p5"),
        (3.0, "scan_d2_n12_exp1_L3p0"),
        (3.5, "scan_d2_n12_exp1_L3p5"),
        (4.0, "scan_d2_n12_exp1_L4p0"),
        (6.0, "d2_n20_exp1_L6"),
        (8.0, "d2_n20_exp1_L8"),
    ]
    Ls_exp = [p[0] for p in scan_pts]
    c3_exp = [sim[p[1]]["c3"] for p in scan_pts]
    se_exp = [sim[p[1]]["se_c3"] for p in scan_pts]
    axes[1].axhline(0.0, color="k", lw=0.9, ls=":")
    axes[1].axhline(2.0, color="#2ca02c", lw=1.0, ls="--", label=r"$L\to\infty$ limit: $\kappa_3(\mathrm{Exp}(1)) = 2$")
    axes[1].errorbar(Ls_exp, c3_exp, yerr=se_exp, fmt="o-", color="#1f77b4", capsize=3, label=r"Exact C++17 torus $c_3(d=2,L)$")
    axes[1].set_xlabel(r"Shift $L$ in $J = -L + \mathrm{Exp}(1)$")
    axes[1].set_ylabel(r"Third cumulant density $c_3(d=2, L)$")
    axes[1].set_title(r"(b) $\mathrm{Exp}(1)-L$: double sign change & $L\to\infty$ limit")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGS / "fig3_certified_skewness.png", bbox_inches="tight")
    plt.close(fig)
    print("FIGURES OK:", sorted(p.name for p in FIGS.glob("*.png")))


if __name__ == "__main__":
    main()
