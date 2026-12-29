#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-contained verification suite for PC-1531.
Refuses -O and PYTHONOPTIMIZE=1 (exit 2). Checks all JSON invariants, cross-checks
T1-T4 against ISO C++17 outputs and exact bipartite torus simulations, verifies
SHA-256 manifest, PYC_COUNT=0, and LEAK_HITS=0.
"""
import decimal
import hashlib
import json
import math
import os
import pathlib
import re
import sys

if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.exit(2)

REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = REPO / "data"

LEAK_PATTERNS = [
    "/" + "pscratch/",
    "/" + "global/" + "homes/",
    "/" + "global/" + "cfs/",
    "answer_" + "keys/",
    "aud" + "it/",
    "gh" + "o_[A-Za-z0-9]{20,}",
    "AI" + "za[A-Za-z0-9_-]{20,}",
]


def check_data_invariants(data_dir: pathlib.Path) -> dict:
    errors = []

    def req(cond: bool, msg: str):
        if not cond:
            errors.append(msg)

    t1 = json.loads((data_dir / "results_t1.json").read_text())
    t2 = json.loads((data_dir / "results_t2.json").read_text())
    t3 = json.loads((data_dir / "results_t3.json").read_text())
    t4 = json.loads((data_dir / "results_t4.json").read_text())
    sim = json.loads((data_dir / "sim_results.json").read_text())
    aud = json.loads((data_dir / "audit_report.json").read_text())
    saw = json.loads((data_dir / "saw_counts.json").read_text())

    # T1 checks
    for law in ("exp1", "gamma_k_1", "n01", "lap1", "logistic"):
        req(law in t1["admissibility"], f"T1 missing admissibility {law}")
    # Rigorous connective-constant lower sanity (mu(Z^2) > 2.638, mu(Z^3) > 4.68)
    mu2 = float(t1["saw_bounds"]["d2"]["mu_ub_hi"])
    mu3 = float(t1["saw_bounds"]["d3"]["mu_ub_hi"])
    req(2.638 < mu2 < 3.0, f"T1 saw d2 mu out of range: {mu2}")
    req(4.68 < mu3 < 5.0, f"T1 saw d3 mu out of range: {mu3}")
    req(len(saw["d2"]) >= 13 and saw["d2"][4] == 100, "SAW counts corrupted")
    for k, v in t1["dual_certificate_explicit"].items():
        # Use Decimal so exponents below IEEE-754 float64 (~1e-308, e.g. d3_n01 at 1e-500) never underflow to 0!
        req(decimal.Decimal(v["c_del_lo"]) > 0 and math.isfinite(v["log10_B"]), f"T1 dual {k} invalid")
        req(decimal.Decimal(v["c_cov_lo"]) > 0, f"T1 dual {k} c_cov <= 0")
    for dk in ("d2", "d3", "d4"):
        for law, ev in t1["eligible_percolation_explicit"][dk].items():
            b = float(ev["decay_base_mu_sqrt_pL_hi"])
            req(0.0 < b < 1.0, f"T1 elig {dk}/{law} base={b} not < 1")

    # T2 checks
    for dk, d in [("d2", 2), ("d3", 3), ("d4", 4), ("d5", 5)]:
        lv = t2["lee_code_packing"][dk]
        req(lv["exact_tiling_verified"] is True, f"T2 Lee {dk} not verified")
        exp_imp = (1 + 2 * d + 4 * d * d) / (2 * d + 1)
        req(abs(lv["improvement_factor"] - exp_imp) < 1e-12, f"T2 Lee {dk} ratio mismatch")
    req(abs(t2["threshold_truncation_upper_bounds"]["exp1"]["c2_ub_d2"] - 1.0) < 1e-12, "T2 Exp(1) c2_ub_d2 != 1")
    req(abs(t2["threshold_truncation_upper_bounds"]["gam2"]["c2_ub_d2"] - 2.0) < 1e-12, "T2 Gam(2) c2_ub_d2 != 2")
    for k, v in t2["forced_monomer_lower_and_anticoncentration"].items():
        req(float(v["c2_lb_lo"]) > 0.0, f"T2 {k} c2_lb <= 0")
        req(float(v["C_ac_continuous_hi"]) > 0.0, f"T2 {k} C_ac <= 0")

    # T3 checks
    sw = t3["stein_and_wasserstein"]
    ratio_ex = 4.0 / math.sqrt(math.e)
    req(float(sw["W1_over_dK_universal_lo"]) <= ratio_ex <= float(sw["W1_over_dK_universal_hi"]), "T3 W1/dK bracket failed")
    req(sw["stein_g_sup_bound"] >= 1.0 - 1e-12, "T3 stein_g_sup_bound < 1")
    for grp in ("berry_esseen_general_explicit", "berry_esseen_eligible_shift_explicit"):
        for k, v in t3[grp].items():
            req(math.isfinite(v["log10_C_BE"]) and v["log10_C_BE"] > 0.0, f"T3 {grp}/{k} bad C_BE")

    # T4 checks + strict sign certifications!
    req(len(t4["cases"]) >= 12, "T4 too few cases")
    for k, r in t4["cases"].items():
        lo3, hi3 = float(r["c3_interval"][0]), float(r["c3_interval"][1])
        req(lo3 <= r["c3_1edge"] <= hi3, f"T4 {k} c3_1edge outside certified interval")
        req(hi3 - lo3 >= float(r["rem_c3_hi"]) * 1.99, f"T4 {k} interval narrower than 2*rem_c3")
    # Required certified non-vanishing signs:
    for neg_k in ("d2_n01_L20", "d2_n01_L24", "d3_n01_L22"):
        req(neg_k in t4["cases"], f"T4 missing {neg_k}")
        r = t4["cases"][neg_k]
        req(float(r["c3_interval"][1]) < 0.0 and r["c3_sign"] == "-", f"T4 {neg_k} not strictly negative")
    for pos_k in ("d2_exp1_L36", "d2_exp1_L40", "d2_gam2_L40", "d2_gam2_L44"):
        req(pos_k in t4["cases"], f"T4 missing {pos_k}")
        r = t4["cases"][pos_k]
        req(float(r["c3_interval"][0]) > 0.0 and r["c3_sign"] == "+", f"T4 {pos_k} not strictly positive")
    # Required certified ex-Gaussian IVT root proofs:
    ivt = t4["ex_gaussian_ivt_counterexample"]["cases"]
    req(ivt["d2_CERTIFIED_IVT"]["ivt_root_exists"] is True, "T4 d2 IVT proof missing")
    req(ivt["d3_CERTIFIED_IVT"]["ivt_root_exists"] is True, "T4 d3 IVT proof missing")

    # Simulation & C++17 cross-check invariants
    st = sim["selftest"]
    req(st["pass"] is True and st["max_bf_err"] < 1e-11 and st["max_dual_viol"] < 1e-11, "C++17 selftest failed")
    cc = sim["crosscheck"]
    req(cc["int_abs_H2_phi_err"] < 1e-13, "C++17 int_abs_H2_phi mismatch")
    req(abs(cc["W1_over_dK_universal"] - ratio_ex) < 1e-13, "C++17 W1/dK mismatch")
    req(sim["summary"]["total_cert_fails"] == 0, "Simulation cert_fails != 0")
    req(sim["summary"]["global_max_dual_viol"] < 1e-9, "Simulation max_dual_viol too large")
    req(sim["summary"]["global_max_duality_gap"] < 1e-7, "Simulation max_duality_gap too large")

    # Check exact C++17 p_L cross-check vs T4
    if "d2_n01_L6" in t4["cases"]:
        p_py = float(t4["cases"]["d2_n01_L6"]["pL_hi"])
        p_cc = cc["p_L"]["n01_L6"]
        req(abs(p_py - p_cc) < 1e-13, f"p_L n01 L6 Py/C++ mismatch: {p_py} vs {p_cc}")
    if "d2_exp1_L8" in t4["cases"]:
        p_py = float(t4["cases"]["d2_exp1_L8"]["pL_hi"])
        p_cc = cc["p_L"]["exp1_L8"]
        req(abs(p_py - p_cc) < 1e-13, f"p_L exp1 L8 Py/C++ mismatch: {p_py} vs {p_cc}")

    # Check simulation c2 <= Theorem 2 exact upper bound (for ALL Exp(1) L=0 and Gam(2) L=0 runs!)
    for rk, rv in sim["runs"].items():
        if "_exp1_L0" in rk and rk.startswith("d2_"):
            req(rv["c2"] <= 1.0 + 5 * rv["se_c2"], f"Sim {rk} c2={rv['c2']} exceeds Thm2 UB 1.0")
        if "_gam2_L0" in rk and rk.startswith("d2_"):
            req(rv["c2"] <= 2.0 + 5 * rv["se_c2"], f"Sim {rk} c2={rv['c2']} exceeds Thm2 UB 2.0")

    # Audit checks
    calc = aud["checked_by_calculation"]
    n_flag = sum(1 for c in calc if c["flag"])
    req(aud["n_checked_by_calculation"] == len(calc), "Audit n_checked_by_calculation mismatch")
    req(aud["n_flagged"] == n_flag, "Audit n_flagged mismatch")
    req(aud["n_manual_reading_only"] == len(aud["manual_reading_only"]), "Audit manual count mismatch")

    return {"ok": len(errors) == 0, "errors": errors}


def verify_manifest(repo_root: pathlib.Path) -> dict:
    errors = []
    mf_path = repo_root / "manifest.json"
    if not mf_path.exists():
        return {"ok": False, "errors": ["manifest.json missing"], "count": 0}
    mf = json.loads(mf_path.read_text())
    listed = mf.get("files", {})
    actual = {}
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_root).as_posix()
        if rel.startswith(".git/") or rel == "manifest.json":
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        actual[rel] = h
    for rel, exp_h in listed.items():
        if rel not in actual:
            errors.append(f"missing file: {rel}")
        elif actual[rel] != exp_h:
            errors.append(f"sha256 mismatch: {rel}")
    for rel in actual:
        if rel not in listed:
            errors.append(f"unlisted file: {rel}")
    return {"ok": len(errors) == 0, "errors": errors, "count": len(listed)}


def scan_leaks_and_pyc(repo_root: pathlib.Path) -> dict:
    pyc_count = 0
    leak_hits = []
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_root).as_posix()
        if rel.startswith(".git/"):
            continue
        if rel.endswith(".pyc") or "__pycache__" in rel:
            pyc_count += 1
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf"):
            continue
        txt = p.read_text(errors="replace")
        for pat in LEAK_PATTERNS:
            if re.search(pat, txt):
                leak_hits.append((rel, pat))
    return {"pyc_count": pyc_count, "leak_hits": leak_hits}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "data_only":
        r = check_data_invariants(pathlib.Path(sys.argv[2]))
        print(json.dumps(r))
        sys.exit(0 if r["ok"] else 1)
    if mode == "manifest_only":
        r = verify_manifest(pathlib.Path(sys.argv[2]))
        print(json.dumps(r))
        sys.exit(0 if r["ok"] else 1)
    if mode == "leak_only":
        r = scan_leaks_and_pyc(pathlib.Path(sys.argv[2]))
        print(json.dumps(r))
        sys.exit(0 if (r["pyc_count"] == 0 and len(r["leak_hits"]) == 0) else 1)

    d_res = check_data_invariants(DATA)
    m_res = verify_manifest(REPO)
    l_res = scan_leaks_and_pyc(REPO)
    print(f"DATA_OK={d_res['ok']} ERRORS={len(d_res['errors'])}")
    for e in d_res["errors"]:
        print("  DATA_ERR:", e)
    print(f"MANIFEST_OK={m_res['ok']} COUNT={m_res['count']} ERRORS={len(m_res['errors'])}")
    for e in m_res["errors"]:
        print("  MAN_ERR:", e)
    print(f"PYC_COUNT={l_res['pyc_count']} LEAK_HITS={len(l_res['leak_hits'])}")
    for h in l_res["leak_hits"]:
        print("  LEAK:", h)
    ok = d_res["ok"] and m_res["ok"] and l_res["pyc_count"] == 0 and len(l_res["leak_hits"]) == 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
