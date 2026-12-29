#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""32 adversarial math/code, -O/PYTHONOPTIMIZE, manifest SHA-256, leak, and C++17 tamper tests."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE", "0") not in ("", "0"):
    sys.exit(2)

REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = REPO / "data"
VERIFY = REPO / "scripts" / "verify_all.py"


def run_cmd(cmd, env=None):
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def expect_reject(name: str, ok: bool, detail: str = ""):
    if not ok:
        print(f"FAIL {name}: {detail}")
        sys.exit(1)
    print(f"PASS {name}")


def main():
    passed = 0
    base_env = dict(os.environ)
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"
    base_env.pop("PYTHONOPTIMIZE", None)

    def check_reject_script(name, args, env=None, code=2):
        nonlocal passed
        r = run_cmd([sys.executable, "-B"] + args, env=env or base_env)
        expect_reject(name, r.returncode == code, f"rc={r.returncode} out={r.stdout[:120]} err={r.stderr[:120]}")
        passed += 1

    # T01-T07: -O and PYTHONOPTIMIZE=1 refusals (must exit 2)
    check_reject_script("T01_verify_dashO", ["-O", str(VERIFY)], code=2)
    env_opt = dict(base_env); env_opt["PYTHONOPTIMIZE"] = "1"
    check_reject_script("T02_verify_PYTHONOPTIMIZE", [str(VERIFY)], env=env_opt, code=2)
    for idx, sc in enumerate(
        ["prove_theorem_1.py", "prove_theorem_2.py", "prove_theorem_3.py", "prove_theorem_4.py", "audit_literature.py"],
        start=3,
    ):
        check_reject_script(f"T{idx:02d}_{sc}_dashO", ["-O", str(REPO / "scripts" / sc)], code=2)

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)

        # T08-T11: Manifest SHA-256 tamper tests
        def fresh_repo(tag: str) -> pathlib.Path:
            dst = tmp / tag
            shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns(".git"))
            return dst

        r08 = fresh_repo("r08")
        p = r08 / "data" / "results_t1.json"
        p.write_text(p.read_text() + " ")
        res = run_cmd([sys.executable, "-B", str(VERIFY), "manifest_only", str(r08)], env=base_env)
        expect_reject("T08_manifest_flip_results_t1", res.returncode != 0); passed += 1

        r09 = fresh_repo("r09")
        p = r09 / "cpp" / "cross_check.cpp"
        p.write_text(p.read_text() + "\n//tamper\n")
        res = run_cmd([sys.executable, "-B", str(VERIFY), "manifest_only", str(r09)], env=base_env)
        expect_reject("T09_manifest_flip_cpp", res.returncode != 0); passed += 1

        r10 = fresh_repo("r10")
        (r10 / "extra_unlisted.txt").write_text("rogue")
        res = run_cmd([sys.executable, "-B", str(VERIFY), "manifest_only", str(r10)], env=base_env)
        expect_reject("T10_manifest_unlisted_file", res.returncode != 0); passed += 1

        r11 = fresh_repo("r11")
        (r11 / "data" / "saw_counts.json").unlink()
        res = run_cmd([sys.executable, "-B", str(VERIFY), "manifest_only", str(r11)], env=base_env)
        expect_reject("T11_manifest_missing_file", res.returncode != 0); passed += 1

        # Helper to mutate one JSON file in a fresh copy of data/
        def tamper_data(name: str, fname: str, mutator):
            nonlocal passed
            dd = tmp / name
            shutil.copytree(DATA, dd)
            jp = dd / fname
            obj = json.loads(jp.read_text())
            mutator(obj)
            jp.write_text(json.dumps(obj))
            res = run_cmd([sys.executable, "-B", str(VERIFY), "data_only", str(dd)], env=base_env)
            expect_reject(name, res.returncode != 0, f"unexpected pass: {res.stdout}")
            passed += 1

        # T12-T15: Theorem 1 tampers
        tamper_data("T12_t1_saw_mu_too_low", "results_t1.json", lambda o: o["saw_bounds"]["d2"].__setitem__("mu_ub_hi", "2.5"))
        tamper_data("T13_t1_dual_neg_c_del", "results_t1.json", lambda o: o["dual_certificate_explicit"]["d2_exp1"].__setitem__("c_del_lo", "-1e-60"))
        tamper_data("T14_t1_elig_base_ge1", "results_t1.json", lambda o: o["eligible_percolation_explicit"]["d2"]["n01"].__setitem__("decay_base_mu_sqrt_pL_hi", "1.05"))
        tamper_data("T15_t1_drop_admiss", "results_t1.json", lambda o: o["admissibility"].pop("gamma_k_1"))

        # T16-T19: Theorem 2 tampers
        tamper_data("T16_t2_lee_ratio", "results_t2.json", lambda o: o["lee_code_packing"]["d2"].__setitem__("improvement_factor", 9.9))
        tamper_data("T17_t2_exp_c2ub", "results_t2.json", lambda o: o["threshold_truncation_upper_bounds"]["exp1"].__setitem__("c2_ub_d2", 0.5))
        tamper_data("T18_t2_c2lb_neg", "results_t2.json", lambda o: o["forced_monomer_lower_and_anticoncentration"]["d2_exp1"].__setitem__("c2_lb_lo", "-0.01"))
        tamper_data("T19_t2_Cac_zero", "results_t2.json", lambda o: o["forced_monomer_lower_and_anticoncentration"]["d2_exp1"].__setitem__("C_ac_continuous_hi", "0.0"))

        # T20-T22: Theorem 3 tampers
        tamper_data("T20_t3_W1dK_bad", "results_t3.json", lambda o: o["stein_and_wasserstein"].__setitem__("W1_over_dK_universal_lo", "2.5"))
        tamper_data("T21_t3_stein_g_bad", "results_t3.json", lambda o: o["stein_and_wasserstein"].__setitem__("stein_g_sup_bound", 0.5))
        tamper_data("T22_t3_CBE_nan", "results_t3.json", lambda o: o["berry_esseen_eligible_shift_explicit"]["d2_n01_L4"].__setitem__("log10_C_BE", float("nan")))

        # T23-T26: Theorem 4 tampers
        tamper_data("T23_t4_n01_sign_flip", "results_t4.json", lambda o: o["cases"]["d2_n01_L20"].__setitem__("c3_interval", ["0.001", "0.002"]))
        tamper_data("T24_t4_gam2_sign_flip", "results_t4.json", lambda o: o["cases"]["d2_gam2_L44"].__setitem__("c3_interval", ["-4.5", "-3.5"]))
        tamper_data("T25_t4_n01_contains_zero", "results_t4.json", lambda o: o["cases"]["d2_n01_L20"].__setitem__("c3_interval", ["-0.001", "0.001"]))
        tamper_data("T26_t4_interval_too_narrow", "results_t4.json", lambda o: o["cases"]["d2_n01_L20"].__setitem__("rem_c3_hi", "100.0"))

        # T27-T29: Simulation tampers
        tamper_data("T27_sim_cert_fail", "sim_results.json", lambda o: o["summary"].__setitem__("total_cert_fails", 1))
        tamper_data("T28_sim_dual_viol", "sim_results.json", lambda o: o["summary"].__setitem__("global_max_dual_viol", 1e-3))
        tamper_data("T29_sim_selftest_false", "sim_results.json", lambda o: o["selftest"].__setitem__("pass", False))

        # T30: Audit tamper
        tamper_data("T30_audit_flag_count", "audit_report.json", lambda o: o.__setitem__("n_flagged", o["n_flagged"] + 1))

        # T31: Leak tamper
        r31 = fresh_repo("r31")
        (r31 / "leak_test.txt").write_text("leaked /" + "pscratch/sd/x/secret\n")
        res = run_cmd([sys.executable, "-B", str(VERIFY), "leak_only", str(r31)], env=base_env)
        expect_reject("T31_leak_path_rejected", res.returncode != 0); passed += 1

        # T32: C++17 non-bipartite odd torus rejection
        exe = tmp / "pc1531_cc"
        comp = run_cmd(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(REPO / "cpp" / "cross_check.cpp"), "-o", str(exe)])
        expect_reject("T32_compile_ok", comp.returncode == 0, comp.stderr)
        res = run_cmd([str(exe), "simulate", "2", "5", "exp1", "0.0", "10", "1"])
        expect_reject("T32_cpp_odd_torus_rejected", res.returncode != 0); passed += 1

    print(f"TAMPER_SUITE=PASS ({passed}/32)")


if __name__ == "__main__":
    main()
