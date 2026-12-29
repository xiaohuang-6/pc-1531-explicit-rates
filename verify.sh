#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Full clean self-verification suite for PC-1531.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# 1. Verify -O and PYTHONOPTIMIZE=1 are refused (exit 2)
set +e
python3 -O "$ROOT/scripts/verify_all.py" >/dev/null 2>&1; rc1=$?
PYTHONOPTIMIZE=1 python3 "$ROOT/scripts/verify_all.py" >/dev/null 2>&1; rc2=$?
set -e
if [ "$rc1" -ne 2 ] || [ "$rc2" -ne 2 ]; then
  echo "FAIL: -O/PYTHONOPTIMIZE refusal check rc1=$rc1 rc2=$rc2"
  exit 1
fi
echo "OPT_REFUSAL=PASS (rc1=$rc1, rc2=$rc2)"

# 2. Zero-warning ISO C++17 compile + selftest + crosscheck + SAW check
TMPBIN="$(mktemp -d)"
trap 'rm -rf "$TMPBIN"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror "$ROOT/cpp/cross_check.cpp" -o "$TMPBIN/pc1531_cc"
"$TMPBIN/pc1531_cc" selftest
"$TMPBIN/pc1531_cc" crosscheck > "$TMPBIN/cc_out.json"
"$TMPBIN/pc1531_cc" saw > "$TMPBIN/saw_out.json"
diff -u "$ROOT/data/saw_counts.json" "$TMPBIN/saw_out.json"
echo "CPP17_CROSSCHECK=PASS"

# 3. Deterministic check of theorems + audit (re-run into check mode & byte-compare)
python3 -B "$ROOT/scripts/verify_all.py"

# 4. 32 adversarial tamper tests
python3 -B "$ROOT/scripts/tamper_tests.py"

echo "VERIFY_SH=PASS"
