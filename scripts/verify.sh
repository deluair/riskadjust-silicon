#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON=".venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "FAIL: .venv/bin/python not found. Run 'uv sync' first." >&2
  exit 1
fi

echo "==> [1/7] Verify read-only primary-source data manifest"
"$PYTHON" scripts/fetch_data.py

echo "==> [2/7] Build raw ARM64+NEON Mach-O kernel & matched C baselines"
"$PYTHON" scripts/build_kernel.py
mkdir -p build
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra \
  baselines/c/riskadjust_c.c -lm -o build/riskadjust_c
clang -O3 -mcpu=native -Wall -Wextra \
  baselines/c/riskadjust_c_simd.c -lm -o build/riskadjust_c_simd

echo "==> [3/7] Hardened Mach-O binary audit (size <= 65,536 B, nm -u, codesign, otool)"
BIN="dist/riskadjust_arm64"
BIN_SIZE="$(stat -f%z "$BIN")"
if (( BIN_SIZE > 65536 )); then
  echo "FAIL: $BIN is $BIN_SIZE bytes (> 65,536 B limit)" >&2
  exit 1
fi
echo "    binary size: $BIN_SIZE bytes (<= 65,536 B)"

NM_OUT="$(nm -u "$BIN")"
if [[ -n "$NM_OUT" ]]; then
  echo "FAIL: undefined symbols found in $BIN: $NM_OUT" >&2
  exit 1
fi
echo "    nm -u: empty (zero libc/libm imports)"

codesign -vvv "$BIN"

DISASM="$(otool -tvj "$BIN")"
NEON_CNT="$(printf '%s\n' "$DISASM" | grep -cE '\.(2d|16b|4s)\b' || true)"
X18_CNT="$(printf '%s\n' "$DISASM" | grep -cE '\b[xw]18\b' || true)"
BAD_CNT="$(printf '%s\n' "$DISASM" | grep -ciE '\.long|\tudf' || true)"
if (( NEON_CNT < 40 )); then
  echo "FAIL: too few genuine NEON vector opcodes ($NEON_CNT)" >&2
  exit 1
fi
if (( X18_CNT != 0 )); then
  echo "FAIL: forbidden x18/w18 platform register usage ($X18_CNT)" >&2
  exit 1
fi
if (( BAD_CNT != 0 )); then
  echo "FAIL: invalid/unrecognized instructions in disassembly ($BAD_CNT)" >&2
  exit 1
fi
echo "    otool -tvj: $NEON_CNT NEON vector ops, 0 x18/w18, 0 invalid opcodes"

echo "==> [4/7] Run pytest verification suite (oracle parity, exit codes 1..6, TOCTOU/NaN/Inf)"
.venv/bin/pytest -v tests/test_riskadjust.py

echo "==> [5/7] Run ruff static lint"
.venv/bin/ruff check silicon scripts tests

echo "==> [6/7] Verify benchmark receipt & asset integrity"
"$PYTHON" -c "
import json, pathlib
d = json.loads(pathlib.Path('data/benchmark_results.json').read_text())
for k in ('arm64', 'neon_c', 'scalar_c'):
    assert len(d['binaries'][k]['sha256']) == 64, f'missing sha256 for {k}'
for wk, wd in d['workloads'].items():
    assert wd['speedups']['arm64_vs_neon_c'] > 1.0, f'ARM64 did not beat NEON-C on {wk}'
    for eng in ('arm64', 'neon_c', 'scalar_c'):
        assert wd['cntfrq_hz'][eng] > 0
for asset in ('assets/riskadjust_benchmark.png', 'assets/header.jpg'):
    assert pathlib.Path(asset).stat().st_size > 10_000, f'missing/small {asset}'
print('    benchmark_results.json & visual assets verified')
"

echo "==> [7/7] Hygiene audit (zero .github/workflows, zero private hostnames/emails)"
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows directory must not exist (local CI policy)" >&2
  exit 1
fi
if grep -rnE --exclude=verify.sh 'dulalm5|mm4|m4-|deluairbb@|gmail\.com|/Users/|dotfiles' \
     README.md silicon scripts baselines tests 2>/dev/null; then
  echo "FAIL: private path, hostname, or personal email leaked in tracked sources" >&2
  exit 1
fi
echo "    hygiene checks passed (0 workflows, 0 private leaks)"

echo "ALL VERIFICATION GATES PASSED 100%"
