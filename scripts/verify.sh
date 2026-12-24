#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON=".venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "FAIL: .venv/bin/python not found. Run 'uv sync' first." >&2
  exit 1
fi

echo "==> [1/7] Verify read-only fail-closed primary-source data manifest"
"$PYTHON" scripts/fetch_data.py

echo "==> [2/7] Build raw ARM64+NEON Mach-O kernel & algorithm-matched C baselines"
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
echo "    nm -u: empty (zero imported symbols)"

codesign -vvv "$BIN"

DISASM="$(otool -tvj "$BIN")"
NEON_CNT="$(printf '%s\n' "$DISASM" | grep -cE '\.(2d|16b|4s)\b' || true)"
EOR_CNT="$(printf '%s\n' "$DISASM" | grep -c $'\teor\.16b\t' || true)"
X18_CNT="$(printf '%s\n' "$DISASM" | grep -cE '\b[xw]18\b' || true)"
BAD_CNT="$(printf '%s\n' "$DISASM" | grep -ciE '\.long|\tudf' || true)"
CNTPCT_CNT="$(printf '%s\n' "$DISASM" | grep -ci 'cntpct_el0' || true)"
CNTVCT_CNT="$(printf '%s\n' "$DISASM" | grep -ci 'cntvct_el0' || true)"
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
if (( CNTPCT_CNT != 0 || CNTVCT_CNT < 5 )); then
  echo "FAIL: timer register mismatch (CNTPCT_EL0=$CNTPCT_CNT, CNTVCT_EL0=$CNTVCT_CNT)" >&2
  exit 1
fi
ARITH_NEON=$(( NEON_CNT - EOR_CNT ))
echo "    otool -tvj: $NEON_CNT NEON ops ($ARITH_NEON arith/bit + $EOR_CNT eor.16b clears), $CNTVCT_CNT CNTVCT_EL0, 0 CNTPCT_EL0, 0 x18/w18, 0 invalid"

echo "==> [4/7] Run pytest verification suite (CMS zip parity, CC223, exit codes 1..7, NaN/OOM/manifest)"
.venv/bin/pytest -v tests/test_riskadjust.py

echo "==> [5/7] Run ruff static lint"
.venv/bin/ruff check silicon scripts tests

echo "==> [6/7] Verify live rebuilt binary SHA-256 digests & benchmark receipt integrity"
"$PYTHON" -c "
import hashlib, json, pathlib

def sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

d = json.loads(pathlib.Path('data/benchmark_results.json').read_text())
for k in ('arm64', 'neon_c', 'scalar_c'):
    rec = d['binaries'][k]
    p = pathlib.Path(rec['path'])
    assert p.exists(), f'missing binary {p}'
    live = sha256(p)
    assert live == rec['sha256'], f'SHA-256 mismatch for {k} ({p}): live={live} != json={rec[\"sha256\"]}'
    assert p.stat().st_size == rec['bytes'], f'size mismatch for {k}'

for wk, wd in d['workloads'].items():
    inp_p = pathlib.Path(wd['input_file'])
    assert sha256(inp_p) == wd['input_sha256'], f'input SHA-256 mismatch for {wk}'
    assert wd['speedups']['arm64_vs_scalar_c'] > 1.0, f'ARM64 did not beat Scalar-C on {wk}'
    for eng in ('arm64', 'neon_c', 'scalar_c'):
        assert wd['cntfrq_hz'][eng] > 0

for asset in ('assets/riskadjust_benchmark.png', 'assets/header.jpg'):
    assert pathlib.Path(asset).stat().st_size > 10_000, f'missing/small {asset}'
print('    live binary & input SHA-256 digests, receipts, and visual assets verified')
"

echo "==> [7/7] Hygiene audit (zero .github/workflows, zero private paths/emails across ALL tracked files)"
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows directory must not exist (local CI policy)" >&2
  exit 1
fi
"$PYTHON" -c "
import pathlib, re, subprocess, sys

# Scan EVERY git-tracked text file (including scripts/verify.sh, data/, pyproject.toml, LICENSE)
tracked = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, check=True).stdout.splitlines()
# Generic patterns built without embedding literal private hostnames or email handles
p_home = re.compile(r'([/]Users[/]|[/]home[/]|C:\\\\Users\\\\)')
p_email = re.compile(r'[A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail|icloud|protonmail)\.[A-Za-z]{2,}', re.I)
p_ts = re.compile(r'tail[0-9a-f]{4,}\.ts\.net|[~][/]dotfile[s]', re.I)

leaks = []
for rel in tracked:
    path = pathlib.Path(rel)
    if not path.is_file():
        continue
    raw = path.read_bytes()
    if b'\x00' in raw[:8192]:
        continue
    text = raw.decode('utf-8', errors='replace')
    for lno, line in enumerate(text.splitlines(), 1):
        for name, pat in (('home_path', p_home), ('personal_email', p_email), ('private_infra', p_ts)):
            if pat.search(line):
                leaks.append(f'{rel}:{lno} [{name}]: {line.strip()[:120]}')

if leaks:
    print('FAIL: private path/email/infra leak detected in tracked files:', file=sys.stderr)
    for item in leaks:
        print('  ' + item, file=sys.stderr)
    sys.exit(1)
print(f'    hygiene checks passed (0 workflows, 0 leaks across {len(tracked)} tracked files incl. verify.sh)')
"

echo "ALL VERIFICATION GATES PASSED 100%"
