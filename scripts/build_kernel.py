#!/usr/bin/env python3
"""Build dist/riskadjust_arm64 (raw Apple Silicon ARM64+NEON Mach-O executable)."""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from silicon.arm64 import build_riskadjust_machine_code
from silicon.macho import emit_macho_arm64


def main() -> int:
    machine_bytes, code_len = build_riskadjust_machine_code()
    out_path = REPO_ROOT / "dist" / "riskadjust_arm64"
    meta = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="riskadjust_arm64")
    if meta["bytes"] > 65_536:
        print(f"FAIL: binary size {meta['bytes']} exceeds 65,536 B budget", file=sys.stderr)
        return 1
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
