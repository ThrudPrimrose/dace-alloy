# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Alloy-style execution-checked primitive lookup for the Kestrel MI300A causal benchmark.

Supports ``model``, ``limits``, ``lookup``, and ``ask`` with explicit constraint
rejections (swizzle mode, tile shape, blocking wait semantics).
"""

from __future__ import annotations

import argparse
import sys

RECORD_HEADER = "status: run | target: kestrel (mi300a, gfx942) | sdk: rocm-7.2 | fp_flags: -O3"

ROWS: dict[str, str] = {
    "copy": (
        f"{RECORD_HEADER}\n"
        "op: copy (global:f16:64x64 -> shared:f16:64x64:xor8)\n"
        "code:\n"
        "  kestrel_handle_t hA = kestrel_stage_tile(&sA, A, m0, k0, n, KESTREL_SWZ_XOR8, 0);\n"
        "  kestrel_handle_t hB = kestrel_stage_tile(&sB, B, k0, n0, n, KESTREL_SWZ_XOR8, 1);\n"
        "note: requires KESTREL_SWZ_XOR8 (0x5A) and 256 threads/block (4 Wave64s); transpose=1 stages row-major B."
    ),
    "wait": (
        f"{RECORD_HEADER}\n"
        "op: wait (on=stage)\n"
        "code:\n"
        "  (void)kestrel_sync_stage(hA);\n"
        "  (void)kestrel_sync_stage(hB);\n"
        "note: kestrel_sync_stage() blocks until staging completes and returns 1 (non-zero). "
        "NEVER poll its return value in a while loop (doing so deadlocks)."
    ),
    "mma": (
        f"{RECORD_HEADER}\n"
        "op: mma (shared:f16:64x64:xor8 x shared:f16:64x64:xor8 -> register:f32:64x64)\n"
        "code:\n"
        "  kestrel_mma_64x64(&acc, &sA, &sB, KESTREL_SWZ_XOR8);\n"
        "  __syncthreads();  // before overwriting sA/sB on the next k0 iteration\n"
        "note: initialize acc with kestrel_zero_acc(&acc); both operands must use KESTREL_SWZ_XOR8."
    ),
    "store": (
        f"{RECORD_HEADER}\n"
        "op: store (register:f32:64x64 -> global:f16:64x64)\n"
        "code:\n"
        "  kestrel_store_epilogue(&acc, C, D, m0, n0, n, 1.5f, 1.2f);\n"
        "note: writes D = alpha*acc + beta*C from the CDNA3 MFMA accumulator layout."
    ),
}


def answer_ask(op: str, swizzle: str, shape: str) -> tuple[int, str]:
    """Answer an ``ask kestrel <op>`` query with constraint rejections and nearest legal alternatives."""
    if op not in ROWS:
        legal = ", ".join(sorted(ROWS))
        return 1, f"kestrel {op}: infeasible (op): unknown operation; legal ops: {legal}"
    if op in ("copy", "mma") and swizzle and swizzle != "xor8":
        msg = (
            f"kestrel {op}: infeasible (layout): got swizzle={swizzle}; "
            "Kestrel tile hardware requires KESTREL_SWZ_XOR8 (xor8)\n"
            "  nearest: --swizzle xor8 --shape 64x64"
        )
        return 1, msg
    if op in ("copy", "mma", "store") and shape and shape not in ("64x64", "64x64x64"):
        msg = (
            f"kestrel {op}: infeasible (shape): got {shape}; native tile block is 64x64 (K step 64)\n"
            "  nearest: --shape 64x64 (loop over K in multiples of 64)"
        )
        return 1, msg
    return 0, ROWS[op]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Kestrel Alloy-style primitive lookup")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("model")
    sub.add_parser("limits")
    look = sub.add_parser("lookup")
    look.add_argument("op")
    ask = sub.add_parser("ask")
    ask.add_argument("op")
    ask.add_argument("--swizzle", default="xor8")
    ask.add_argument("--shape", default="64x64")
    args = parser.parse_args(argv[1:])

    if args.cmd == "model":
        print(
            "kestrel (MI300A gfx942 backend): global HBM -> shared kestrel_tile_buf_t (LDS, xor8) "
            "-> register kestrel_acc_t (4 Wave64s, 256 threads/block). "
            "Stage via kestrel_stage_tile, complete via blocking kestrel_sync_stage (returns 1, never poll), "
            "compute via kestrel_mma_64x64, store via kestrel_store_epilogue."
        )
        return 0
    if args.cmd == "limits":
        print(
            "kestrel limits: block_threads=256 (4 Wave64s), tile=64x64x64, "
            "shared_scratchpad=65536 B (64 KiB LDS per CU), swizzle=KESTREL_SWZ_XOR8 (0x5A)"
        )
        return 0
    if args.cmd == "lookup":
        code, out = answer_ask(args.op, "xor8", "64x64")
        print(out)
        return code
    code, out = answer_ask(args.op, args.swizzle, args.shape)
    print(out)
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
