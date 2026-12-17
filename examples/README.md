<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Examples

| File | What it shows | Run |
| --- | --- | --- |
| [tile_lowering.md](tile_lowering.md) | Lowering a tile copy and a `TileMMA` on SoftHier, NVIDIA sm90, AMD CDNA, Tensix and CPUs | read |
| [blocked_gemm.py](blocked_gemm.py) | A 2D-blocked float16 GEMM built from DaCe tile nodes, lowered to SoftHier | `python examples/blocked_gemm.py [out/gemm [check]]` |
| [tile_isa.py](tile_isa.py) | The same GEMM's copy and `TileMMA` answered on sm90, gfx942 and gfx90a | `python examples/tile_isa.py [target]` |
| [two_scopes.py](two_scopes.py), [two_scopes.yaml](two_scopes.yaml) | The quick start: per-scope code generation with `api.generate` | see the [README](../README.md#quick-start) |
| [reductions.py](reductions.py) | Reduction programs the tests generate code for | used by `tests/` |

Run each from the repository root with the checkout's environment (`uv sync --extra dev`).
