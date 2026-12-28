<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Examples

Install the checkout first with `uv sync --extra dev`. Run every example from the repository root.

| File | It shows | Run |
| --- | --- | --- |
| [two_scopes.py](two_scopes.py), [two_scopes.yaml](two_scopes.yaml) | how `api.generate` tunes two loop nests | the [quick start](../README.md#quick-start) |
| [tile_lowering.md](tile_lowering.md) | how each target runs a tile copy and a `TileMMA` | read it first |
| [blocked_gemm.py](blocked_gemm.py) | how to build a blocked float16 matrix product and lower it to SoftHier | `python examples/blocked_gemm.py [out/gemm [check]]` |
| [tile_isa.py](tile_isa.py) | how GPUs run the same copy and `TileMMA` | `python examples/tile_isa.py [target]` |
| [reductions.py](reductions.py) | reduction programs | the tests use them |
