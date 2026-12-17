<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# DaCe Alloy

Per-scope code generation backend for DaCe and execution-checked cross-ISA lookup. Alloy splits a DaCe SDFG into
scopes, sweeps candidate compilers, floating-point levels, loop tails, vector math libraries, and intrinsic renderings
per scope, verifies every candidate on fuzzed inputs, selects the best build (by timing or roofline prediction), and
links them into one compiled program with a structured report.

## Install

```bash
pip install dace-alloy          # imports as `alloy`; depends on `dace-extended` (`import dace`)
pip install 'dace-alloy[mcp]'   # standalone MCP server (`alloy-mcp`); add `bench` for manifests & profile mode
uv sync --extra dev             # checkout setup (CPU dev & test tools)
```

Optional extras: `bench` (HPCAgent-Bench manifests and tolerances), `mcp` (stdio MCP server), `nvgpu` / `amdgpu`
(device verification with CuPy), `dev`, `dev-nvidia`, `dev-amd`.

## Quick start

```python
import pathlib
from alloy import api
from alloy.frontend import inputs
from examples.two_scopes import two_scopes

manifest = inputs.load(pathlib.Path("examples/two_scopes.yaml"), "examples/two_scopes.py:two_scopes")
if __name__ == "__main__":  # worker processes re-import __main__
    result = api.generate(two_scopes.to_sdfg(), pathlib.Path("out"), manifest=manifest)
```

- **DaCe build plugin**: set `compiler.build_plugin = alloy-speculative` and call `sdfg.compile()` (no `__main__`
  guard needed).
- **MCP server**: `claude mcp add alloy -- alloy-mcp` exposes `alloy_profile`, `alloy_speculative`, `alloy_reference`,
  `alloy_sweep`, and `alloy_isa` over stdio.
- **HPCAgent-Bench plugin**: registered via `alloy/hb_plugin`.
- **Tile accelerators**: Alloy lowers the tile library nodes a DaCe transformation emits (see below).

## Lowering tile nodes

A `CopyLibraryNode` and a `TileMMA` from a DaCe transformation, lowered on SoftHier (the SDFG is rewritten):

```python
from alloy import tilelower
unit = tilelower.lower(sdfg, "softhier")   # copy: iDMA, TileMMA: RedMulE; C++ source
```

and answered on a GPU (NVIDIA TMA + `wgmma`, AMD LDS + MFMA, also Tensix, SME, AVX-512):

```python
from alloy.isa.ask import Operand, Request, ask_all
tile = Operand("shared", "f16", (64, 64), "row_major", "b128")
ask_all([Request("sm90", "copy", {"src": Operand("global", "f16", (64, 64)), "dst": tile}),
         Request("sm90", "mma", {"a": tile, "b": tile, "c": Operand("register", "f32", (64, 64))})])
```

Full sample: [examples/tile_lowering.md](examples/tile_lowering.md).

## Package layout

- `alloy/`: public API (`api.generate`), DaCe build plugin (`dace_backend`), GPU speculation/tuning (`gpu`,
  `gpu_build`), configuration matrix (`configuration_matrix.toml`), reporting (`report`), guidance (`guidance`),
  machine discovery (`machine`), tile lowering entry (`tilelower`), and MCP server (`mcpserver`).
- `alloy/frontend/`: scope outlining (`scopes`), manifest/derived inputs (`inputs`), control-flow trees (`tree`), and
  canonical C-to-NumPy lifting (`cnumpy`).
- `alloy/backend/`: candidate enumeration (`candidates`), compilation (`build`, `sweep`), checked intrinsic tasklets
  (`intrinsics`), and OpenMP runtime resolution (`runtime`).
- `alloy/evaluate/`: whole-program linking (`link`), isolated verification (`verify`), and A/B timing (`timing`).
- `alloy/heuristics/`: roofline prediction (`predict`), staged pruning (`prune`), register-pressure fission
  (`fission`), FP defaults (`fp`), and interval range proofs (`ranges`).
- `alloy/isa/`: execution-checked abstract math ISA (`python -m alloy.isa ...`) covering CPU SIMD (AVX2, AVX-512,
  NEON, SVE, RVV), Remez math kernels, `llvm-mca` costs, CUDA/HIP, Arm SME, Tensix, and SoftHier v1.
- `alloy/targets/`: target-specific ISA tables, harnesses, and DaCe tile lowering backends (`tensix`, `softhier`,
  `simt`).
- `docs/`: Sphinx reStructuredText documentation (`docs/index.rst`, built for Read the Docs).
- `examples/`: the quick start's `two_scopes.py`, test programs, and the tile-node samples ([examples/README.md](examples/README.md)).
- `samples/`, `tests/`: A/B studies and pytest suites.

## Documentation

Build the Sphinx docs locally (Read the Docs uses `.readthedocs.yaml` and `docs/conf.py`):

```bash
uv run --group sphinx sphinx-build -b html docs docs/_build/html
```

Key pages: [Design](docs/design.rst) · [ISA Lookup](docs/isa.rst) · [Measurement](docs/measurement.rst) ·
[Tile Backends](docs/tile_backends.rst) · [SoftHier Backend](docs/softhiergen.rst) · [API Reference](docs/api.rst) ·
[Related Work](docs/related_work.rst).

## Testing

```bash
uv run pytest -m "not icx" -n 3 --maxfail=10
```

Compiler, ISA, and simulator dependencies are pytest markers in `pyproject.toml`; deselect markers unavailable on the
local host.

## Extending Alloy

- **Compiler / FP / ISA / tail / vector math**: edit `alloy/configuration_matrix.toml` (and
  `alloy/configuration_matrix.py` only for new schema fields).
- **Sweep axis**: extend `Candidate` and `backend/candidates.py`, plus pruning rules in `heuristics/prune.py`.
- **ISA row / math kernel**: update `alloy/isa/intrinsics.toml` (or `alloy/isa/ops.py` for a new op) and verify via
  `python -m alloy.isa validate`; fit math kernels with `helpers/mathfit.py`.
- **Bench plugin / tools**: update `alloy/hb_plugin/` (`tools/alloy.py`, `routes/alloy.py`, `plugin.toml`).
