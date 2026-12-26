<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# DaCe Alloy

Per-scope code generation for DaCe, and an execution-checked cross-ISA lookup. Alloy splits an SDFG into scopes, builds
each scope under many compilers, flags, math libraries and intrinsic renderings, verifies every candidate, picks the
best by timing or by prediction, and links the picks into one program with a report.

## Install

```bash
pip install 'dace-alloy[bench]'           # everything: DaCe extended, and HPCAgent-Bench to draw inputs and verify
pip install 'dace-alloy[dace-extended]'   # DaCe extended: tile lowering, reference builds, the ISA lookup
pip install 'dace-alloy[dace]'            # spcl's DaCe: the ISA lookup and the C frontend
uv sync --extra dev                       # a checkout
```

Take one DaCe: `dace` and `dace-extended` install the same package. A feature that is not available names the extra it
needs. Further extras: `mcp` (the MCP server), `nvgpu` and `amdgpu` (GPU verification with CuPy).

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

- **DaCe build plugin** (needs `bench`): set `compiler.build_plugin = alloy-speculative` and call `sdfg.compile()`.
- **MCP server**: `claude mcp add alloy -- alloy-mcp`.
- **ISA lookup**: `python -m alloy.isa lookup avx512 add f64`.
- **Tile accelerators**: `alloy.tilelower.lower(sdfg, "softhier")` or `"tensix"`. The walk-through is
  [examples/tile_lowering.md](examples/tile_lowering.md).

## Where things are

| Path | Contents |
|---|---|
| `alloy/api.py`, `alloy/dace_backend.py` | the entry points: Python and DaCe's build plugin |
| `alloy/frontend/`, `backend/`, `evaluate/`, `heuristics/` | outlining, candidates and builds, verification and timing, prediction |
| `alloy/isa/` | the checked instruction tables and `python -m alloy.isa` |
| `alloy/targets/` | per target: ISA table, simulator harness, tile lowering |
| `alloy/gate/` | the programs both tile backends are tested on |
| `alloy/hb_plugin/`, `alloy/mcpserver.py` | the HPCAgent-Bench plugin and the MCP server |
| `agents/`, `evals/` | the agent studies, and the evals of the skill pages |

Documentation: [Design](docs/design.rst) · [ISA lookup](docs/isa.rst) · [Tile backends](docs/tile_backends.rst) ·
[SoftHier](docs/softhiergen.rst) · [Measurement](docs/measurement.rst) · [API](docs/api.rst) ·
[Related work](docs/related_work.rst)

## Development

```bash
uv run pytest -m "not icx" -n 3 --maxfail=10   # deselect the marks (pyproject.toml) this host lacks
uv run --group sphinx --extra dace-extended sphinx-build -b html docs docs/_build/html
```

- **Compiler, flag, ISA or math library**: edit `alloy/configuration_matrix.toml`.
- **Sweep axis**: extend `Candidate` in `backend/candidates.py`, and its pruning in `heuristics/prune.py`.
- **ISA row**: edit `alloy/isa/intrinsics.toml`, then run `python -m alloy.isa validate`.
