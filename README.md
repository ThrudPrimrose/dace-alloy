<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# DaCe Alloy

Alloy generates fast code for each loop nest of a DaCe program. It works in five steps:

1. Alloy splits the SDFG into scopes. A scope is one top-level loop nest.
2. It builds each scope with many compilers, flags, math libraries and intrinsics.
3. It checks every build against a reference build.
4. It picks the fastest build, by timing or by prediction.
5. It links the picks into one program and writes a report.

Alloy also answers questions about instructions. It knows CPUs, GPUs and tile accelerators, and it runs the code it
answers with wherever the hardware or a simulator is available.

## Install

Pick one line:

```bash
pip install 'dace-alloy[bench]'           # everything
pip install 'dace-alloy[dace-extended]'   # tile lowering, reference builds, the ISA lookup
pip install 'dace-alloy[dace]'            # the ISA lookup and the C frontend, on spcl's DaCe
```

- `dace` and `dace-extended` install the same Python package. Never install both.
- `bench` adds HPCAgent-Bench. Alloy draws test inputs with it.
- `mcp` adds the MCP server. `nvgpu` and `amdgpu` add CuPy for GPU checks.
- Alloy names the missing extra when a feature needs one.

For a checkout, run `uv sync --extra dev`.

## Quick start

Run this from the repository root:

```python
import pathlib
from alloy import api
from alloy.frontend import inputs
from examples.two_scopes import two_scopes

manifest = inputs.load(pathlib.Path("examples/two_scopes.yaml"), "examples/two_scopes.py:two_scopes")
if __name__ == "__main__":  # worker processes import this file again
    result = api.generate(two_scopes.to_sdfg(), pathlib.Path("out"), manifest=manifest)
```

The manifest names the input sizes and the outputs to check. Read `out/report.md` first. `out/best/` holds the
sources and a `Makefile`.

## Other ways in

- **DaCe build plugin.** Set `compiler.build_plugin = alloy-speculative`, then call `sdfg.compile()`. It needs `bench`.
- **MCP server.** Run `claude mcp add alloy -- alloy-mcp`.
- **ISA lookup.** Run `python -m alloy.isa lookup avx512 add f64`.
- **Tile accelerators.** Call `alloy.tilelower.lower(sdfg, "softhier")` or `"tensix"`.
  [The walk-through](examples/tile_lowering.md) shows every target.

## Documentation

| Page | It answers |
|---|---|
| [Design](docs/design.rst) | How does Alloy build, check and pick code? |
| [ISA lookup](docs/isa.rst) | Which instruction do I need, and who checked it? |
| [Tile backends](docs/tile_backends.rst) | How do I lower a program to SoftHier or Tensix? |
| [SoftHier](docs/softhiergen.rst) | How does the SoftHier backend work inside? |
| [Measurement](docs/measurement.rst) | How do I compare two builds fairly? |
| [API](docs/api.rst) | Which functions can I call? |
| [Related work](docs/related_work.rst) | Which systems solve similar problems? |

## Repository

| Path | Contents |
|---|---|
| `alloy/api.py`, `alloy/dace_backend.py` | the entry points |
| `alloy/frontend/` | splits programs into scopes and draws inputs |
| `alloy/backend/` | creates candidates and builds them |
| `alloy/evaluate/` | verifies and times builds |
| `alloy/heuristics/` | prunes candidates and predicts speed |
| `alloy/isa/` | the instruction tables and `python -m alloy.isa` |
| `alloy/targets/` | the GPU, SoftHier and Tensix tables, and both tile backends |
| `alloy/gate/` | the test programs of both tile backends |
| `alloy/hb_plugin/`, `alloy/mcpserver.py` | the HPCAgent-Bench plugin and the MCP server |
| `agents/`, `evals/` | the agent studies and the skill page evals |

## Development

```bash
uv run pytest -m "not icx" -n 3 --maxfail=10   # skip the marks your machine cannot run
uv run --group sphinx --extra dace-extended sphinx-build -b html docs docs/_build/html
```

`pyproject.toml` lists the marks. [tests/README.md](tests/README.md) explains the test rules.

| To add | Edit | Then |
|---|---|---|
| a compiler, flag or math library | `alloy/configuration_matrix.toml` | run the tests |
| a sweep axis | `Candidate` in `alloy/backend/candidates.py` | add its pruning to `alloy/heuristics/prune.py` |
| an instruction | `alloy/isa/intrinsics.toml` | follow [Maintaining Tables](docs/isa.rst) |
