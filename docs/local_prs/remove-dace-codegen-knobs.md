# Local PR: remove the deleted DaCe codegen knobs from the sweep

Branch: `cleanup/remove-dace-codegen-knobs` (at `8400b5a`, no migration
edits yet). This document is a proposal, not a finished change: the
migration is designed and evidenced below but **not implemented**.

## Why

`spcl/dace@extended` (PR
[#2837](https://github.com/spcl/dace/pull/2837), branch
`cleanup/extended-pruning`) removes the experimental CPU codegen knobs:

- `compiler.cpu.codegen_params.const_scalar_abi`
- `compiler.cpu.codegen_params.heap_ptr_restrict`
- `compiler.cpu.codegen_params.scalar_decl`
- the index-width params `index_ctype` and `loop_index_type`

`Config.set` writes without consulting the schema, so every remaining
consumer silently creates a no-op axis instead of pinning a real one.
Alloy must stop sweeping over axes the generator no longer has.

## Consumers (verified by grep, 2026-12-11)

| File | What it still does |
|---|---|
| `alloy/configuration_matrix.toml` | declares all three CPU source-form axes |
| `alloy/configuration_matrix.py:296` | `knobs=f.codegen.knobs` reads the matrix |
| `alloy/backend/candidates.py` | deleted CPU knobs still generate candidates and source identities (`RenderKey`, `one_factor_at_a_time`) |
| `alloy/backend/build.py` | `set_temporary("compiler","cpu","codegen_params", ...)` renders through the deleted axis; stores parameters in builds |
| `alloy/gpu_build.py` | exposes deleted `scalar_decl` GPU candidates (`hipcc_decl-late`, `hipcc_decl-late_fused`, `nvcc_decl-late`, `nvcc_decl-late_fused`) |
| `alloy/hb_plugin/adapter.py:598-601` | `rendered_form()` renders through the deleted `scalar_decl` setting |
| `alloy/hb_plugin/episode.py` | `axes()` names deleted axes |
| `samples/index_width/run.py:102-106` | obsolete consumer of already-removed index knobs |
| `README.md:67`, `docs/measurement.md`, `docs/related_work.md` | reference `scalar_decl` / `index_width` / `codegen_params` |
| `tests/test_build.py`, `tests/test_gpu_build.py` | assert candidate lists that include the deleted-axis candidates |
| cache identity | candidate names and `RenderKey` feed build/cache identity and must stay consistent after the axes go |

## Plan

1. Delete the axis declarations from `configuration_matrix.toml` and the
   `knobs` read in `configuration_matrix.py`.
2. Stop generating candidates and source identities over the removed axes
   in `candidates.py` (`RenderKey`, `one_factor_at_a_time`).
3. Remove the `set_temporary` codegen-param writes in `build.py`.
4. Drop the `scalar_decl` GPU candidates from `gpu_build.py`.
5. `adapter.py`: `rendered_form()` renders the form without the deleted
   axis; `episode.py`: drop removed axis entries from `axes()`.
6. Remove `samples/index_width` and update `README.md` and
   `docs/measurement.md`, `docs/related_work.md` so the prose does not
   reference deleted knobs (the measurement rules themselves stay).
7. Update the candidate-list assertions in `tests/test_build.py` and
   `tests/test_gpu_build.py` to the post-migration lists.
8. Keep build/cache identity consistent: candidate names and `RenderKey`
   must not change for candidates that remain.

## Status

Not implemented. Nothing in the table above has been edited; the branch is
`8400b5a` plus this document. Validation has not been attempted.

## How to finish

Work through the plan in order; every row of the table above is one commit.
Run `tests/test_build.py` and `tests/test_gpu_build.py` after each step
(`tests/helpers.py` provides `MATRIX`). The HPCAgent-Bench migration
(spcl/HPCAgent-Bench#310) is the template: remove the axis everywhere,
pin the post-removal shape with tests, and state why the axis is gone
in the prose that replaced it.
