<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Changelog

## 0.2.0 (2026-12-11)

- The source-form sweep axes are gone: DaCe extended removed the CPU codegen knobs (`heap_ptr_restrict`,
  `const_scalar_abi`, `scalar_decl`; spcl/dace#2837), so `[codegen.knobs]` left `configuration_matrix.toml`, CPU
  candidates no longer vary them, and the GPU `decl-late` / `decl-late_fused` candidates are dropped. Candidate names,
  render keys and builds carry no codegen parameters. `report.json` is schema 9 (builds lose `codegen_params`); this
  Alloy reads only schema 9 reports. Breaking for readers of older reports and for matrices with `[codegen.knobs]`.
- CI: stale paths after the layout move (the Tensix harness, the SoftHier table and the GVSoC patches in tests), and the
  simulator-timeout test waits for the killed process instead of reading `/proc` once.
- Layout: each target lives in `alloy/targets/<target>/`: its ISA rows module (`isa.py`), TOML tables and harness,
  and for the tile targets the DaCe lowering in `lower/` (importing it registers the library-node expansions).
  `alloy.softhiergen` is now `alloy.targets.softhier.lower`, `alloy.tensixgen` is `alloy.targets.tensix.lower`,
  `alloy.isa.{softhier,tensix,simt}` are `alloy.targets.<target>.isa`, `alloy.isa.tensix_{api,harness,kernels}` are
  `alloy.targets.tensix.{api,harness,kernels}`, `alloy.isa.softhier_harness` is `alloy.targets.softhier.harness`.
  The harness files are byte-identical, so every recorded verdict stays valid. Breaking for importers of the old
  module paths.

- isa tensix: the catalog note states the unpacker srcA format switch a kernel needs when it adds an f32 tile to a
  bf16 matmul (`copy_tile_to_dst_init_short_with_dt` before the copy, `mm_init_short_with_dt` before the next
  `matmul_tiles`); without it ttsim stops or the result is Inf. Both switches made 32 of 33 failing `e3_gemm`
  kernels pass on ttsim
- ask tensix: a math request without `max_ulp` returns the most accurate SFPI rung (the tile calls hold bf16), the
  tile call when `max_ulp` admits its recorded error, and `pow` composed from the rungs
- isa tiles: gfx942 and gfx90a tiles accept f16 accumulation (`--in f16 --acc f16`); `native_gpu` finds
  `amdgpu-arch` in the ROCm llvm bin when an image leaves it off `PATH` (an MI300A looked GPU-less)
- awareness: `--alloy-docs` (the docs tree plus the catalog page), scorer fixes from the human audit, Claude and
  OpenAI Responses clients; `latest_answers` reads gzipped answer files
- agents: the Kestrel accelerator harness, a scalar Graupel reference header, `tool-raw` and `tool-nocheck`
  configurations, `AGENT_SHARD` for the Tensix grader, and a docs-tool `read` of a directory lists it
- evaluate verify: a child returns its outputs as pickle protocol 5 out-of-band buffers, sent from the arrays'
  own memory; a plain send pickled one more full copy, which broke the child's memory cap at large sizes (ICON
  velocity tendencies: MemoryError in the reference, ending the per-scope search after one scope)
- profile mode resumes: compiles, linked programs and screened timings are reused when their inputs are unchanged;
  the screen runs in checkpointed rounds of 8 candidates (`screen_chunk`) and checks the deadline between rounds;
  `ALLOY_RESUME_DIR` keeps the bench plugin's search folder between runs
- evaluate timing: a stage whose reference fails at the size grown for the cache (a timeout, a crash) is timed at
  the largest preset instead of ending the search (ls3df_scf grew `Lb` 21 to 54 and timed out)
- frontend inputs: a manifest argument with a fixed value (graupel's `ivstart`) reaches the program as a symbol, as
  the bench binds it (the reference crashed on `Missing program argument "ivstart"`)

## 0.1.8 (2026-12-05)

- agents tensix: the grader owns the math fidelity and climbs LoFi, HiFi2, HiFi3, HiFi4 to the first that passes
  the bound, on the card and on ttsim (`grade_one`); a stock folder keeps its own fidelity
- isa tiles: 64-bit row offsets in the CPU, CDNA and Hopper `mma` tiles (`row * N` overflowed `int` past 2^31
  elements), and the CDNA and Hopper pipelines issue no first-stage load when K has no full block
- evaluate verify: an `exact` comparison also requires the same dtype (an int32 0 and a float32 0.0 compared equal)
- isa mathcheck: the ulp spacing at FLT_MAX/DBL_MAX is finite (it was INF, which graded any finite error as 0 ulp)
- isa mathkernels: a unary `+` literal is no longer negated; other unary operators and bools are refused
- heuristics ranges: sinh/cbrt and odd powers overflow to -inf below zero, log at 0 and log1p at -1 and sin/cos of an
  unbounded argument are unproven, inf - inf spans every value, contracts read negative exponents and negative upper
  bounds, and a tasklet the proof cannot read clears the ranges of what it writes
- heuristics predict: AArch64 `#imm` operands survive comment stripping, decimal displacements parse, and each
  rendered variant and tasklet source is computed once per sweep instead of once per build
- heuristics load: a map with a negative trip count counts zero iterations, and a team never divides by less than 1
- machine: sysfs cache sizes in M and G, `OMP_STACKSIZE` with a `B` suffix (`8MB`), `lscpu` under `LC_ALL=C`
- backend build: one rendered source is shared only between candidates of the same language; a scalar under a nested
  SVE map is refused too
- evaluate link: the link stub compiles to a temporary and renames, so concurrent builds never read a half object
- caching: the matrices, compiler banners (per compiler file: path, inode, size, mtime), verdict tables, Tensix
  API and fidelity tables, and CPU facts are read once per process (verdict caches clear when `verify` rewrites
  them); the source digest covers the ISA headers

## 0.1.7 (2026-12-04)

- isa tensix: one math fidelity rule, HiFi2, and HiFi3 for an f32 FPU multiply (`mul_tiles`, `matmul_tiles`); `ask`
  and `lookup` name it with each FPU row's error at LoFi, HiFi2, HiFi3 and HiFi4 on ttsim (tensix_fidelity.toml),
  the harness, build_check and the generated kernels run at it, and the agent SPEC states it; every row ran at
  HiFi4, and LoFi, tt-metal's default, misses the 1e-2 bound on every FPU product (f32 matmul 0.42)
- isa costs: llvm-mca rows for the rvv f16 rows (`test_every_row_with_a_mnemonic_has_a_cost` failed on 0.1.6's CI)
- isa rvv: f16 lanes (Zvfh, `-march=rv64gcv_zvfh`): load, store, broadcast, add, sub, mul, div, fma, min, max, sqrt, abs,
  neg, select and gen_mask at f16m1, run under qemu-riscv64 like the other RVV rows (`reverse __riscv_vfadd_vv_f16m1`
  was refused: the table had no f16 rows); qemu before 9 gets `x-zvfh=true`, since its `max` CPU leaves Zvfh off
- isa rvv: the widening forms are assists (vfwadd, vfwsub, vfwmul, vfwmacc, vfwnmacc, vfwmsac, vfwnmsac, vfwredusum;
  f16 into f32 and f32 into f64), and `reverse` answers them by mnemonic (`vfwmacc.vv`, `vfwmacc.vf`) and by intrinsic
  at any register group or scalar form (`__riscv_vfwadd_wf_f32m2`); an assist mnemonic with a dot (`vfwmacc.vv`) was
  never found
- isa softhier: math functions on f16 data (`ask softhier exp --x shared:f16:N`, `lookup softhier tanh f16`) answer
  `alloy_<fn>_f16`: the libm-free f32 rung on elements widened by the scalar core (Zfh), narrowed back; GVSoC Spatz
  has no vfwcvt/vfncvt, and the f16 answer was a refusal

## 0.1.6 (2026-12-04)

- isa: `lookup gfx90a mfma f64` (any GPU matrix lookup at f64) asks with an f64 accumulator (it asked f32 and was refused); `reverse` answers an RVV intrinsic at register group m2/m4/m8/mf2.. (`__riscv_vfmacc_vv_f32m2`) with its m1 row; `lookup softhier load_f16` / `alloy_store_f32` (a row's typed function name, 171 logged E3 requests) answers that row at that type
- isa remote: the abstract machine has a `remote` space, another core's, block's or cluster's scratchpad over the network on chip (`dsmem`/`distributed_shared` on sm90, `remote_l1`/`remote_cb` on tensix, `remote_tcdm` on softhier). SoftHier answers `copy` to or from another cluster (`remote_cid`), `broadcast` (`flex_dma_async_broadcast`) and f16 `reduce_add` (`flex_dma_async_reduction`) from rows that ran on GVSoC (38/38 programs, 16/16 planted faults caught, 2 of them new: swapped broadcast masks, max in place of add); a NoC `reduce_max` is refused because GVSoC's iDMA max reduction starts from 0 (all-negative elements came back 0; tests/test_isa_remote.py reproducer). Tensix answers `copy` (`noc_async_write` + semaphore) and `broadcast` (`noc_async_write_multicast`, larger corner first, which ttsim requires) from rows that passed bit-exact at f32 and bf16 on ttsim with tt-metal 0.8x and 0.63; a pull or a NoC reduction is refused with the read or gather-then-`add_tiles` fix. sm90 is refused with the cluster spelling (`map_shared_rank`, `ld.shared::cluster`, TMA multicast), CDNA and CPUs with why. `model` and model.md list the remote level
- isa tensix: the lt/gt/le/ge SFPU rows (pending since their versioned spellings) ran on ttsim 0.8x again, so Tensix lowering of comparisons works (tests/test_tensixgen.py was red on 50aff98); the 0.63 harness finds NoC coordinates without `worker_core_from_logical_core` and builds semaphores without `id`
- isa lookup: a GPU matrix instruction (`lookup cuda|hip|sm90|gfx942|gfx90a mma|wgmma|mfma <dtype>`) answers as the ask of a 64x64x64 shared-memory tile with an f32 accumulator, and a SoftHier math function (`lookup softhier exp f32`) as the ask of its libm-free RVV polynomial kernel (was a redirect, and "no SoftHier row" for 221 logged exp/math requests)
- isa reverse: an RVV scalar-operand instruction or intrinsic (`vfmacc.vf`, `vfadd.vf`, `__riscv_vfmul_vf_f32m1`) answers as its vector-vector row with the splat it stands for
- isa limits: `limits <target> [--static B] [--dynamic B]` (also `ask <target> limits`) gives the on-chip byte budgets a kernel must fit, each with its rule and source, and says by how many bytes a kernel is over (exit 2): sm90 48 KB static, 48 KB without and 227 KB with the opt-in; gfx942/gfx90a 64 KiB LDS per workgroup; SoftHier 1 MiB TCDM per cluster; Tensix 1,471,424 B of L1 for circular buffers and L1 buffers (measured on ttsim: the CB region starts at 101,440 B) and 32 CBs (E3: Tensix agents asked for circular-buffer memory and hit the L1 limit at CreateProgram)
- isa model: `model [<target>]` prints the abstract machine (global memory, `shared` scratchpad, vector and matrix units) with each target's spelling of every level, copy and wait; with a target only its column
- isa tensix: `reverse`/`assist` answer every tt-metal 0.63 compute and dataflow API call (486, alloy/isa/tensix_api063.toml from the v0.63.0 headers) with its signature, header and init; an unknown name gets the nearest names (E3: wrong-arity `matmul_tiles` and missing `*_init` compile errors)
- isa tensix: reduction answers print the `#define REDUCE_OP`/`REDUCE_DIM` lines the harness added silently; f32 transpose is refused (unpacker transpose is UndefinedBehavior on 0.63 under ttsim), bf16 is the checked form
- isa routing: `ask lookup ...`, `ask ops`, a bare target before an op, a unit name (`sfpu`) in the type slot, `lookup tensix copy`, `tile softhier`, `time softhier` and SoftHier SDK names in `reverse`/`assist` answer instead of printing usage (tests/test_isa_agent_requests.py: 10 logged E3 requests)
- agents/tensix/ttsim: grade.sh, trust.sh and test_e3_pipeline.sh find ttsim.sh when another job calls them and fail without writing a verdict when it is missing (a nested call wrote "no verdict" over graded episodes)
- agents: E3 v2 runs write under agents-v2 (ault) and alloy-e3-v2 (beverin); v1 data stays where it is
- agents: accel graupel grows to 2,949,120 cells (32,768 columns x 90 levels; 737,280 took 0.061 ms on GH200); a grade or baseline is 5 separate processes of 100 timed calls with every time kept under `runs` and `ms` the median of the run medians (was one process of 10 calls); vendor baselines time `max-autotune-no-cudagraphs` under their own graph capture and add FlashAttention candidates (SDPA flash backend, the flash-attn 3 and 2 packages)
- agents: the GH200, MI300A and AVX-512 E3 kernels run at 4096 (GEMM and dual GEMM 4096 x 4096 x 4096, attention 16 heads x 4096 x 64; was 2048, about 17 GFLOP a call, launch-bound on the GPUs); graupel stays at 737,280 cells; the 2048 accel episodes are rerun
- isa: `tile`, `ask` and `ask-all` take a target by its machine or toolkit name (`gh200`/`hopper`/`cuda` = `sm90`, `mi300a`/`cdna3`/`hip` = `gfx942`, `mi250x` = `gfx90a`, `blackhole` = `tensix`); `reverse` answers a PTX `wgmma.mma_async`/`mma.sync` or an AMD `__builtin_amdgcn_mfma_*`/`v_mfma_*` name with the `ask` that gives the checked kernel (E3: 16 `tile cuda`/`tile hip` requests and 39 GPU matrix names in `reverse` were refused)
- isa ask/tile sm90: an f16 or bf16 mma takes B as K rows of N (`b ...:row_major:b128`) through wgmma's transpose-B form (tnspB = 1, N-major 128B-swizzled descriptor, TMA boxes of 64 columns of N), in the 64x64, 128x128 and two-stage kernels; FP8 wgmma has no transpose-B form and is still refused with the Bt fix (E3: GH200 tool agents were refused a row-major B 107 times; all 24 programs, f16/bf16 x both B layouts x full, partial and two-stage tiles, matched the f64 reference exactly on a GH200)
- isa lookup: an intrinsic or SDK call in place of the op answers the row that spells it, announced on the first line (`lookup softhier flex_dma_async_1d` is `copy`, `lookup avx512 _mm512_add_pd` is `add` at f64; a call several ops spell is refused with those ops); a lookup without an element type lists the op's types instead of argparse's usage text, and a SoftHier copy, wait or barrier needs none; the SoftHier copy rows name the address forms (`local(offset)`, `remote_cid`, the kernel's `in0`..`out` plus a byte offset, `hbm_west`/`hbm_south`) (E3: 140 GPT-OSS lookups named `flex_dma_async_1d`, 240 left out the type, and bad DMA addresses crashed 43 kernels)
- isa ask: an operand may name its space as the target's own manual does (`tcdm`/`local`/`hbm` on softhier, `smem`/`gmem` on sm90, `lds`/`agpr` on CDNA, `cb`/`dram`/`dst` on tensix, `za` on sme, `zmm` on x86); the names are per target, since CUDA's local memory is not shared memory, and an unknown name lists the target's names for each space (E3: 57 of 60 Kimi and 16 of 19 GLM SoftHier tool episodes were refused `tcdm`, `hbm` or `local` first)
- isa tensix: `ask` answers in tt-metal 0.63, the Blackhole card's SDK (it answered 0.8x spellings): `mm_init` and 6-argument `matmul_tiles(..., false)`, `copy_tile_to_dst_init_short`, `where_fp32_tile` for f32 select; each answer names its `#include` lines and its kernel scaffolding (compute `namespace NAMESPACE { void MAIN }`, reader/writer `void kernel_main()` with `dataflow_api.h`); the lt/gt/le/ge binary SFPU rows say 0.63 has none; every 0.63 claim checked against the v0.63.0 tree
- docs-md: every packet opens with an index page (`docs-md-<packet>-00-index`) listing each page's sections from the source's outline with the line each starts on (the same in `skills/<name>.md` and `<name>/SKILL.md`); the PDF pages drop running headers and footers, Sphinx page-break marks and lost line-continuation arrows; the RVV page gets back its section headings, which the PDF hides as invisible text; the cover, contents, preface, notices and disclaimers are left out; ACLE splits at its real chapters (SVE, SME and Neon get their own pages: an inline code span and YAML comments had broken the split); the alloy-isa packet offers build_check beside the lookup (needs hpcagent-agent with build_check, bench 1.0.6)
- agents: E3 on the Swiss AI service for four models (agents/endpoints/swissai-{oss120b,qwen38,kimik31,glm53}.json, `agents/e3.sh softhier swissai`); 20 episodes a run (10 parallel requests per key, two runs on 4 keys); the job builds its venv before it sets the ETH proxy (PyPI answers only directly); a lost connection's retry line names its reason and each transcript turn is flushed when it ends
- SoftHier math answers fixed (10 of 35 were wrong on GVSoC): a math kernel's sign mask (`bits(-0.0)`) is an integer splat of its bit pattern, since under `-ffast-math` gcc merged a `-0.0` float splat with a `0.0` one and atan lost its sign; helpers/softhier_gvsoc_vx_scalar.patch makes GVSoC's vmv.v.x and vwadd(u)/vwsub(u).vx read the scalar copied when the core offloads them (they read the register when they ended, after the core had reused it: log, log2, log10 and pow splatted 0, and the integer sign mask came out 0); helpers/softhier_gvsoc_chaining.patch resolves a chained .vi/.vx/.vf operand at its own slot (found by reading the code); tests/test_isa_softhier.py runs every math answer at its recorded error, the operand-slot probes, and one assembly probe per GVSoC bug (a reused splat register, a load chained into .vi shifts, a whole-register move) on GVSoC
- agents: a throttled E3 run never ends: e3.sh's job stops its episodes 30 min before amdrtx's one-day limit and submits itself again while it finished an episode or waited on the service (each wait logged as `retry:`); a rerun skips finished episodes (run.json) and graded ones (verdicts written whole), restarts cut-short ones, and `RESUME=<run>` resubmits by hand; a refusal no wait cures (HTTP 400, a context overflow) ends the episode with its run.json; ault reaches the Swiss AI endpoint through proxy.ethz.ch; agents/smoke_endpoint.py is a scripted endpoint (first request 429) for an end-to-end launch check without tokens
- agents: hosted keys for E3 (endpoint.json `key_env`, `NAME*` = NAME and every NAME_<n>, a repeated key dropped, episode i on key i mod n); a refused or lost request (HTTP 429, 5xx, timeout) waits 30 s doubling to 240 s over its own failures (1x to 1.5x) and is sent again, never ending the episode; run.json records cached input tokens and the retries; e3.sh takes an endpoint .json, MODEL and REPEATS (default 20), runs from ault itself so the job inherits the keys, and runs the four E3 kernels on the patched SoftHier image within amdrtx's one-day limit
- ault jobs use every core they allocate: the SoftHier harness (`softhier verify`, `run_harness`) and image build default to the allocation (was 8 and 16 workers); gate/ault.sh runs one folder per core of a 32-core shared amdrtx job (was all at once on 8 cores, --mem=0); e3.sh and grade.sbatch leave the drained ault20 for amdrtx
- isa time: every repetition kept (21 per point, `Timed.samples`) and the median reported, for confidence intervals; SLEEF's vector calls timed at u1.0 and u3.5 beside libm and libmvec (`ALLOY_SLEEF_PREFIX`)
- isa ask: SoftHier math functions answer the most accurate libm-free RVV rung that builds under -ffast-math (log1p has none and is refused); GPU math functions without a row answer the vendor device-library call (f32/f64; f16 refused with the conversion); SoftHier sqrt/abs/neg with an operand no longer raise KeyError
- SoftHier image: GVSoC gains the RVV 1.0 whole-register moves vmv<nr>r.v (helpers/softhier_gvsoc_vmvnr.patch); GCC emits vmv1r.v for vector register copies and the unpatched model halted silently on it, so 34 of 35 SoftHier math kernels printed nothing
- SoftHier image: the vmv<nr>r.v patch targets GVSoC's timed RVV model (isa_rvv_timed.py, rv32v_timed.hpp), which SoftHier's Snitch cores (rv32imfdva) decode with; the first patch changed the untimed model they never load
- agents/softhier: the four E3 kernels as SoftHier tasks (e3/tasks.json: e3_gemm D = 1.5AB + 1.2C, e3_dual_gemm, e3_attention, e3_graupel on 1024 cells of the bench's atmosphere), with float64 references, scalar reference kernels (all four pass on GVSoC) and their baseline_ns

## 0.1.5 (2026-11-27)

- Pin the newest releases of our packages (456922c)
- isa: Request.bounded names the max_ulp/max_abs test, keeping thread_op at its complexity watermark (8fdf483)
- Remove the committed Tensix backend output (generated/), which no code reads, and ignore it (743eff6)
- agents: default E3 to 3 repeats and guard SoftHier run tool without image (56ec976)
- isa: check FIFO wait depth, layout index maps, SoftHier/Tensix def-use, and ask --max-abs (2696181)
- tests: drop two sweeps the mock-agent test already proves over stdio (23402c1)
- Pin the newest releases of our packages (a418868)
- inputs.closure_arrays: DaCe types resolver as always set; cast for the None it holds until a parse (pyright) (354ed94)
- alloy-mcp: every worker starts with MPI4PY_RC_INITIALIZE=0, set where run() spawns it, so an in-process caller's worker no longer stalls in MPI_Init either (35cb0b5)
- inputs.closure_arrays: the program's resolver is None until a parse, typed as the bench types it (pyright) (a1cfb2a)
- Release candidate fixes: sparse and closure inputs, manifest names, alloy-mcp MPI hang; tests marked, not skipped; slow gates sampled; mock-agent MCP test (0e57feb)
- Pin the newest releases of our packages (#12) (5416bbe)
- CI: run Alloy as an HPCAgent-Bench user plugin (09f98df)
- release_patch.sh: simpler (one credentials check, one temp dir, on_pypi and upload helpers, awk CHANGELOG insert); same behavior (canonical copy, dace-relayout 6ec9295) (b1c2df0)

## 0.1.4 (2026-11-25)

- Release candidate: prune and fuse tests, shorten CI, fresh docs (cd85e64)
- Tests, second pass: drop what a bigger test already proves (Tensix kernel-text tests ttsim runs; the 0.6x card spelling stays), reverse cases the exhaustive row tests cover, a CLI duplicate of the lookup refusal, a planted-row structure test its recorded run covers, and best/'s winner check test_api asserts; tag the df65f42 note and mod fixes as reproducers. 2018 -> 2000 cases (f7629e5)
- Tests: per-row gates check a fixed sample (helpers.sample; the verify CLIs check every row), cheap table checks folded into one test each, harness-text tests a planted-bug test already covers dropped, three duplicate refusal tests merged; reproducers carry a '# Reproducer:' line (tests/README.md); mypy: test_mcpserver imports Mode from alloy.report. 4206 -> 2018 cases (1e4c00f)
- Alloy as an MCP server: alloy-mcp (extra mcp) serves alloy_profile, alloy_speculative, alloy_reference, alloy_sweep and alloy_isa over stdio outside the bench; the judge and the server answer alloy_isa through alloy.isa.query (dca51e5)
- SIMT verdicts: the five f64 CUDA rows ran on an A100 (ault25) (4aa2d3d)
- SIMT verdicts: HIP rows ran on an MI50 (gfx906, ROCm 7.2); the five f64 rows (fma, reduce add/min/max, scan add) now run on hardware (94b15a2)
- AMD GPU detection falls back to rocminfo when amdgpu-arch prints nothing (ROCm 7.2 on an MI50); SIMT rows compile for the detected gfx target, not native (290a339)
- Fix CI lint: type the RVV compile flags and the move test's spaces; drop an unused test variable (0379427)
- Tensix tilize and untilize rows (design T5): tilize_block and pack_untilize_block, bit for bit on ttsim in f32 and bf16 against a face-permuting reference; ask inits a layout row once; the alloy-isa plugin skill names rvv (665c350)
- Complexity gate: the loop over a request's elements out of vector_op_1d (spanned) (af1d057)
- ask rvv (T7): RVV answers any length as a vsetvl loop; reductions and scans run their whole program under qemu-riscv64 (tail-undisturbed accumulator, scalar carry) (992b3f2)
- Complexity gate: Tensix op check, move bodies and move references out of answered, body and reference (a628ca6)
- Tensix load, store and transpose rows (T5): CB to DST and back by copy_tile and pack_tile (bit for bit on ttsim, f32 and bf16), transpose_tile per tt-metal version; ask answers CB-DST copies and the transpose op; tensix verify --ops records chosen rows (e488fcd)
- Math kernels fuse every product an addition takes, so each compiler and contraction flag computes the recorded rounding (review R3); records are the worst over gcc, clang, NEON, SVE and RVV, rounded up, and the gate holds them exactly on a prefix of the record's draws; RVV math kernels (293872a)
- f64 device rows (T9): fma, reduce_add/min/max and scan_add in double on CUDA and HIP; the check program runs a row in its own precision on inputs past float's digits (float mutants fail); CUDA rows run on an RTX 4050, HIP compiled for gfx90a and gfx942 (fefa85e)
- Answers over several registers run their whole program (review R12): a CPU reduction or scan hands out the N-element code with its combine, carry and SVE loop, and the check runs it against a scalar reference (planted wrong carries and combines fail); SVE min/max answers include math.h (e20e8a3)
- Tensix reductions (review R12, C14): the largest input sits at row 17, column 4 of the first tile, so a program that reduces only the last tile or a tile's first face fails its ttsim check (it sat in the last element, where those pass) (67389b7)
- SoftHier verdicts rerun on GVSoC after the NumPy NaN max/min fix (alloy 2c7f0de, ault 924422): 35/35 rows, 14/14 planted rows fail, identical to the 11-24 record (21268c6)
- GPU register rows over N elements (T3): lane rows run N / lanes times per lane on coalesced indices, warp reductions fold each lane first then reduce once; N a whole multiple of the warp, else refused with the multiples around it; a multi-warp scan refusal names the carry recipe (2c7f0de)

## Unreleased

- Alloy as an MCP server: `alloy-mcp` (extra `mcp`, module `alloy.mcpserver`) serves `alloy_profile`,
  `alloy_speculative`, `alloy_reference`, `alloy_sweep` and `alloy_isa` over stdio to any MCP client, outside
  HPCAgent-Bench. A program is a `@dace.program` (`file.py:function`) or a saved `.sdfg`; each code-generation call runs
  `api.generate` in a spawned process whose output goes to stderr, never into the protocol stream. The bench's judge
  and the server answer `alloy_isa` through one function (`alloy.isa.query`).
- `ask rvv`: RVV is an `ask` target. A request of any length answers as a `vsetvl` loop (every pass takes vl, the last
  is the tail); reductions and scans hand out and run their whole program under qemu-riscv64.
- Tensix tile moves and transpose (design T5): `copy` between a circular buffer (`shared`) and DST (`tile_register`)
  answers `copy_tile` or `pack_tile`, and `transpose` (a Tensix op) `transpose_tile` (`transpose_wh_tile` on 0.6x);
  all three run on ttsim in f32 and bf16, the moves bit for bit. `python -m alloy.isa.tensix verify --ops ...` runs
  only those rows and keeps the others' records.
- Tensix `tilize` and `untilize` rows (design T5): `tilize_block` turns a row-major 32x32 block in a circular buffer
  into a tile, `pack_untilize_block` a tile into a row-major block; each runs on ttsim in f32 and bf16 bit for bit,
  against a reference that permutes the tile's four faces, so a plain copy fails. `ask tensix tilize` answers one init
  and one call per tile.
- The alloy-isa plugin skill names the `rvv` target.
- Math kernels compute the same rounding under every compiler and flag (review R3): the renderer writes each product an
  addition takes as one fused instruction, within a statement and across them, so `-ffp-contract` and gcc versus clang
  no longer change a kernel's result. Records are the worst over gcc and clang on AVX2 and AVX-512, NEON, SVE and RVV
  under qemu, and every f32 input of the exhaustive kernels, rounded up; the gate holds a kernel to its record exactly
  (it allowed 1.5x) on a prefix of the record's draws. Up to 1.12x on 86 records, lower on 40.
- RVV math kernels: the 180 ladder kernels on RISC-V V 1.0 at LMUL 1 (`kernel rvv ...`), each within its record
  under qemu-riscv64.
- f64 device rows (design T9): `fma`, `reduce_add`, `reduce_min`, `reduce_max` and `scan_add` in double on CUDA and HIP,
  each checked on inputs with digits past float's (a row that rounds through float fails); each ran on hardware (CUDA on an A100, HIP on an MI50, gfx906).
- A CPU reduction or scan over several registers (any length on SVE) hands out the whole N-element program, the
  lane-wise combine, the carry and the `svwhilelt` loop included, and its check runs that program against a scalar
  reference with the extreme in the first, a middle and the last element (review R12); it checked one register only.
  SVE min and max answers name `<math.h>` for their `INFINITY`.
- Tensix reductions: the largest input sits inside the first tile (review R12).
- GPU register rows take N elements over one warp (T3): a lane row (`fma`, ...) runs N / lanes times per lane on
  coalesced indices `i = lane + j * lanes`; a warp reduction folds each lane's values first, then reduces once; N must
  be a whole multiple of the warp (32 on CUDA, 64 on CDNA), else refused with the multiples around it and a bounds-check
  fix. A scan over several warps is refused with the carry recipe (it named the reduction recipe).

## 0.1.3 (2026-11-25)

- Lookup layouts as index maps (dace-relayout >= 0.1.2, a new dependency): an operand's named layout and swizzle
  become relayout operations, and every layout check compares the index maps they give. Two spellings of one map are
  one layout: `b128` on 128-byte rows is `xor:8`, so gfx942 and gfx90a take it (the answer notes the rename), and sm90
  takes `xor:8` there. A 2-D operand may give any layout as relayout operations: `--<name>-layout '<JSON>'` in `ask`,
  `name_layout=<JSON>|@file` in `ask-all`; malformed operations, or ones that are not one-to-one, are Invalid.
- Lookup (owner rulings of 2026-11-25 on the design items): a CPU request with 2-D (or higher) data is answered as
  one run of its elements, row-major or column-major, and the answer says so; mixed layouts, and a scan over
  column-major data, are refused with a transpose fix. Tensix `reduce_add` and `reduce_max` take `dim=row|col|all`
  (`--dim` in `ask`): four new rows (`REDUCE_ROW`, `REDUCE_COL`), each checked on ttsim at f32 and bf16, and a
  planted row that reduces the wrong dimension fails (rel 1.0).
- Wrong results fixed. The Tensix SFPI exp rung saturates (inf above ln FLT_MAX, 0 below the smallest normal) where
  it overflowed the exponent field for |x| above about 87; the card checked it over [-100, 100] (max rel 1.19e-07,
  alloy-tenstorrent agents `8ec7b7d`), so its bound is 2.0 ulp. SoftHier's `max` and `min` (elementwise, with a
  scalar, and the reductions) return NaN for a NaN operand as NumPy does; Spatz's `vfmax` and `vfmin` returned the
  other operand. A NaN input reaches a SoftHier program as the quiet NaN (it was refused), and the gate's check
  (`alloy.gate.error`) takes NaN and inf as exact matches. Two gate cases: a max reduction over a NaN, and maximum
  and minimum with NaN.
- Tensix max reduction: the tiles fold with the SFPU `max` row, and the ttsim host takes the max of the partial
  tiles. The card's contract v2 host sums the partial tiles, so the card spelling refuses it.
- Tensix several outputs (ttsim): output k leaves through CB 16 + k, and the writer stores every output before one
  barrier. Whole rows as a tile: when every array's rows are K < 1024 elements, the tile is 1024 / K rows (still 1024
  consecutive elements). Gate case: two outputs over 8 x 256 rows. The CloudSC nests stay refused on Tensix:
  saturation needs more live tiles than one DST acquire holds, and liq_ice_frac and init are several tile bodies.
- One entry point to both tile backends: `alloy.tilelower.lower(sdfg, "softhier" | "tensix")` returns the generated
  sources; Tensix reads its task (inputs, output, map or reduce) off the SDFG. Both gates lower through it, and every
  gate program is byte-identical to before. The shared front refuses an extent shorter than the tile, which the
  vectorizer let through as one masked tile (Tensix then failed on `TileMaskGen`).

## 0.1.2 (2026-11-25)

- RISC-V V 1.0 joins the lookup as `rvv`: 86 rows over f64, f32, i64, and i32 (LMUL 1, `__riscv_` v1.0 spellings),
  the strip-mined `rvv_vsetvl` schedule with its skeleton, and llvm-mca costs on SiFive X280. Every row except the
  transcendentals runs under qemu-riscv64 at VLEN 256 against the scalar reference, as SVE runs under qemu-aarch64.
- `reverse` takes dotted RVV mnemonics (`vfmacc.vv`).
- SoftHier: Spatz rows for sub, div, min, max, neg, abs, sqrt, and reduce_min, checked on GVSoC with a planted wrong
  row each. softhiergen lowers `numpy.where` and comparisons (a compare into a bool tile, then a select, with a tile
  or a scalar arm; both scalar loops on the Spatz core, because GVSoC's Spatz model stops on mask instructions),
  `numpy.cumsum` (each cluster scans its share, then adds the allgathered totals of the clusters before it), and
  lengths 256 does not divide (the widest power-of-two tile that divides them, down to 16). int32 tiles pass the Spatz
  loops by cast (rv32 newlib's `int32_t` is `long`), and the image's compilers write temporaries in the bound folder
  (`verify --image` failed under a host `TMPDIR`).
- SoftHier waits complete their engine only (`alloy_wait_idma`, `alloy_wait_redmule`); the cluster barrier that lets
  other cores read is its own step (`barrier kind=cluster`), so an agent can overlap. The iDMA rows state the 16
  transfers in flight and that the wait completes all of them (no handle per transfer).
- `ask tensix copy`: whole float32 tiles between DRAM and a core's circular buffer, in tensixgen's reader and writer
  spelling, completed by `wait on=noc` (reads) or the new `wait on=noc_write` (writes).
- One gate for both tile backends (`alloy.gate`): the same NumPy cases, one check per element
  (`|out - ref| <= tol (|ref| + max |ref|)`, integers and bools exact) and a planted wrong program each. tensixgen
  runs the cases on ttsim (`python -m alloy.tensixgen.gate run`; the host takes a case's own inputs) and reports the
  cases it refuses; both backends share the front that fuses maps and vectorizes (`alloy.tilelower`). A Tensix sum
  reduction is recognized in any spelling of `a + b`.
- Tensix: compare rows (`lt`, `gt`, `le`, `ge`) and `select` (`where_tile`, float32), verified on ttsim; tensixgen
  lowers `numpy.where` and comparisons (bool tiles stay transient, a scalar arm becomes a filled tile), and the shared
  front simplifies the SDFG before fusing.
- Tests: dropped the profile-tool packet grade (14 min in CI); one speculative packet run checks the answer, the
  episode folder, and the grade; the speculative flavor runs on atax only; the intrinsic-tasklet smoke drops
  tsvc_2_vpv; one DaCe-backend test covers the build, its reuse, and a changed program (two sweeps for four).
- SoftHier: `numpy.exp` and `numpy.log` on float32 tiles lower to scalar loops on the Spatz core over the ladder's
  strict kernels (`dsh_ladder.c`, which the program folder carries; the link adds newlib's libm for the strict
  kernels' out-of-range path; rounding is one `fcvt.w.s` because newlib's `rintf` stops GVSoC). The gate gains
  softplus (correct on GVSoC, rel 3.2e-08).
- Tile backends share one front (`alloy.tilelower.front`: fuse, then vectorize) and one refusal class
  (`alloy.tilelower.Unsupported`, the base of softhiergen's `LoweringError` and tensixgen's `Refused`); a length the
  tile does not divide is refused alike on both. The front's simplify skips dead-dataflow elimination, which dropped
  the copy that fills a rooted collective's output (the gate's gather and reduce came out wrong).
- `docs/tile-backends.md` sets softhiergen and tensixgen side by side: the shared front and gate, the differences,
  what each refuses, and the known limits; `docs/softhiergen.md` follows the code again (front, compares, exp and log).
- CloudSC in the gate: float32 transcriptions of the saturation, liquid/ice fraction and init nests, on the bench
  initializer's draws against the bench's float64 NumPy reference (`alloy/softhiergen/gate/cloudsc.py`). Both gates
  read one case list (`programs.all_cases`). A specialized SDFG lowers on both backends (the front substitutes the
  specialized sizes, so the vectorizer leaves no size guard and SoftHier's tile width reads them); `numpy.full` (a
  constant TileGather) is a fill on both (Spatz `dsh_rvv_fill_*`, Tensix `fill_tile`). Tensix refuses the CloudSC
  nests: each writes several outputs, and contract v2 writes one.
- Tensix default collectives (`alloy/tensixgen/collectives.py`): `Bcast`, `Allgather`, `Gather`, `Scatter`, and
  `Alltoall` of the gate's in-kernel form, one dataflow kernel per rank that writes whole tiles over the NoC into the
  receiver's circular buffer and counts arrivals on a semaphore; `Bcast` multicasts. All five run correct on ttsim.
  Collectives that combine data are refused (they need the compute kernel). The gate's collective cases move one
  1024-float block per rank (was 256), one Tensix tile, so both backends run the same cases.
- Tensix data movement is copy, wait and sync nodes in the tile body (`alloy/tensixgen/movement.py`), the model of
  softhiergen and of DaCe's `InsertAsyncWaits`: the loads are copies in flight before one `NocWait`, a `Sync` per
  circular-buffer handoff, the store between a `Sync` and its `NocWait`. The reader and writer kernels are spelled
  from these nodes, and so are the default collectives' row load and store (their NoC writes between ranks stay the
  collective's own); every generated program is byte-identical to before.
- SoftHier: newlib's `expf` and `logf`, which the strict ladder kernels called outside their range, stop GVSoC like
  `rintf`; the ladder unit computes those values itself (exp(x/2)^2, log on x scaled by 2^-64 or 2^64). Two gate
  cases feed exp and log values beyond the kernels' range; both backends compute them correctly.
- CI: the Tensix rows run at their own dtypes (`tensix.row_dtypes`: select is float32 only); mypy and pyright clean.
- HPCAgent-Bench comes from its PyPI release (1.0.0), no longer from a git commit; `helpers/release_patch.sh`
  drops a git source of one of our packages instead of moving it to a tag, so pins name released versions.

## 0.1.1 (2026-11-24)

A fix to profile mode: a timing draw that crashed the reference program no longer loses the episode.

- Size presets carry the manifest's first `config` row (`K`): a kernel whose input initializer reads a config entry
  raised `KeyError: 'K'` at every timing draw (`ext_break_capture`, `fuse_move_ifs`, `versioned_distance_update`).
- The verifying child tells distinct outputs apart by a BLAKE2b digest read in place, not a joined byte copy of every
  output, which ran it out of its memory share at large sizes (`MemoryError`).
- When Alloy's timer raises, profile mode delivers the plain program and keeps the episode record, as it does when
  its pick grades slower. Before, the episode exited without a submission.

## 0.1.0 (2026-11-23)

The first release, published on PyPI as `dace-alloy`. The import name is `alloy`.

    pip install dace-alloy

Alloy runs on DaCe extended, published on PyPI as `dace-extended` (import name `dace`), which pip installs with it; a
checkout of https://github.com/ThrudPrimrose/dace-alloy installs the same release with `uv sync --extra dev`.

What it contains:

- Per-scope speculative code generation for DaCe programs (`alloy.api.generate`): Alloy outlines a program into
  scopes, renders each scope under the codegen knobs, compilers and FP levels of `configuration_matrix.toml`,
  verifies every candidate on fuzzed inputs, times the survivors, and links the best per scope into one program with
  a report (`report.json`, `report.md`).
- DaCe's build plugin `alloy-speculative`: set `compiler.build_plugin = alloy-speculative` and `sdfg.compile()` runs
  the per-scope selection; an SDFG with GPU device maps gets threadblock speculation (`alloy.gpu`).
- The machine-abstract math ISA (`python -m alloy.isa`): checked rows for AVX2, AVX-512, NEON, SVE and SME, CUDA and
  HIP device rows, sm90 and CDNA tile kernels, Tenstorrent Tensix and SoftHier rows, `llvm-mca` costs, and the `ask`
  and `ask-all` lookups an agent queries for a target's spelling of an operation.
- Code generation for Tenstorrent Tensix (`alloy.tensixgen`) and SoftHier v1 on GVSoC (`alloy.softhiergen`).
- The C front end (`alloy.frontend.cnumpy`): a C kernel plus a binding JSON to canonical NumPy and its SDFG.
- The HPCAgent-Bench plugin (`alloy.hb_plugin`, entry point `hpcagent_bench.plugins`), with its skills, prompts and
  tools.

Extras: `bench` (HPCAgent-Bench, for manifest inputs and the tolerance band), `nvgpu` and `amdgpu` (cupy), `softhier`
(the GVSoC launcher's Python packages), and `dev` for tests.
