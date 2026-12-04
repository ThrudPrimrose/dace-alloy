# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs agent-written Tensix kernels (agents/submissions/<name>/{reader,compute,writer}.cpp, config.json) under the
fixed host contract of agents/SPEC.md on one core of the card, and prints one AGENT-VERDICT line per submission."""

import json
import math
import pathlib
import struct
import sys
import time
import traceback

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "rows"))
from tensix_harness import runtime_args, source_code, unpack_mode

ELEM_TILES, MM_TILES = 1024, 16  # 1,048,576 f32 elements; 512 x 512 matmul
ATTN_SEQ_TILES, ATTN_HEAD_TILES = 16, 2  # 512 x 64 attention
GRAUPEL_CELLS = 1024
OUT_CB = 16
E3_KINDS = frozenset({"gemm_epilogue", "dual_gemm", "attention", "graupel"})


#: The eval tasks (tasks.json + e3/tasks.json): name -> kind, inputs, output, program.
TASKS = {
    t["name"]: t
    for path in (HERE / "tasks.json", HERE / "e3" / "tasks.json")
    if path.exists()
    for t in json.loads(path.read_text())
}
#: What a task program's calls mean in the float64 reference and in ttnn's stock ops.
TORCH_CALLS = ("exp", "log", "sqrt", "sin", "cos", "tanh", "abs")


def evaluate(task: dict, arrays: dict, calls: dict):
    """The task's program over ``arrays`` with ``calls`` for its functions; the output's value."""
    scope = dict(calls) | dict(arrays)
    for line in task["program"]:
        target, expression = line.split(" = ", 1)
        scope[target] = eval(expression, {"__builtins__": {}}, scope)
    return scope[task["output"]]


def task_operands(task: dict):
    """Seeded inputs over each input's domain, as the card holds them (f32), and the float64 reference of the
    program on those f32 values (a reduction's is one value)."""
    import torch

    g = torch.Generator().manual_seed(1234)
    shape = (ELEM_TILES * 32, 32)
    xs = [(torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo).float().double()
          for _, lo, hi in task["inputs"]]  # fmt: skip
    calls = {name: getattr(torch, name) for name in TORCH_CALLS} | {"sum": torch.sum, "max": torch.max}
    return xs, evaluate(task, {n: x for (n, *_), x in zip(task["inputs"], xs)}, calls)


def kernel_of(name: str) -> str:
    for k in sorted(TASKS, key=len, reverse=True):
        if name.startswith(k):
            return k
    for k in (
        "fuse_diamond",
        "tsvc_2_s451",
        "transc_log_wide",
        "matmul",
        "probe_exp_wide",
        "probe_exp",
        "probe_log",
        "probe_div",
        "probe_sqrt",
    ):
        if name.startswith(k):
            return k
    raise ValueError(name)


def operands(kernel: str):
    import torch

    g = torch.Generator().manual_seed(1234)
    shape = (ELEM_TILES * 32, 32)
    if kernel == "fuse_diamond":
        a = torch.rand(shape, generator=g, dtype=torch.float64) * 4 - 2
        return [a], (a * a + 1) * (a * a - 1)
    if kernel == "tsvc_2_s451":
        b = (torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
        c = (torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
        return [b, c], torch.sin(b) + torch.cos(c)
    if kernel == "probe_exp_wide":  # exp past both ends of f32's range: overflow to inf, underflow to 0
        x = torch.rand(shape, generator=g, dtype=torch.float64) * 200 - 100
        return [x], torch.exp(x)
    if kernel == "probe_exp":  # exp alone, over the range a log's exp(y) step sees
        x = torch.rand(shape, generator=g, dtype=torch.float64) * 14 - 7
        return [x], torch.exp(x)
    if kernel == "probe_div":  # division alone, both operands over six decades
        a = 10.0 ** (torch.rand(shape, generator=g, dtype=torch.float64) * 6 - 3)
        b = 10.0 ** (torch.rand(shape, generator=g, dtype=torch.float64) * 6 - 3)
        return [a, b], a / b
    if kernel == "probe_sqrt":  # sqrt alone, over six decades
        x = 10.0 ** (torch.rand(shape, generator=g, dtype=torch.float64) * 6 - 3)
        return [x], torch.sqrt(x)
    if kernel in ("transc_log_wide", "probe_log"):
        x = 10.0 ** (torch.rand(shape, generator=g, dtype=torch.float64) * 6 - 3)
        return [x], torch.log(x)
    n = MM_TILES * 32
    a = (torch.rand((n, n), generator=g) * 2 - 1).to(torch.bfloat16)
    b = (torch.rand((n, n), generator=g) * 2 - 1).to(torch.bfloat16)
    return [a, b], a.double() @ b.double()


def bins(x0, diff, want) -> list[list[float]]:
    """Six bins of the first input by value: [low, high, max abs error, max rel error] each, 3 significant digits."""
    import torch

    order = torch.argsort(x0)
    rows = []
    for part in torch.tensor_split(order, 6):
        d, w = diff[part], want[part].abs().clamp_min(1e-30)
        rows.append(
            [
                float(f"{v:.3g}")
                for v in (x0[part].min().item(), x0[part].max().item(), d.max().item(), (d / w).max().item())
            ]
        )
    return rows


def judge_digest() -> str:
    """sha256 (12 hex) of what decides a verdict: this host, the job runner and the spec (fairness audit F16)."""
    import hashlib

    h = hashlib.sha256()
    for name in ("host.py", "job.py", "SPEC.md"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:12]


def stamps(folder: pathlib.Path) -> dict:
    """The judge's digest and the submission's run record (RUN.json: arm, model, tool commit, brief digest; F14)."""
    record = folder / "RUN.json"
    return {"judge": judge_digest(), "run": json.loads(record.read_text()) if record.exists() else None}


def grid_args(ttnn, values):
    """Runtime arguments: a list is core (0, 0)'s; a dict maps (x, y) to each core's list (0.6x: nested lists [x][y]
    over the grid, 0.8x: ``RuntimeArgs``)."""
    if isinstance(values, list):
        return runtime_args(ttnn, values)
    gx, gy = max(x for x, _ in values) + 1, max(y for _, y in values) + 1
    try:
        args = ttnn.RuntimeArgs()
    except AttributeError:
        return [[values.get((x, y), []) for y in range(gy)] for x in range(gx)]
    for (x, y), v in values.items():
        args[x][y] = v
    return args


def descriptor(ttnn, folder, cfg, core, cb_plan, tensors, out, reader_rt, writer_rt, compute_rt, sharded=frozenset()):
    """The program of the folder's three kernels on ``core`` (a range set): its circular buffers, compute config and
    arguments (one list for core (0, 0), or a dict per core). ``sharded`` holds the indices of L1-sharded inputs (and
    -1 for the output): their kernels address the core's shard directly, with no TensorAccessor arguments."""
    fmt = {"float32": (ttnn.float32, 4096), "bfloat16": (ttnn.bfloat16, 2048)}
    cbs = [
        ttnn.CBDescriptor(total_size=tiles * fmt[f][1], core_ranges=core,
                          format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=fmt[f][0], page_size=fmt[f][1])])
        for i, (tiles, f) in sorted(cb_plan.items())
    ]  # fmt: skip
    config = ttnn.ComputeConfigDescriptor()
    config.fp32_dest_acc_en = bool(cfg.get("fp32_dest_acc_en", True))
    config.math_approx_mode = bool(cfg.get("math_approx_mode", False))
    config.math_fidelity = getattr(ttnn.MathFidelity, cfg.get("math_fidelity", "HiFi2"))
    modes = [unpack_mode(ttnn).Default] * 32
    for i in cfg.get("unpack_to_dest_fp32", []):
        modes[int(i)] = unpack_mode(ttnn).UnpackToDestFp32
    config.unpack_to_dest_mode = modes
    src = source_code(ttnn)
    per_input = [
        a for k, x in enumerate(tensors) if k not in sharded for a in ttnn.TensorAccessorArgs(x).get_compile_time_args()
    ]
    out_args = [] if -1 in sharded else ttnn.TensorAccessorArgs(out).get_compile_time_args()
    kernels = [
        ttnn.KernelDescriptor(kernel_source=(folder / "reader.cpp").read_text(), source_type=src, core_ranges=core,
                              compile_time_args=per_input, runtime_args=grid_args(ttnn, reader_rt), config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=(folder / "writer.cpp").read_text(), source_type=src, core_ranges=core,
                              compile_time_args=out_args,
                              runtime_args=grid_args(ttnn, writer_rt), config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=(folder / "compute.cpp").read_text(), source_type=src, core_ranges=core,
                              compile_time_args=[], runtime_args=grid_args(ttnn, compute_rt), config=config),
    ]  # fmt: skip
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


#: The grader's fidelities, fewest FPU multiplier passes first.
LADDER = ("LoFi", "HiFi2", "HiFi3", "HiFi4")


def config_of(folder: pathlib.Path, fidelity: "str | None") -> dict:
    """The folder's config.json, its math_fidelity replaced by ``fidelity`` when the grader picks one."""
    cfg = json.loads((folder / "config.json").read_text())
    return cfg | ({"math_fidelity": fidelity} if fidelity else {})


def graded(dev, folder: pathlib.Path) -> dict:
    """An agent submission's verdict at the first fidelity of LADDER that passes (the grader picks the fidelity, as
    alloy hides it; the config's own is ignored), else its verdict at HiFi4. Stock, reference, probe and generated
    folders keep their config."""
    if folder.parent.name != "submissions":
        return run(dev, folder)
    for level in LADDER:
        verdict = run(dev, folder, level)
        if verdict["ok"]:
            break
    return {**verdict, "fidelity": level}


def run(dev, folder: pathlib.Path, fidelity: "str | None" = None) -> dict:
    import torch
    import ttnn  # pyright: ignore[reportMissingImports] -- only inside the tt-metal image

    kernel = kernel_of(folder.name)
    if kernel in TASKS:
        return task_run(dev, folder, TASKS[kernel], fidelity)
    cfg = config_of(folder, fidelity)
    xs, want = operands(kernel)
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    mem = ttnn.DRAM_MEMORY_CONFIG
    fmt = {"float32": (ttnn.float32, 4096), "bfloat16": (ttnn.bfloat16, 2048)}
    if kernel == "matmul":
        tensors = [
            ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem) for x in xs
        ]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([MM_TILES * 32] * 2), ttnn.float32, ttnn.TILE_LAYOUT, dev, mem)
        cb_plan = {0: (2, "bfloat16"), 1: (2, "bfloat16"), OUT_CB: (2, "float32")}
        t = MM_TILES
        reader_rt, writer_rt, compute_rt = (
            [t, t, t, *(x.buffer_address() for x in tensors)],
            [t * t, out.buffer_address()],
            [t, t, t],
        )
    else:
        tensors = [
            ttnn.from_torch(x.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
            for x in xs
        ]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(xs[0].shape)), ttnn.float32, ttnn.TILE_LAYOUT, dev, mem)
        cb_plan = dict.fromkeys(range(len(xs)), (2, "float32")) | {OUT_CB: (2, "float32")}
        reader_rt, writer_rt, compute_rt = (
            [ELEM_TILES, *(x.buffer_address() for x in tensors)],
            [ELEM_TILES, out.buffer_address()],
            [ELEM_TILES],
        )
    for extra in cfg.get("extra_cbs", []):
        cb_plan[int(extra["index"])] = (int(extra["tiles"]), extra["format"])
    program = descriptor(ttnn, folder, cfg, core, cb_plan, tensors, out, reader_rt, writer_rt, compute_rt)
    got = ttnn.to_torch(ttnn.generic_op([*tensors, out], program)).double()
    if kernel == "matmul":
        err = ((got - want).norm() / want.norm()).item()
        ok = math.isfinite(err) and err <= 1e-2
    else:
        x0 = xs[0].float().double().flatten()  # the input as the card saw it (f32)
        want = want.flatten() if kernel not in ("transc_log_wide", "probe_log") else torch.log(x0)
        want = torch.exp(x0) if kernel == "probe_exp" else want
        if kernel == "probe_exp_wide":  # the f32 result: inf past FLT_MAX, flushed to 0 below the smallest normal
            want = torch.exp(x0).float().double()
            want = torch.where(want.abs() < 1.1754943508222875e-38, torch.zeros_like(want), want)
        want = torch.sqrt(x0) if kernel == "probe_sqrt" else want
        got = got.flatten()
        diff = torch.where(torch.isinf(want) & (got == want), torch.zeros_like(want), (got - want).abs())
        over = diff - (1e-5 + 1e-3 * want.abs())
        excess = over.max().item()
        err = (diff / want.abs().clamp_min(1e-30)).max().item()
        ok = math.isfinite(excess) and excess <= 0
        at = int(over.argmax())
        extra = {
            "abs": diff.max().item(),
            "worst": [x0[at].item(), got[at].item(), want[at].item()],
            "bins": bins(x0, diff, want),
        }
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        ttnn.generic_op([*tensors, out], program)
        ttnn.synchronize_device(dev)
        times.append(time.perf_counter() - t0)
    return {
        "ok": bool(ok),
        "err": err,
        "ms": sorted(times)[2] * 1e3,
        **(extra if kernel != "matmul" else {}),
        **stamps(folder),
    }


#: fp32's unit roundoff: a reduction of N terms may also drift by FP32_EPS * sqrt(N) of its value (the bench's
#: reassociation allowance, hpcagent_bench.precision.accumulation_growth).
FP32_EPS = 2.0**-23


def verdict_of(task: dict, got, want) -> dict:
    """``got`` against the reference: |got - want| <= 1e-5 + 1e-3 |want| everywhere; a reduction's result is the
    float64 sum of its output, one partial-sum tile per core, with the bench's reassociation allowance on top."""
    import torch

    got, want = got.double().flatten(), torch.as_tensor(want, dtype=torch.float64).flatten()
    rtol = 1e-3
    if task["kind"] == "reduce":
        got = got.sum().reshape(1)  # every core's partial-sum tile
        rtol += FP32_EPS * math.sqrt(ELEM_TILES * 32 * 32)
    diff = (got - want).abs()
    excess = (diff - (1e-5 + rtol * want.abs())).max().item()
    err = (diff / want.abs().clamp_min(1e-30)).max().item()
    return {"ok": bool(math.isfinite(excess) and excess <= 0), "err": err, "abs": diff.max().item()}


def timed(call, dev) -> float:
    """Median of five runs in ms."""
    import ttnn  # pyright: ignore[reportMissingImports]

    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        call()
        ttnn.synchronize_device(dev)
        times.append(time.perf_counter() - t0)
    return sorted(times)[2] * 1e3


def e3_graupel_data() -> tuple[list[float], list[float]]:
    """Load the frozen 1,024-cell ICON graupel state (9 x 1024) and float64 reference rates (36 x 1024)."""
    local_dir = HERE / "e3"
    e3_dir = local_dir if (local_dir / "graupel_state.f32").is_file() else HERE.parents[1] / "softhier" / "e3"
    raw_state = (e3_dir / "graupel_state.f32").read_bytes()
    raw_ref = (e3_dir / "graupel_ref.f32").read_bytes()
    return (
        list(struct.unpack(f"<{len(raw_state) // 4}f", raw_state)),
        list(struct.unpack(f"<{len(raw_ref) // 4}f", raw_ref)),
    )


def e3_operands(kind: str):
    """Build inputs and float64 reference tensor for the four frozen Blackhole E3 tasks."""
    import torch

    g = torch.Generator().manual_seed(1234)
    n = MM_TILES * 32
    if kind == "gemm_epilogue":
        a = (torch.rand((n, n), generator=g) * 2 - 1).to(torch.bfloat16)
        b = (torch.rand((n, n), generator=g) * 2 - 1).to(torch.bfloat16)
        c = (torch.rand((n, n), generator=g) * 2 - 1).to(torch.float32)
        return [a, b, c], 1.5 * (a.double() @ b.double()) + 1.2 * c.double()
    if kind == "dual_gemm":
        a = (torch.rand((n, n), generator=g) * 2 - 1).to(torch.bfloat16)
        b = (torch.rand((n, n), generator=g) * 2 - 1).to(torch.bfloat16)
        d = (torch.rand((n, n), generator=g) * 2 - 1).to(torch.bfloat16)
        return [a, b, d], torch.cat([a.double() @ b.double(), a.double() @ d.double()], dim=0)
    if kind == "attention":
        seq, head = ATTN_SEQ_TILES * 32, ATTN_HEAD_TILES * 32
        q = (torch.rand((seq, head), generator=g) * 2 - 1).to(torch.bfloat16)
        k = (torch.rand((seq, head), generator=g) * 2 - 1).to(torch.bfloat16)
        v = (torch.rand((seq, head), generator=g) * 2 - 1).to(torch.bfloat16)
        scores = (q.double() @ k.double().T) / math.sqrt(head)
        weights = torch.softmax(scores, dim=-1)
        return [q, k, v], weights @ v.double()
    if kind == "graupel":
        state_vals, ref_vals = e3_graupel_data()
        state = torch.tensor(state_vals, dtype=torch.float32).reshape(9 * 32, 32)
        ref = torch.tensor(ref_vals, dtype=torch.float64).reshape(36 * 32, 32)
        return [state], ref
    raise ValueError(f"unsupported Blackhole E3 kind {kind!r}")


def e3_verdict(kind: str, got, want) -> dict:
    """Grade one Blackhole E3 task output against its float64 reference."""
    import torch

    got_d = torch.as_tensor(got, dtype=torch.float64)
    want_d = torch.as_tensor(want, dtype=torch.float64)
    if kind == "graupel":
        diff = (got_d.flatten() - want_d.flatten()).abs()
        excess = (diff - (1e-5 + 1e-3 * want_d.flatten().abs())).max().item()
        err = (diff / want_d.flatten().abs().clamp_min(1e-30)).max().item()
        return {"ok": bool(math.isfinite(excess) and excess <= 0), "err": err, "abs": diff.max().item()}
    bound = 2e-2 if kind == "attention" else 1e-2
    denom = max(want_d.norm().item(), 1e-30)
    err = ((got_d - want_d).norm() / denom).item()
    return {"ok": bool(math.isfinite(err) and err <= bound), "err": err}


def e3_graupel_ops(m, x: list) -> list:
    """The 36 graupel rate tiles (mg/kg/s) of ../../accel/ref/graupel_cell.h as an elementwise op composition.

    ``m`` is ``ttnn`` or ``torch``: both name these ops alike, so torch checks the composition off the card. Each C
    branch is a ``where`` over both values. ``x`` holds the nine state tiles p, rho, t, qv, qc, qi, qr, qs, qg.
    """
    add, sub, mul, div, exp, where = m.add, m.subtract, m.multiply, m.divide, m.exp, m.where
    gt, lt, le, both = m.gt, m.lt, m.le, m.logical_and

    def pw(a, e: float):
        """a ** e: ttnn 0.63 (the card's) raises TT_FATAL "works for positive exponents only" on e < 0."""
        return m.reciprocal(m.pow(a, -e)) if e < 0 else m.pow(a, e)

    def lo(a, b):
        return where(lt(a, b), a, b)

    def hi(a, b):
        return where(gt(a, b), a, b)

    def rsub(s: float, a):
        return m.rsub(a, s)

    def over(s: float, a):
        return mul(m.reciprocal(a), s)

    def zero(a):
        return mul(a, 0.0)

    tm, rv_, qmin, ams, v0s, tx, dt, nc = 273.15, 461.51, 1.0e-15, 0.069, 25.0, 3339.5, 30.0, 1.0e8
    p, rho, t, qv, qc, qi, qr, qs, qg = x
    has_s, has_i, has_g, has_c, has_r = gt(qs, qmin), gt(qi, qmin), gt(qg, qmin), gt(qc, qmin), gt(qr, qmin)
    sig, cold = gt(hi(hi(qs, qi), qg), qmin), lt(t, tm)
    cold_sig = both(cold, sig)
    rho_t = mul(mul(rho, t), rv_)

    def qsat(a: float, b: float):
        return div(mul(exp(div(mul(sub(t, tm), a), sub(t, b))), 610.78), rho_t)

    qvsi = qsat(21.875, 7.66)
    dvsw, dvsi = sub(qv, qsat(17.269, 35.86)), sub(qv, qvsi)
    dvsw0 = sub(qv, over(610.78 / (rv_ * tm), rho))
    # snow number and slope
    tc = sub(hi(lo(t, tm), tm - 40.0), tm)
    alf = exp(mul(add(mul(add(mul(tc, 3.27e-4), 5.45e-2), tc), -1.65), 2.3025851))
    bet = add(mul(add(mul(tc, 9.6e-5), 1.19e-2), tc), 1.42)
    base = div(mul(add(qs, 2.0e-6), rho), ams)
    n0s = div(mul(exp(mul(m.log(base), rsub(4.0, mul(bet, 3.0)))), 13.5), mul(mul(alf, alf), alf))
    y = mul(exp(mul(tc, -0.107)), 13.5 * 5.65e5)
    ns = where(has_s, lo(lo(mul(y, 1.0e2), 1.0e9), hi(hi(mul(y, 0.5), 1.0e6), n0s)), 8.0e5)
    slope = where(has_s, pw(div(mul(ns, ams * 2.0), mul(qs, rho)), 1.0 / 3.0), 1.0e10)
    # ice number, mass, sticking, deposition factor
    ni = div(lo(mul(exp(mul(rsub(tm, t), 0.304)), 5.0), 250.0e3), rho)
    mi = hi(lo(div(qi, ni), 1.0e-9), 1.0e-12)
    stick = hi(hi(lo(exp(mul(sub(t, tm), 0.09)), 1.0), 0.075), mul(sub(t, tm - 85.0), 3.5e-3))
    xx = mul(pw(t, 0.94), 2.22e-5 * tm**-1.94 * 101325.0 / 287.04)
    a_eta = 2.8345e6 * 2.8345e6 / (2.40e-2 * rv_)
    eta = where(cold_sig, div(xx, add(div(mul(mul(xx, qvsi), a_eta), mul(t, t)), 1.0)), 0.0)
    # vapour <-> ice
    vi = mul(mul(mul(mul(eta, 4.0 * 0.19740230), rho), mul(qi, pw(mi, -0.67))), dvsi)
    vi = where(gt(vi, 0.0), lo(vi, div(dvsi, dt)), hi(hi(vi, div(dvsi, dt)), div(qi, -dt)))
    vi = where(has_i, vi, 0.0)
    ice_dep = where(cold_sig, lo(hi(vi, 0.0), div(dvsi, dt)), 0.0)
    ci = where(both(has_c, lt(t, tm - 37.0)), div(qc, dt), 0.0)
    ci = where(both(has_i, gt(t, tm)), div(qi, -dt), ci)
    # cloud -> rain
    tau = hi(lo(rsub(1.0, div(qc, add(qc, qr))), 0.90), 1.0e-30)
    phi = pw(tau, 0.68)
    omp = rsub(1.0, phi)
    phi = mul(mul(mul(phi, 6.00e2), mul(omp, omp)), omp)
    qq = div(mul(qc, qc), nc)
    rt = div(tau, add(tau, 5.0e-5))
    rt2 = mul(rt, rt)
    one_tau = rsub(1.0, tau)
    auto = mul(mul(qq, qq), add(div(phi, mul(one_tau, one_tau)), 1.0))
    accr = mul(mul(qc, qr), mul(rt2, rt2))
    to_rain = add(mul(auto, 9.44e9 / (20.0 * 2.60e-10) * 4.0 * 6.0 / 9.0), mul(accr, 5.25))
    riming_c = gt(t, tm - 37.0)
    to_rain = where(both(gt(qc, 1.0e-6), riming_c), to_rain, 0.0)
    rime_s, rime_g = both(gt(lo(qc, qs), qmin), riming_c), both(gt(lo(qc, qg), qmin), riming_c)
    to_snow = where(rime_s, mul(mul(mul(ns, qc), pw(slope, -3.5)), 2.61 * 0.9 * v0s), 0.0)
    to_graupel = where(rime_g, mul(mul(qc, pw(mul(qg, rho), 0.94878)), 4.43), 0.0)
    # rain -> vapour
    tw, qrr = sub(t, tm), mul(qr, rho)
    evap_max = div(mul(add(mul(add(mul(tw, 1.111e-4), -0.0163), tw), 0.61), mul(dvsw, -1.0)), dt)
    rv = mul(mul(add(mul(pw(qrr, 0.16667), 19.0621), 1.0), mul(dvsw, -1.536e-3)), pw(qrr, 0.55555))
    sub_sat = le(add(dvsw, qc), 0.0)
    rv = where(both(has_r, sub_sat), lo(rv, evap_max), 0.0)
    # rain -> graupel
    tfrz_rain = tm - 2.0
    frz = mul(sub(exp(mul(rsub(tfrz_rain, t), 0.66)), 1.0), mul(pw(qrr, 1.75), 9.95e-5))
    frz = where(m.logical_or(sub_sat, gt(qr, mul(qc, 0.1))), frz, 0.0)
    rg = where(le(t, tm - 37.0), div(qr, dt), frz)
    rg = where(both(has_r, lt(t, tfrz_rain)), rg, 0.0)
    rim = mul(mul(div(qi, mi), pw(qrr, 1.625)), 1.24e-3)
    rg = add(rg, where(both(gt(lo(qi, qr), qmin), gt(qs, 1.0e-7)), rim, 0.0))
    # ice -> snow, nucleation
    b = 2.0 / 3.0
    dep = mul(hi(ice_dep, 0.0), over(b, sub(pw(over(3.0e-9, mi), b), 1.0)))
    agg = mul(stick, add(mul(hi(qi, 0.0), 1.0e-3), mul(mul(mul(qi, ns), pw(slope, -3.5)), 2.61 * v0s)))
    deposition = where(has_i, add(dep, agg), 0.0)
    het = m.logical_or(both(lt(t, tm - 25.0), gt(dvsi, 0.0)), both(le(t, tm - 6.0), has_c))
    nucleation = where(both(le(qi, qmin), het), div(lo(mul(ni, 1.0e-12), hi(dvsi, 0.0)), dt), 0.0)
    # ice -> graupel, snow -> graupel
    ig = where(both(has_i, has_g), mul(mul(stick, qi), mul(pw(mul(rho, qg), 0.94878), 2.46)), 0.0)
    ig = add(ig, where(both(has_i, has_r), mul(mul(qi, pw(qrr, 0.875)), 1.72), 0.0))
    sg = where(rime_s, mul(mul(qc, pw(mul(qs, rho), 0.75)), 0.5), 0.0)
    # melting
    melts = gt(t, hi(rsub(tm, mul(dvsw0, tx)), tm))
    dt_melt = add(sub(t, tm), mul(dvsw0, tx - 389.5))
    qsr, qgr = pw(mul(qs, rho), 0.8), pw(mul(qg, rho), 0.6)
    sr = where(both(melts, has_s), mul(mul(add(over(79.6863, p), 0.612654e-3), dt_melt), qsr), 0.0)
    gr = where(both(melts, has_g), mul(mul(add(over(12.31698, p), 7.39441e-5), dt_melt), qgr), 0.0)
    # vapour <-> snow, vapour <-> graupel
    warm_branch = gt(t, rsub(tm, mul(dvsw0, tx)))
    c = mul(mul(div(mul(ns, eta), rho), 4.0), add(mul(pw(slope, -0.75), 0.4182 * 1195.2286), 1.0))
    c = div(mul(c, dvsi), add(mul(slope, slope), 1.0e-15))
    c = where(gt(c, 0.0), lo(c, sub(div(dvsi, dt), ice_dep)), c)
    c = where(le(qs, 1.0e-7), lo(c, 0.0), c)
    w_warm = mul(mul(add(over(31282.3, p), 0.241897), lo(dvsw0, 0.0)), qsr)
    w_cold = mul(mul(add(mul(p, -0.146293e-6), 0.28003), dvsw), qsr)
    vs = where(has_s, hi(where(cold, c, where(warm_branch, w_warm, w_cold)), div(qs, -dt)), 0.0)
    w_warm = mul(mul(add(mul(p, -7.86703e-7), 0.153907), lo(dvsw0, 0.0)), qgr)
    w_cold = mul(mul(add(mul(p, -4.7524e-8), 0.0418521), dvsw), qgr)
    c = mul(mul(add(add(add(mul(t, -0.00152398), 0.398561), over(2554.99, p)), mul(p, 2.6531e-7)), dvsi), qgr)
    vg = where(has_g, hi(where(cold, c, where(warm_branch, w_warm, w_cold)), div(qg, -dt)), 0.0)
    # 36 rates: index 6 * from + to over R I S G C V
    rates = [zero(t)] * 36
    rates[4 * 6 + 0] = where(cold, to_rain, add(add(to_rain, to_snow), to_graupel))
    rates[0 * 6 + 5] = rv
    rates[4 * 6 + 1], rates[1 * 6 + 4] = hi(ci, 0.0), mul(lo(ci, 0.0), -1.0)
    rates[4 * 6 + 2], rates[4 * 6 + 3] = where(cold, to_snow, 0.0), where(cold, to_graupel, 0.0)
    rates[5 * 6 + 1] = add(where(cold_sig, hi(vi, 0.0), 0.0), where(cold, nucleation, 0.0))
    rates[1 * 6 + 5] = where(cold_sig, mul(lo(vi, 0.0), -1.0), 0.0)
    for k, v in ((1 * 6 + 2, deposition), (1 * 6 + 3, ig), (2 * 6 + 3, sg), (0 * 6 + 3, rg)):
        rates[k] = where(cold_sig, v, 0.0)
    rates[5 * 6 + 2], rates[2 * 6 + 5] = where(sig, hi(vs, 0.0), 0.0), where(sig, mul(lo(vs, 0.0), -1.0), 0.0)
    rates[5 * 6 + 3], rates[3 * 6 + 5] = where(sig, hi(vg, 0.0), 0.0), where(sig, mul(lo(vg, 0.0), -1.0), 0.0)
    rates[2 * 6 + 0], rates[3 * 6 + 0] = where(sig, sr, 0.0), where(sig, gr, 0.0)
    return [mul(r, 1.0e6) for r in rates]


def e3_stock_run(dev, kind: str) -> dict:
    """Stock ``ttnn`` operator baseline for the frozen Blackhole E3 tasks (GEMM, Dual-GEMM, Attention, and graupel as
    the op composition of :func:`e3_graupel_ops`)."""
    import torch
    import ttnn  # pyright: ignore[reportMissingImports]

    xs, want = e3_operands(kind)
    mem = ttnn.DRAM_MEMORY_CONFIG
    if kind == "graupel":
        tiles = [
            ttnn.from_torch(tile, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
            for tile in xs[0].reshape(9, 32, 32)
        ]

        def call():
            return ttnn.concat(e3_graupel_ops(ttnn, tiles), dim=0)

        got = ttnn.to_torch(call())
        return {**e3_verdict(kind, got, want), "ms": timed(call, dev), "stock": True}
    if kind == "gemm_epilogue":
        a = ttnn.from_torch(xs[0], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
        b = ttnn.from_torch(xs[1], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
        c = ttnn.from_torch(xs[2], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)

        def call():
            prod = ttnn.matmul(a, b, dtype=ttnn.float32)
            return ttnn.add(ttnn.multiply(prod, 1.5), ttnn.multiply(c, 1.2))

        got = ttnn.to_torch(call())
        return {**e3_verdict(kind, got, want), "ms": timed(call, dev), "stock": True}
    if kind == "dual_gemm":
        a, b, d = [
            ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem) for x in xs
        ]

        def call():
            return ttnn.matmul(a, b, dtype=ttnn.float32), ttnn.matmul(a, d, dtype=ttnn.float32)

        c_out, e_out = call()
        got = torch.cat([ttnn.to_torch(c_out), ttnn.to_torch(e_out)], dim=0)
        return {**e3_verdict(kind, got, want), "ms": timed(call, dev), "stock": True}
    # attention: softmax(Q K^T / sqrt(64)) V
    q, k, v = [
        ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem) for x in xs
    ]

    def call():
        scores = ttnn.multiply(ttnn.matmul(q, k, transpose_b=True, dtype=ttnn.float32), 0.125)
        weights = ttnn.softmax(scores, dim=-1)
        return ttnn.matmul(weights, v, dtype=ttnn.float32)

    got = ttnn.to_torch(call())
    return {**e3_verdict(kind, got, want), "ms": timed(call, dev), "stock": True}


def e3_task_run(dev, folder: pathlib.Path, task: dict, fidelity: "str | None" = None) -> dict:
    """Run one of the four frozen Blackhole E3 tasks (SPEC.md 'E3 tasks') on one Tensix core."""
    if folder.parent.name == "stock":
        return e3_stock_run(dev, task["kind"])
    import ttnn  # pyright: ignore[reportMissingImports]

    kind = task["kind"]
    xs, want = e3_operands(kind)
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    mem = ttnn.DRAM_MEMORY_CONFIG
    cfg = config_of(folder, fidelity)
    if kind == "gemm_epilogue":
        dtypes = (ttnn.bfloat16, ttnn.bfloat16, ttnn.float32)
        cb_plan = {0: (2, "bfloat16"), 1: (2, "bfloat16"), 2: (2, "float32"), OUT_CB: (2, "float32")}
        out_shape = list(xs[2].shape)
        t = MM_TILES
        tensors = [
            ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
            for x, dt in zip(xs, dtypes)
        ]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.float32, ttnn.TILE_LAYOUT, dev, mem)
        reader_rt = [t, t, t, *(x.buffer_address() for x in tensors)]
        writer_rt = [t * t, out.buffer_address()]
        compute_rt = [t, t, t]
    elif kind == "dual_gemm":
        cb_plan = {0: (2, "bfloat16"), 1: (2, "bfloat16"), 2: (2, "bfloat16"), OUT_CB: (2, "float32")}
        t = MM_TILES
        tensors = [
            ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem) for x in xs
        ]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([2 * t * 32, t * 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mem)
        reader_rt = [t, t, t, *(x.buffer_address() for x in tensors)]
        writer_rt = [2 * t * t, out.buffer_address()]
        compute_rt = [t, t, t]
    elif kind == "attention":
        cb_plan = {0: (2, "bfloat16"), 1: (2, "bfloat16"), 2: (2, "bfloat16"), OUT_CB: (2, "float32")}
        sq, hd = ATTN_SEQ_TILES, ATTN_HEAD_TILES
        tensors = [
            ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem) for x in xs
        ]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([sq * 32, hd * 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mem)
        reader_rt = [sq, hd, *(x.buffer_address() for x in tensors)]
        writer_rt = [sq * hd, out.buffer_address()]
        compute_rt = [sq, hd]
    else:  # graupel
        cb_plan = {0: (2, "float32"), OUT_CB: (2, "float32")}
        tensors = [ttnn.from_torch(xs[0], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)]
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([36 * 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mem)
        reader_rt = [9, tensors[0].buffer_address()]
        writer_rt = [36, out.buffer_address()]
        compute_rt = [1]
    for extra in cfg.get("extra_cbs", []):
        cb_plan[int(extra["index"])] = (int(extra["tiles"]), extra["format"])
    program = descriptor(ttnn, folder, cfg, core, cb_plan, tensors, out, reader_rt, writer_rt, compute_rt)
    got = ttnn.to_torch(ttnn.generic_op([*tensors, out], program))
    return {
        **e3_verdict(kind, got, want),
        "ms": timed(lambda: ttnn.generic_op([*tensors, out], program), dev),
        **stamps(folder),
    }


def task_run(dev, folder: pathlib.Path, task: dict, fidelity: "str | None" = None) -> dict:
    """An eval task: the agent's kernels under the contract of SPEC.md, or (a folder under stock/) the program in
    ttnn's stock ops, the baseline and the reference solution every eval task must have before the freeze."""
    if task["kind"] in E3_KINDS:
        return e3_task_run(dev, folder, task, fidelity)
    import ttnn  # pyright: ignore[reportMissingImports]

    xs, want = task_operands(task)
    mem = ttnn.DRAM_MEMORY_CONFIG
    if folder.parent.name == "stock":
        tensors = [
            ttnn.from_torch(x.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)
            for x in xs
        ]
        calls = {name: getattr(ttnn, name) for name in TORCH_CALLS} | {"sum": ttnn.sum, "max": ttnn.max}
        arrays = {n: t for (n, *_), t in zip(task["inputs"], tensors)}
        got = ttnn.to_torch(evaluate(task, arrays, calls))
        return {**verdict_of(task, got, want), "ms": timed(lambda: evaluate(task, arrays, calls), dev), "stock": True}
    cfg = config_of(folder, fidelity)
    grid = dev.compute_with_storage_grid_size()
    cores = [(x, y) for y in range(grid.y) for x in range(grid.x)]  # core index = y * grid.x + x
    described = folder / "program.json"  # a generated program's cores (options.cores, 0 the whole grid) and placement
    program_json = json.loads(described.read_text()) if described.exists() else {}
    count = program_json["options"]["cores"] if program_json else 0
    cores = cores[: count or len(cores)]
    assert len(cores) <= ELEM_TILES, f"{len(cores)} cores for {ELEM_TILES} tiles: a core without a tile hangs"
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
    placed = program_json.get("placement", {})

    def memory(name):
        """DRAM interleaved, or L1 height sharded as program.json says: ``tiles`` tile rows on each core, shard k on
        core k."""
        if placed.get(name, {}).get("kind", "interleaved") == "interleaved":
            return mem
        assert placed[name]["cores"] == len(cores), f"{name} is sharded over {placed[name]['cores']} cores"
        spec = ttnn.ShardSpec(core, [32 * placed[name]["tiles"], 32], ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)

    names = [name for name, *_ in task["inputs"]]
    tensors = [ttnn.from_torch(x.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                               memory_config=memory(name)) for name, x in zip(names, xs)]  # fmt: skip
    sharded = {k for k, name in enumerate(names) if memory(name) is not mem}
    if memory(task["output"]) is not mem:
        sharded.add(-1)
    reduce = task["kind"] == "reduce"
    out_shape = [32 * len(cores), 32] if reduce else list(xs[0].shape)  # a reduction: one partial-sum tile per core
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape), ttnn.float32, ttnn.TILE_LAYOUT, dev, memory(task["output"])
    )
    cb_plan = dict.fromkeys(range(len(xs)), (2, "float32")) | {OUT_CB: (2, "float32")}
    for extra in cfg.get("extra_cbs", []):
        cb_plan[int(extra["index"])] = (int(extra["tiles"]), extra["format"])
    base, rest = divmod(ELEM_TILES, len(cores))
    counts = [base + (i < rest) for i in range(len(cores))]
    starts = [sum(counts[:i]) for i in range(len(cores))]
    addrs = [x.buffer_address() for x in tensors]
    reader_rt = {c: [n, s0, *addrs] for c, n, s0 in zip(cores, counts, starts)}
    writer_rt = {c: ([1, i] if reduce else [n, s0]) + [out.buffer_address()]
                 for i, (c, n, s0) in enumerate(zip(cores, counts, starts))}  # fmt: skip
    compute_rt = {c: [n] for c, n in zip(cores, counts)}
    program = descriptor(
        ttnn, folder, cfg, core, cb_plan, tensors, out, reader_rt, writer_rt, compute_rt, frozenset(sharded)
    )
    got = ttnn.to_torch(ttnn.generic_op([*tensors, out], program))
    return {**verdict_of(task, got, want), "ms": timed(lambda: ttnn.generic_op([*tensors, out], program), dev),
            **stamps(folder)}  # fmt: skip


def main() -> int:
    import ttnn  # pyright: ignore[reportMissingImports]

    dev = ttnn.open_device(device_id=0)
    try:
        names = sys.argv[1:]
        found = (
            p
            for d in ("submissions", "probes", "stock", "reference", "generated")
            if (HERE / d).is_dir()
            for p in (HERE / d).iterdir()
        )
        for folder in sorted(found):
            if not folder.is_dir() or (names and not {folder.name, f"{folder.parent.name}/{folder.name}"} & set(names)):
                continue
            try:
                verdict = graded(dev, folder)
            except Exception as err:
                verdict = {
                    "ok": False,
                    "err": None,
                    "ms": None,
                    "error": f"{type(err).__name__}: {str(err)[-1500:]}",
                    **stamps(folder),
                }
            shown = (
                f"{folder.parent.name}/{folder.name}"
                if folder.parent.name in ("stock", "reference", "generated")
                else folder.name
            )
            print("AGENT-VERDICT " + json.dumps({"name": shown, **verdict}), flush=True)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
