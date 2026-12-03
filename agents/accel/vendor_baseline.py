# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Vendor library baselines for the accelerator E3 studies (GH200, MI300A, AVX-512).

    python3 vendor_baseline.py gh200|mi300a|avx512
    VENDOR_CUDNN_SDPA=0 python3 vendor_baseline.py gh200   # GH200 judge image: its cuDNN SDPA library is missing

Runs strong vendor baselines on the exact frozen E3 inputs and accuracy checks of ``host.py``:
  - GPUs (GH200 / MI300A): PyTorch eager (cuBLASLt / hipBLASLt / SDPA) and
    ``torch.compile(mode="max-autotune-no-cudagraphs")``, all timed under CUDA/HIP graph capture; attention also tries
    SDPA pinned to FlashAttention (eager and max-autotune) and the FlashAttention-3 / -2 packages when installed.
    ``e3_graupel`` takes ICON's own code (vendor/TARGET/graupel.f90: OpenACC on GH200, OpenMP offload on MI300A and
    the CPU) and the native ``ref/graupel.cu`` or ``.c``.
  - AVX-512 CPU: PyTorch CPU (OpenBLAS/oneDNN/MKL) alongside OpenMP C ``ref/*.c``.

Every candidate is measured like a graded submission (``host.run``): host.RUNS separate processes (the PyTorch ones
via ``vendor_baseline.py sample TARGET TASK``) of host.CALLS timed calls, every time kept under ``runs``. The fastest
accuracy-passing candidate by ``ms`` (median of the run medians) wins; all candidates stay under ``candidates``.

Writes ``DATA/baseline-vendor-TARGET.json`` in the nested ``{task: {ok, ms, ...}}`` schema consumed
by ``alloy-artifacts/experiments/e3/analyze.py`` (``load_baselines``) and ``experiments/e3/timings.py``.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import host

if TYPE_CHECKING:
    import numpy as np
    import torch

HERE = pathlib.Path(__file__).resolve().parent
WARMUP = 5
SAMPLE_MARK = "VENDOR-SAMPLE "
#: FlashAttention packages tried for attention: module name and provider label.
FLASH_PACKAGES = (("flash_attn_interface", "flash-attn-3"), ("flash_attn", "flash-attn-2"))


def graph_or_event_times(call: Callable[[], object], reps: int) -> tuple[list[float], bool]:
    """GPU times (ms) of ``reps`` calls and whether they replayed a captured CUDA/HIP graph (else plain event timing)."""
    import torch

    for idx in range(WARMUP):
        del idx
        call()
    torch.cuda.synchronize()
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        torch.cuda.synchronize()
        run_once: Callable[[], object] = graph.replay
        graphed = True
    except RuntimeError:
        run_once, graphed = call, False
    times: list[float] = []
    for idx in range(reps):
        del idx
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        run_once()
        stop.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(stop)))
    return times, graphed


def cpu_times(call: Callable[[], object], reps: int) -> list[float]:
    """CPU wall-clock times (ms) of ``reps`` calls after warmup."""
    for idx in range(WARMUP):
        del idx
        call()
    times: list[float] = []
    for idx in range(reps):
        del idx
        t0 = time.perf_counter()
        call()
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def torch_op(kind: str) -> Callable[..., torch.Tensor]:
    """Return the PyTorch reference callable for ``kind`` (GEMM, Dual-GEMM, Attention)."""
    import torch

    if kind == "gemm_epilogue":
        return lambda a, b, c: (1.5 * torch.matmul(a, b) + 1.2 * c).to(torch.float16)
    if kind == "dual_gemm":
        return lambda a, b, d: torch.cat([torch.matmul(a, b), torch.matmul(a, d)], dim=0)
    if kind == "attention":
        return lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=0.125)
    raise ValueError(f"unsupported torch vendor kind: {kind}")


def build_tensors(kind: str, data: list[bytes], device: str) -> list[torch.Tensor]:
    """Decode frozen ``host.inputs(kind)`` bytes onto ``device`` in the exact E3 shapes."""
    import numpy as np
    import torch

    arrays = [np.frombuffer(raw, dtype="<f2").copy() for raw in data]
    if kind in ("gemm_epilogue", "dual_gemm"):
        return [torch.from_numpy(arr.reshape(host.N, host.N)).to(device=device) for arr in arrays]
    if kind == "attention":
        return [
            torch.from_numpy(arr.reshape(1, host.HEADS, host.SEQ, host.HEAD_DIM)).to(device=device) for arr in arrays
        ]
    raise ValueError(f"unsupported tensor kind: {kind}")


def benchmark_torch_task(target: str, kind: str, data: list[bytes], ref: np.ndarray) -> list[dict[str, object]]:
    """Verdicts of every PyTorch candidate: eager and ``max-autotune`` (graph-captured on GPUs), FlashAttention."""
    import torch

    is_gpu = target in ("gh200", "mi300a")
    tensors = build_tensors(kind, data, "cuda" if is_gpu else "cpu")
    ops: list[tuple[str, Callable[..., torch.Tensor]]] = [("pytorch-eager", torch_op(kind))]
    if is_gpu and kind == "attention":
        ops.append(("pytorch-sdpa-flash", sdpa_flash))
    candidates: list[tuple[str, Callable[[], torch.Tensor]]] = [
        (label, lambda op=op: op(*tensors)) for label, op in ops
    ]
    if is_gpu:
        # graph_or_event_ms captures the graph: inductor's own CUDA graphs would copy every input into static buffers.
        for label, op in ops:
            compiled = torch.compile(op, mode="max-autotune-no-cudagraphs")
            candidates.append((f"{label}-max-autotune", lambda fn=compiled: fn(*tensors)))
    if is_gpu and kind == "attention":
        candidates += flash_package_candidates(tensors)
    verdicts = [measure(target, kind, label, call, ref, is_gpu) for label, call in candidates]
    if is_gpu and kind == "attention":
        verdicts += missing_flash_packages(target)
    return verdicts


def sdpa_flash(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """SDPA pinned to its FlashAttention backend (FlashAttention-2 on CUDA, the AOTriton/CK flash kernel on ROCm)."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=0.125)


def flash_package_candidates(tensors: list[torch.Tensor]) -> list[tuple[str, Callable[[], torch.Tensor]]]:
    """The FlashAttention-3 / -2 packages' ``flash_attn_func``, for each one installed."""
    import importlib
    import importlib.util

    import torch

    # The packages take (batch, seq, heads, dim): inputs are transposed once here, the output view back in the call.
    qt, kt, vt = (x.transpose(1, 2).contiguous() for x in tensors)
    out: list[tuple[str, Callable[[], torch.Tensor]]] = []
    for module, label in FLASH_PACKAGES:
        if importlib.util.find_spec(module) is None:
            continue
        func = importlib.import_module(module).flash_attn_func

        def call(func: Callable[..., object] = func) -> torch.Tensor:
            res = func(qt, kt, vt, softmax_scale=0.125)
            first = res[0] if isinstance(res, tuple) else res
            assert isinstance(first, torch.Tensor)
            return first.transpose(1, 2)

        out.append((label, call))
    return out


def missing_flash_packages(target: str) -> list[dict[str, object]]:
    """Failed verdicts for FlashAttention packages the image lacks, so their absence shows in the JSON."""
    import importlib.util

    return [
        {
            "target": target,
            "ok": False,
            "error_ratio": None,
            "ms": None,
            "provider": label,
            "error": f"{module} not installed",
        }
        for module, label in FLASH_PACKAGES
        if importlib.util.find_spec(module) is None
    ]


def measure(
    target: str, kind: str, label: str, call: Callable[[], torch.Tensor], ref: np.ndarray, is_gpu: bool
) -> dict[str, object]:
    """One candidate in this process: its accuracy against ``ref`` and host.CALLS times, or the error it raised."""
    import torch

    verdict: dict[str, object] = {"target": target, "ok": False, "error_ratio": None, "provider": label, "times": []}
    try:
        out = call()
        if is_gpu:
            torch.cuda.synchronize()
        raw = out.detach().cpu().contiguous().numpy().astype("<f2").tobytes()
        ok, ratio, why = host.compare(kind, raw, ref)
        times, graphed = graph_or_event_times(call, host.CALLS) if is_gpu else (cpu_times(call, host.CALLS), False)
    except Exception as err:  # a failed candidate (compile, backend, missing library) is recorded, not fatal
        return verdict | {"error": f"{type(err).__name__}: {err}"[:400]}
    return verdict | {"ok": ok, "error_ratio": ratio, "error": why, "times": times, "graph": graphed}


def torch_runs(target: str, name: str) -> list[dict[str, object]]:
    """Every PyTorch candidate over host.RUNS separate processes (``sample``): one verdict per candidate with all its
    times under ``runs``; a candidate fails if any run of it failed."""
    merged: dict[str, dict[str, object]] = {}
    for index in range(host.RUNS):
        argv = [sys.executable, "-X", "faulthandler", str(pathlib.Path(__file__).resolve()), "sample", target, name]
        done = subprocess.run(argv, capture_output=True, text=True, check=False)
        lines = [line for line in done.stdout.splitlines() if line.startswith(SAMPLE_MARK)]
        if done.returncode != 0 or not lines:
            failed = {"target": target, "ok": False, "provider": "pytorch", "runs": []}
            return [failed | {"error": f"run {index}: exit {done.returncode}: {(done.stdout + done.stderr)[-400:]}"}]
        for verdict in json.loads(lines[-1][len(SAMPLE_MARK) :]):
            entry = merged.setdefault(str(verdict["provider"]), verdict | {"runs": [], "error_ratio": 0.0, "error": ""})
            if not verdict["ok"] or not entry["ok"]:
                entry |= {"ok": False, "error": entry.get("error") or f"run {index}: {verdict['error']}"}
                continue
            entry["runs"].append(verdict["times"])  # type: ignore[union-attr]
            entry["error_ratio"] = max(float(str(entry["error_ratio"])), float(str(verdict["error_ratio"])))
            entry["graph"] = bool(entry.get("graph")) and bool(verdict["graph"])
    out = []
    for entry in merged.values():
        entry.pop("times", None)
        runs = entry["runs"] if entry["ok"] else []
        out.append(entry | {"runs": runs, **host.provenance()} | host.summarize(runs))  # type: ignore[arg-type]
    return out


def sample(target: str, name: str) -> int:
    """One process of :func:`torch_runs`: every candidate once, printed on a SAMPLE_MARK line."""
    if os.environ.get("VENDOR_CUDNN_SDPA") == "0":
        # shortcut: the GH200 judge image lacks libcudnn_engines_runtime_compiled.so.9.24; drop once the image has it.
        import torch

        torch.backends.cuda.enable_cudnn_sdp(False)
    kind = str(host.TASKS[name]["kind"])
    data = host.inputs(kind)
    verdicts = benchmark_torch_task(target, kind, data, host.reference(kind, data))
    print(SAMPLE_MARK + json.dumps(verdicts), flush=True)
    return 0


def pick_faster(first: dict[str, object], second: dict[str, object]) -> dict[str, object]:
    """Return the faster accuracy-passing verdict between two baseline candidates."""
    ok1, ok2 = bool(first.get("ok")), bool(second.get("ok"))
    if ok1 and ok2:
        return first if float(str(first["ms"])) <= float(str(second["ms"])) else second
    return first if ok1 else second


def best_of(verdicts: list[dict[str, object]]) -> dict[str, object]:
    """The faster accuracy-passing verdict, with every candidate's outcome kept so a lost or failed one is visible."""
    best = verdicts[0]
    for verdict in verdicts[1:]:
        best = pick_faster(best, verdict)
    return best | {"candidates": verdicts}


def run_vendor_baselines(target: str) -> dict[str, dict[str, object]]:
    """Measure strong vendor baselines for all four E3 tasks on ``target``."""
    suffix = host.TARGETS[target][1]
    out: dict[str, dict[str, object]] = {}
    for name, task in host.TASKS.items():
        kind = str(task["kind"])
        native = host.run(target, name, HERE / "ref" / f"{kind}.{suffix}") | {"provider": f"native-ref-{suffix}"}
        if kind == "graupel":  # ICON's own code: OpenACC on GH200, OpenMP offload on MI300A and the CPU
            icon = host.run(target, name, host.baseline(target, kind)) | {"provider": "icon-fortran"}
            out[name] = best_of([icon, native])
            continue
        out[name] = best_of([*torch_runs(target, name), native]) | {"task": name}
    return out


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "sample" and argv[1] in host.TARGETS and argv[2] in host.TASKS:
        return sample(argv[1], argv[2])
    if len(argv) != 1 or argv[0] not in host.TARGETS:
        print("usage: python3 vendor_baseline.py gh200|mi300a|avx512")
        return 2
    target = argv[0]
    verdicts = run_vendor_baselines(target)
    host.DATA.mkdir(parents=True, exist_ok=True)
    dest = host.DATA / f"baseline-vendor-{target}.json"
    dest.write_text(json.dumps(verdicts, indent=1) + "\n")
    print(json.dumps(verdicts, indent=1))
    return 0 if all(bool(v["ok"]) for v in verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
