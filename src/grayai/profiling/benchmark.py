"""GrayAI profiling benchmark utilities."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import torch


@torch.inference_mode()
def benchmark(
    fn: Callable[[], Any],
    *,
    device: str = "cpu",
    warmup: int = 3,
    repeats: int = 10,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Warm up, then measure latency in milliseconds and samples per second. Specify the CUDA device
    to synchronize timings.

    Args:
        fn: Zero-argument workload performing one batch of inference per call.
        device: Device to synchronize for CUDA timing. Place the model and inputs on the device
            before calling.
        warmup: Untimed calls before measurement. Set to zero to skip warmup.
        repeats: Number of timed calls, at least one.
        batch_size: Positive sample count per call used to calculate samples per second.

    Returns:
        A dictionary with device, warmup, repeats, batch_size, median_ms, mean_ms and
        samples_per_second. Timing excludes warmup.
    """
    if repeats < 1 or warmup < 0 or batch_size < 1:
        raise ValueError("invalid benchmark")
    sync = torch.device(device).type == "cuda"
    for _ in range(warmup):
        fn()
    if sync:
        torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        if sync:
            torch.cuda.synchronize(device)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "device": device,
        "warmup": warmup,
        "repeats": repeats,
        "batch_size": batch_size,
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "samples_per_second": 1000 * batch_size / statistics.mean(times),
    }


def profile(fn: Callable[[], Any], *, cuda: bool = False) -> dict[str, Any]:
    """Profile once. Treat two reported multiply-add FLOPs as one MAC estimate.

    Args:
        fn: Zero-argument function running the workload once. Capture model and data in a
            closure.
        cuda: Collect CUDA activity in addition to CPU events.

    Returns:
        A dictionary of operators, flops, macs, uncounted operator names and partial=True.
        Per-operator CPU time is in microseconds and memory in bytes.
    """
    activities = [torch.profiler.ProfilerActivity.CPU]
    if cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
        activities=activities, with_flops=True, profile_memory=True, record_shapes=True
    ) as trace:
        fn()
    events = trace.key_averages(group_by_input_shape=True)
    ops = [
        {
            "name": e.key,
            "cpu_us": e.self_cpu_time_total,
            "cpu_bytes": e.self_cpu_memory_usage,
            "shapes": e.input_shapes,
            "flops": e.flops or 0,
        }
        for e in events
    ]
    return {
        "operators": ops,
        "flops": sum(op["flops"] for op in ops),
        "macs": sum(
            op["flops"]
            for op in ops
            if op["name"] in {"aten::mm", "aten::bmm", "aten::addmm", "aten::conv2d"}
        )
        // 2,
        "uncounted": sorted({op["name"] for op in ops if not op["flops"]}),
        "partial": True,
    }


def get_model_flops(module: torch.nn.Module, *inputs: torch.Tensor) -> int:
    """Estimate supported operator FLOPs. The caller must put the module into eval mode.

    Args:
        module: Model to measure. Call eval() first so all submodules are in evaluation mode.
        *inputs: Example tensors in forward argument order. Their shapes determine the measured
            workload.

    Returns:
        The integer FLOP estimate for one forward pass, excluding uncounted operators.
    """
    if any(m.training for m in module.modules()):
        raise ValueError("expected evaluation mode")
    with torch.inference_mode():
        return profile(lambda: module(*inputs), cuda=any(x.is_cuda for x in inputs))["flops"]
