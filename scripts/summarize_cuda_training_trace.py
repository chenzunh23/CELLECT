#!/usr/bin/env python3
"""Summarize CUPTI kernel time; these are timeline estimates, not HW counters."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


def union_duration(intervals):
    total = 0.0
    right = float("-inf")
    for lo, hi in sorted(intervals):
        if hi > right:
            total += hi - max(lo, right)
            right = hi
    return total


def summarize(events):
    kernels = Counter()
    calls = Counter()
    totals = Counter()
    kernel_intervals, compute_intervals = [], []
    cpu = Counter()
    spans = []
    for event in events:
        if event.get("ph") != "X":
            continue
        name, cat = event.get("name", ""), event.get("cat")
        dur = event.get("dur", 0)
        start = event["ts"]
        span = (start, start + dur)
        if cat == "Trace":
            spans.append(span)
        elif cat == "kernel":
            kernels[name] += dur
            calls[name] += 1
            kernel_intervals.append(span)
            # Name-based heuristic. cuDNN convolution GEMMs and attention
            # kernels can use Tensor Cores, but name/time is not pipe utilization.
            if re.search(r"gemm|wmma|mma_sync|nvjet|sdpa|flash_attention|flash_(fwd|bwd)", name, re.I):
                category = "gemm_attention_named"
                compute_intervals.append(span)
            elif re.search(r"copy|nchwToNhwc|nhwcToNchw", name, re.I):
                category = "copy_layout_named"
            elif re.search(r"reduce|elementwise|layer_norm|batch_norm|index", name, re.I):
                category = "elementwise_reduction_index_named"
            else:
                category = "other_kernel"
            totals[category] += dur
        elif cat in ("cuda_runtime", "cuda_driver"):
            cpu[name] += 1
    duration = union_duration(spans)
    return {
        "trace_ms": duration / 1000,
        "total_kernels": sum(calls.values()),
        "kernel_active_ms": union_duration(kernel_intervals) / 1000,
        "gemm_attention_active_ms": union_duration(compute_intervals) / 1000,
        "kernel_time_by_name_category_ms_sum": {k: v / 1000 for k, v in totals.items()},
        "cuda_sync_calls": {k: v for k, v in sorted(cpu.items()) if "Synchronize" in k},
        "top_kernels": [
            {"name": name, "summed_ms": ms / 1000, "calls": calls[name]}
            for name, ms in kernels.most_common(12)
        ],
        "note": "Kernel name/time classification, not occupancy, HBM utilization, or Tensor Core utilization.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with args.trace.open() as stream:
        print(json.dumps(summarize(json.load(stream)["traceEvents"]), indent=2))
