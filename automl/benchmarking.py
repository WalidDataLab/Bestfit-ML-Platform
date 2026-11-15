"""Measurement of training cost, prediction latency, memory and model size.

All numbers are measured, never estimated or hardcoded. They are approximate
and depend on the hardware, on other processes and on Python's allocator:

* dataset memory  -> pandas ``memory_usage(deep=True)`` of the DataFrame
* process RAM     -> resident set size (RSS) of the whole Python process (psutil)
* model size      -> bytes of the joblib-serialised pipeline (what is stored on disk)
"""
from __future__ import annotations

import gc
import io
import os
import platform
import statistics
import sys
import threading
import time

import joblib
import numpy as np
import psutil
import sklearn

MB = 1024 * 1024
_PROCESS = psutil.Process(os.getpid())


def rss_mb() -> float:
    return _PROCESS.memory_info().rss / MB


class MemorySampler:
    """Background thread sampling process RSS to approximate the peak during a block."""

    def __init__(self, interval: float = 0.01):
        self.interval = interval
        self.peak = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_mb())
            self._stop.wait(self.interval)

    def __enter__(self):
        self.peak = rss_mb()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, rss_mb())


def measure_fit(pipeline, X, y) -> dict:
    """Fit ``pipeline`` and record elapsed time and process memory."""
    gc.collect()
    before = rss_mb()
    with MemorySampler() as sampler:
        start = time.perf_counter()
        pipeline.fit(X, y)
        elapsed = time.perf_counter() - start
    after = rss_mb()
    return {
        "train_time_s": round(elapsed, 5),
        "memory_before_mb": round(before, 3),
        "memory_after_mb": round(after, 3),
        "memory_peak_mb": round(sampler.peak, 3),
        # Negative deltas (the allocator returned memory) are reported as 0.
        "memory_increase_mb": round(max(sampler.peak - before, 0.0), 3),
    }


def measure_latency(pipeline, X, n_single: int = 30, n_batch_repeats: int = 5, max_batch: int = 1000,
                    warmup: int = 3) -> dict:
    """Single-record and batch prediction latency with warm-up, mean and median."""
    n = len(X)
    batch = X.iloc[: min(n, max_batch)]
    for i in range(warmup):                       # warm caches / lazy initialisation
        pipeline.predict(X.iloc[[i % n]])
    pipeline.predict(batch)

    single = []
    for i in range(n_single):
        row = X.iloc[[i % n]]
        start = time.perf_counter()
        pipeline.predict(row)
        single.append((time.perf_counter() - start) * 1000)
    batches = []
    for _ in range(n_batch_repeats):
        start = time.perf_counter()
        pipeline.predict(batch)
        batches.append((time.perf_counter() - start) * 1000)
    median_batch = statistics.median(batches)
    return {
        "single_latency_mean_ms": round(statistics.fmean(single), 4),
        "single_latency_median_ms": round(statistics.median(single), 4),
        "single_latency_runs": n_single,
        "batch_size": int(len(batch)),
        "batch_latency_mean_ms": round(statistics.fmean(batches), 4),
        "batch_latency_median_ms": round(median_batch, 4),
        "batch_latency_runs": n_batch_repeats,
        "predictions_per_second": round(len(batch) / (median_batch / 1000), 1) if median_batch > 0 else None,
        "warmup_runs": warmup + 1,
    }


def _dump_size(obj) -> int:
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    return buffer.getbuffer().nbytes


def serialized_sizes(pipeline) -> dict:
    """Size of the joblib-serialised pipeline and of its two parts."""
    total = _dump_size(pipeline)
    return {
        "pipeline_size_bytes": int(total),
        "model_size_mb": round(total / MB, 5),
        "preprocessor_size_mb": round(_dump_size(pipeline.named_steps["preprocessor"]) / MB, 5),
        "estimator_size_mb": round(_dump_size(pipeline.named_steps["model"]) / MB, 5),
    }


def n_output_features(pipeline) -> int | None:
    try:
        return int(len(pipeline.named_steps["preprocessor"].get_feature_names_out()))
    except Exception:
        return None


def environment_info() -> dict:
    """Hardware / software context of the benchmark."""
    vm = psutil.virtual_memory()
    try:
        freq = psutil.cpu_freq()
        freq_mhz = round(freq.max or freq.current, 1) if freq else None
    except Exception:
        freq_mhz = None
    cpu_name = platform.processor() or None
    if not cpu_name and os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        cpu_name = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    return {
        "cpu": cpu_name or platform.machine(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_max_frequency_mhz": freq_mhz,
        "ram_total_gb": round(vm.total / 1024 ** 3, 2),
        "ram_available_gb": round(vm.available / 1024 ** 3, 2),
        "operating_system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "disclaimer": ("Resource measurements are approximate and hardware-dependent. Process RAM is the "
                       "RSS of the whole server process, so it is influenced by earlier work and by the "
                       "memory allocator. Compare models within one experiment, not across machines."),
    }
