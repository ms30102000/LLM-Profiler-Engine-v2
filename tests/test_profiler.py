import pytest
from llm_profiler.profiler.memory_tracker import CUDAMemoryTracker
from llm_profiler.quantization.benchmarker import QuantizationBenchmarker
from llm_profiler.reports.generator import ProfilingReportGenerator

def test_cuda_memory_tracker():
    tracker = CUDAMemoryTracker()
    tracker.reset()
    s1 = tracker.capture_snapshot()
    s2 = tracker.capture_snapshot()
    assert s1.allocated_vram_mb > 0
    assert len(tracker.snapshots) == 2

def test_quantization_benchmarker():
    benchmarker = QuantizationBenchmarker()
    res = benchmarker.benchmark_configuration("Llama-3-8B", "AWQ-4bit")
    assert res.vram_required_gb < 10.0
    assert res.throughput_tokens_per_sec > 40.0

def test_full_benchmark_suite():
    benchmarker = QuantizationBenchmarker()
    results = benchmarker.run_full_suite("Llama-3-8B")
    assert len(results) == 5
    generator = ProfilingReportGenerator()
    md = generator.generate_markdown(results)
    assert "AWQ-4bit" in md
    assert "GGUF-Q4_K_M" in md
