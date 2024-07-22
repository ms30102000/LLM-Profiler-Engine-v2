import sys
from llm_profiler.quantization.benchmarker import QuantizationBenchmarker
from llm_profiler.reports.generator import ProfilingReportGenerator

class LLMProfilerDashboard:
    """
    Dashboard application runner for LLM GPU Profiling.
    """
    def __init__(self, model_name: str = "Llama-3-8B"):
        self.model_name = model_name
        self.benchmarker = QuantizationBenchmarker()
        self.generator = ProfilingReportGenerator()

    def run_cli_dashboard(self):
        print(f"⚡ Running LLM-Profiler Benchmark Suite for Model: '{self.model_name}'...")
        results = self.benchmarker.run_full_suite(self.model_name)
        
        print("\n" + "=" * 80)
        print(f"  GPU MEMORY & QUANTIZATION BENCHMARK SUMMARY ({self.model_name})")
        print("=" * 80)
        print(f"{'Format':<15} | {'VRAM (GB)':<10} | {'TTFT (ms)':<10} | {'Tok/Sec':<10} | {'Eff. Ratio':<10}")
        print("-" * 80)
        
        for r in results:
            print(f"{r.quant_format:<15} | {r.vram_required_gb:<10} | {r.ttft_ms:<10} | {r.throughput_tokens_per_sec:<10} | {r.memory_efficiency_ratio:<10}")

        print("=" * 80)
        self.generator.export_to_file(results)

if __name__ == "__main__":
    app = LLMProfilerDashboard()
    app.run_cli_dashboard()
