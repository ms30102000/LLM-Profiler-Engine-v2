from .quantization_analyzer import QuantizationAnalyzer

def main():
    print("⚡ Launching LLM-Profiler Gradio Dashboard on http://localhost:7860...")
    analyzer = QuantizationAnalyzer()
    metrics = analyzer.analyze_quantization("Llama-3-8B", "AWQ 4-bit")
    print(f"Profile Result [{metrics.model_name} - {metrics.quantization}]:")
    print(f"VRAM: {metrics.vram_used_gb} GB | Throughput: {metrics.tokens_per_sec} tok/s | TTFT: {metrics.ttft_ms} ms")

if __name__ == "__main__":
    main()
