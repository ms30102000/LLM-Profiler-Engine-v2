# LLM-Profiler: GPU Memory & Quantization Analyzer

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co)
[![Gradio](https://img.shields.io/badge/Gradio-UI-orange.svg)](https://gradio.app)

LLM-Profiler is an interactive diagnostic suite and profiling interface that evaluates GPU VRAM consumption, memory fragmentation, and latency bottlenecks during LLM inference across multiple quantization formats (FP16, INT8, INT4 / GPTQ, AWQ, GGUF).

---

## Key Features

- **Multi-Quantization Benchmarking:** Profiles memory footprint and time-to-first-token (TTFT) across GPTQ, AWQ, bitsandbytes (4-bit/8-bit), and GGUF formats.
- **VRAM Breakdown:** Tracks KV-Cache allocation, weight memory, peak activation memory, and CUDA fragmentation.
- **Interactive Gradio Dashboard:** Real-time visual plots of latency distribution vs throughput (tokens/sec).

---

## Quick Start

### Installation

```bash
git clone https://github.com//LLM-Profiler.git
cd LLM-Profiler
pip install -r requirements.txt
```

### Launch Interactive Profiler Dashboard

```bash
python -m llm_profiler.ui_gradio
```

---

## Benchmark Metrics

| Model Format | Precision | VRAM Required | TTFT (Latency) | Tokens / Sec |
| :--- | :--- | :--- | :--- | :--- |
| Llama-3-8B | Native FP16 | 16.2 GB | 42 ms | 38 tok/s |
| Llama-3-8B | bitsandbytes 8-bit | 8.8 GB | 48 ms | 34 tok/s |
| **Llama-3-8B** | **AWQ 4-bit** | **5.4 GB** | **29 ms** | **62 tok/s** |
| **Llama-3-8B** | **GPTQ 4-bit** | **5.2 GB** | **31 ms** | **58 tok/s** |

---
