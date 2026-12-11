# LLM Fine-Tuning, Framework-Free RAG & Local Optimization

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.44+-yellow.svg)](https://github.com/huggingface/transformers)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA-green.svg)](https://github.com/huggingface/peft)
[![Zero Framework RAG](https://img.shields.io/badge/RAG-Zero%20Framework-red.svg)](https://faiss.ai/)
[![Local Inference](https://img.shields.io/badge/Inference-Local%20Ollama-purple.svg)](https://ollama.com/)


An end-to-end Large Language Model (LLM) engineering repository combining **LoRA parameter-efficient fine-tuning**, a **framework-free hybrid RAG engine**, and **local quantization & production serving optimization**. Every experiment includes reproducible scripts, persisted artifacts, empirical benchmarks, failure diagnostics, and a technical report.

---

## Core Modules

1. **[Fine-Tuning (`fine-tuning/`)](fine-tuning/)**
   - LoRA fine-tuning of `Qwen/Qwen2.5-0.5B-Instruct` for deterministic Natural Language $\to$ Structured JSON extraction with a strict missing-field (`null`) policy.
   - Deterministic dataset pipeline (600 train / 150 val / 150 test) with leakage prevention, held-out evaluation, failure diagnostics, and step-by-step 7B model VRAM memory derivations (Full vs. LoRA vs. QLoRA).

2. **[Retrieval-Augmented Generation (`rag/`)](rag/)**
   - Pure-Python RAG pipeline engineered completely from scratch (no LangChain, LlamaIndex, or Haystack) over the 48-page *NIST AI 100-1 (AI RMF 1.0)* standard.
   - Implements page-by-page PDF ingestion, 300-token vs. 500-token chunking experiments, normalized FAISS (`all-MiniLM-L6-v2`) dense indexing, `BM25Okapi` sparse retrieval, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`), and grounded answer synthesis with `[Page X]` citations.

3. **[Local Optimization (`local-optimization/`)](local-optimization/)**
   - Empirical quantization benchmarking (`Q4_K_M` vs. `Q8_0`) on `Qwen2.5-1.5B-Instruct` via Ollama across 10 diverse coding, math, JSON, and reasoning prompts.
   - Profiles disk size, runtime RSS memory, Time to First Token (TTFT), generation throughput (tokens/sec), KV cache internals, and a capacity-proven serving blueprint for 20 concurrent users on a 24GB GPU using vLLM and PagedAttention.

---

## Repository Structure

```
LLM-Finetuning-Rag-Optimization/
├── fine-tuning/
│   ├── lora_fine_tuning.ipynb           # End-to-end LoRA training & evaluation notebook
│   ├── datasets/
│   │   ├── generate_dataset.py          # Deterministic synthetic dataset generator (seed=42)
│   │   ├── train.json                   # 600 training examples
│   │   ├── val.json                     # 150 validation examples
│   │   └── test.json                    # 150 held-out test examples
│   ├── adapters/                        # Trained PEFT LoRA adapter weights & tokenizer
│   └── results/                         # Evaluation metrics, predictions, 7B VRAM chart
│
├── rag/
│   ├── rag_from_scratch.ipynb           # Framework-free hybrid RAG notebook
│   ├── eval_questions.json              # 15 verified ground-truth questions & source pages
│   ├── documents/
│   │   └── NIST.AI.100-1.pdf            # 48-page NIST AI Risk Management Framework PDF
│   ├── indexes/                         # Serialized FAISS indices (300t & 500t configs)
│   └── results/                         # Retrieval evaluation metrics (Recall@1/5, MRR, latency)
│
├── local-optimization/
│   ├── local_model_optimization.ipynb   # Quantization analysis, KV cache & 24GB serving blueprint
│   ├── benchmark.py                     # Automated local Ollama benchmarking script
│   ├── prompts.json                     # 10 standardized reasoning, coding & extraction prompts
│   └── results/                         # Measured latency, TTFT, throughput & raw outputs
│
├── reports/
│   ├── LLM_Engineering_Technical_Report.md   # Full technical write-up
│   └── LLM_Engineering_Technical_Report.pdf  # Formatted 4-page engineering report
│
├── requirements.txt                     # Pinned Python dependencies
└── README.md
```

---

## Quickstart & Execution

### 1. Environment Setup

```bash
git clone https://github.com/Ankush-choudhary76/LLM-Finetuning-Rag-Optimization.git
cd LLM-Finetuning-Rag-Optimization

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** For GPU-accelerated execution of `fine-tuning/lora_fine_tuning.ipynb` and `rag/rag_from_scratch.ipynb`, you can open either notebook directly in Google Colab with a T4 GPU runtime and run top to bottom.

---

### 2. Fine-Tuning Pipeline (`fine-tuning/`)
- **Notebook:** `fine-tuning/lora_fine_tuning.ipynb`
- **Dataset Generator:** `python3 fine-tuning/datasets/generate_dataset.py`
- **Workflow:**
  1. Inspects `Qwen/Qwen2.5-0.5B-Instruct` linear attention projections (`q_proj`, `v_proj`).
  2. Trains a rank-8 LoRA adapter ($r=8$, $\alpha=16$, dropout $0.05$, lr=$2\times 10^{-4}$, effective batch size $16$, $3$ epochs).
  3. Evaluates base vs. fine-tuned models on 150 held-out test samples using greedy decoding.
  4. Logs exact match, JSON validity, field-level accuracy, failure diagnostics, and 7B VRAM derivations.

---

### 3. Framework-Free RAG (`rag/`)
- **Notebook:** `rag/rag_from_scratch.ipynb`
- **Workflow:**
  1. Ingests and validates `NIST.AI.100-1.pdf` (48 pages) page-by-page while preserving page metadata.
  2. Compares **300-token** (132 chunks) vs. **500-token** (76 chunks) sliding-window chunking with 50-token overlap.
  3. Indexes normalized `all-MiniLM-L6-v2` embeddings in `faiss.IndexFlatIP` alongside `BM25Okapi`.
  4. Fuses dense and sparse rankings via Reciprocal Rank Fusion ($k=60$) and reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
  5. Evaluates Recall@1, Recall@5, MRR, and retrieval latency across 15 verified queries, followed by `[Page X]` cited answer generation.

---

### 4. Local Optimization & Benchmarking (`local-optimization/`)
- **Script:** `local-optimization/benchmark.py`
- **Notebook:** `local-optimization/local_model_optimization.ipynb`

```bash
# Start local Ollama server
ollama serve

# Pull 4-bit and 8-bit Qwen2.5-1.5B builds
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:1.5b-instruct-q8_0

# Run the 10-prompt benchmark suite
python3 local-optimization/benchmark.py "qwen2.5:1.5b" "qwen2.5:1.5b-instruct-q8_0"
```

---

## Measured Results Summary

### Fine-Tuning (`Qwen/Qwen2.5-0.5B-Instruct`, 150 Held-Out Samples)
| Metric | Base Model | Fine-Tuned (LoRA) | Delta |
| :--- | :---: | :---: | :---: |
| **JSON Validity Rate** | 100.00% | 90.67% | -9.33% |
| **Exact Match (Strict Dict)** | 3.33% | 0.00% | -3.33% |
| **Field-Level Slot Accuracy** | 41.81% | **58.89%** | **+17.08%** |

### Hybrid RAG Retrieval (15 Ground-Truth NIST Queries)
| Chunking Config | Recall@1 | Recall@5 | MRR | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| **300-Token Chunks** | 0.00% | 6.67% | 0.0222 | 71.13 ms |
| **500-Token Chunks** | 0.00% | **13.33%** | **0.0444** | 86.26 ms |

### Local Quantization Benchmark (`Qwen2.5-1.5B-Instruct`, 10 Prompts)
| Metric | `Q4_K_M` (4-bit) | `Q8_0` (8-bit) | Comparison |
| :--- | :---: | :---: | :---: |
| **Disk Footprint** | **986 MB** | 1.60 GB | Q8 is +66.7% larger |
| **Peak Runtime RSS** | **~1.35 GB** | ~2.28 GB | Q8 uses +68.8% more RAM |
| **Mean Generation Speed** | **66.82 tok/s** | 44.04 tok/s | **Q4 is +51.7% faster** |
| **Measured Speed Range** | 64.44 – 68.77 tok/s | 42.93 – 45.22 tok/s | Consistent throughput |
| **Mean TTFT** | 186.9 ms | **177.5 ms** | Sub-200ms prefill |

---

## Technical Report

A full write-up covering methodology, error diagnostics, theoretical VRAM derivations, KV cache mechanics, and the 20-user / 24GB GPU serving architecture is available in:
- Markdown: [reports/LLM_Engineering_Technical_Report.md](reports/LLM_Engineering_Technical_Report.md)
- PDF (4-page executive summary): [reports/LLM_Engineering_Technical_Report.pdf](reports/LLM_Engineering_Technical_Report.pdf)
