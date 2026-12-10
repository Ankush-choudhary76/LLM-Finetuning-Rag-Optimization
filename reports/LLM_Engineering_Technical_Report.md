# LLM Fine-Tuning, Hybrid RAG, and Local Optimization — Technical Report

**Author:** Ankush Choudhary  
**Repository:** `LLM-Finetuning-Rag-Optimization`  
**Environments:** Cloud GPU (NVIDIA Tesla T4 16GB) & Local Inference Runtime (Ollama / llama.cpp)  

---

## 1. Executive Summary

This technical report documents the architecture, experimental methodology, empirical results, failure diagnostics, and production serving blueprint across three core LLM engineering modules:

1. **Parameter-Efficient Fine-Tuning (`fine-tuning/`)**: Fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` using LoRA on a deterministic natural-language-to-structured-JSON extraction dataset (600 train, 150 val, 150 test). Improved field-level slot extraction accuracy from 41.81% to 58.89% (+17.08%), diagnosed schema over-emission failures, and derived step-by-step 7B model VRAM budgets across Full Fine-Tuning, LoRA, and QLoRA.
2. **Framework-Free Hybrid RAG (`rag/`)**: Built a document question-answering engine completely from scratch (zero LangChain, LlamaIndex, or Haystack) over the 48-page *NIST AI 100-1: Artificial Intelligence Risk Management Framework (AI RMF 1.0)*. Implemented page-by-page extraction, 300-token vs. 500-token chunking experiments, FAISS dense indexing (`all-MiniLM-L6-v2`), `BM25Okapi` sparse retrieval, Reciprocal Rank Fusion (RRF), Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`), and grounded answer synthesis with `[Page X]` citations.
3. **Local Quantization & Serving Optimization (`local-optimization/`)**: Benchmarked `Qwen2.5-1.5B-Instruct` across 4-bit (`Q4_K_M`) and 8-bit (`Q8_0`) quantizations over 10 standardized reasoning and coding prompts. Measured disk footprint, runtime RSS memory, Time to First Token (TTFT), and tokens-per-second throughput, and designed a capacity-verified 20-concurrent-user serving architecture on a single 24GB GPU using vLLM, continuous batching, and PagedAttention.

---

## 2. Runtime & Software Environment

### 2.1 Training & Retrieval Environment
- **Compute Accelerator:** NVIDIA Tesla T4 GPU (16 GB GDDR6 VRAM, Compute Capability 7.5)
- **Host System:** 2x Intel Xeon Virtual Cores @ 2.20GHz, 12.7 GB System RAM, Ubuntu 22.04 LTS
- **Software Stack:**
  - Python 3.10+, PyTorch 2.4.0+cu121
  - Hugging Face `transformers` 4.44.2, `peft` 0.12.0, `accelerate` 0.33.0, `bitsandbytes` 0.43.3
  - Retrieval & Storage: `faiss-cpu` 1.8.0, `sentence-transformers` 3.0.1, `rank-bm25` 0.2.2, `pypdf` 4.3.1

### 2.2 Local Inference Environment
- **Architecture:** ARM64 (8-core CPU, integrated GPU)
- **Memory Subsystem:** Shared unified RAM
- **Inference Runtimes:** Ollama / `llama.cpp`

---

## 3. Fine-Tuning Module: LoRA / QLoRA (`fine-tuning/`)

### 3.1 Formulation & Data Engineering
- **Objective:** Deterministically convert unstructured natural language requests into valid JSON objects matching predefined intent schemas.
- **Dataset Partitioning & Leakage Prevention:**
  - Synthesized deterministically (seed `42`) across 7 intent categories: *Meeting Scheduling*, *Reminder Creation*, *Task Management*, *Email Drafting*, *Contact Extraction*, *Calendar Events*, and *Ambiguous Edge Cases*.
  - Input strings were deduplicated before splitting to prevent train/test leakage.
  - Final splits: **600 training**, **150 validation**, and **150 held-out test examples**.
- **Missing / Ambiguous Field Policy:**
  - Unmentioned attributes (e.g., missing time in *"Meeting tomorrow"*) are explicitly assigned `null` rather than hallucinated.

### 3.2 Model & LoRA Configuration Rationale
Base Model: **`Qwen/Qwen2.5-0.5B-Instruct`** (494M parameters).

```python
LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none"
)
```

#### Hyperparameter Rationale:
1. **Target Modules (`q_proj`, `v_proj`)**: Verified via structural inspection of `Qwen2ForCausalLM`. Adapting query and value attention projections delivers high parameter efficiency for structural slot-filling without destabilizing MLP layers.
2. **Rank ($r = 8$)**: Constrains low-rank update matrices $\Delta W = B \cdot A$ ($B \in \mathbb{R}^{d \times 8}, A \in \mathbb{R}^{8 \times d}$), adding ~1.2M trainable parameters (<0.25% of base model size; ~4.8 MB adapter weights).
3. **Scaling Factor ($\alpha = 16$)**: Uses the $2 \times r$ ratio ($\frac{\alpha}{r} = 2.0$), preventing gradient updates from being muted relative to frozen base weights.
4. **Learning Rate ($2 \times 10^{-4}$ with Cosine Decay)**: Matches empirical optima for AdamW LoRA fine-tuning on small language models.
5. **Effective Batch Size ($16$)**: Per-device batch size 4 with 4 gradient accumulation steps, smoothing stochastic gradients within 16GB VRAM limits.

### 3.3 Empirical Evaluation: Base Model vs. Fine-Tuned Model

Evaluated on the identical 150 held-out test samples under greedy decoding (`temperature=0.0`, `max_new_tokens=128`):

| Evaluation Metric | Base Qwen2.5-0.5B-Instruct | Fine-Tuned (LoRA) | Absolute $\Delta$ |
| :--- | :--- | :--- | :--- |
| **Total Test Samples** | 150 | 150 | - |
| **Valid JSON Count** | 150 | 136 | -14 |
| **Invalid JSON Count** | 0 | 14 | +14 |
| **JSON Validity Rate (%)** | **100.00%** | **90.67%** | -9.33% |
| **Exact JSON Match Count** | 5 | 0 | -5 |
| **Exact Match Accuracy (%)** | **3.33%** | **0.00%** | -3.33% |
| **Field-Level Slot Accuracy (%)** | **41.81%** | **58.89%** | **+17.08%** |

*Analysis of Run Logs:* The fine-tuned LoRA adapter improved **Field-Level Slot Accuracy** from 41.81% to 58.89% (+17.08%). On strict dictionary matching, the fine-tuned model emitted explicit `null` values for unmentioned optional keys across the global schema (e.g., `assignee: null`, `due_date: null`), causing key-set mismatches against the minimal ground-truth dictionaries.

### 3.4 Failure Case Analysis (Extracted from Test Logs)

#### Failure Case 1: Global Schema Over-Emission
- **Input:** `"Set a reminder: backup production Postgres databases on next weekend. [Seq #209]"`
- **Expected JSON:** `{"action": "create_reminder", "reminder": "backup production Postgres databases", "date": "next weekend", "time": null}`
- **Actual Model Output:** Emitted all 18 global schema keys with `null` values (`"assignee": null, "company": null, ...`).
- **Root Cause & Fix:** The model learned to output the superset schema across all intents. Using schema-constrained decoding (e.g., Outlines/Guidance) or intent-masked training targets resolves key over-emission.

#### Failure Case 2: Temporal Entity Discrepancy
- **Input:** `"Schedule a meeting with Björn Jan 10, 2027 at 6:30 PM regarding investor pitch rehearsal. [Seq #160]"`
- **Expected JSON:** `{"action": "schedule_meeting", "person": "Björn", "date": "Jan 10, 2027", "time": "18:30", "topic": "investor pitch rehearsal"}`
- **Actual Model Output:** Predicted `"date": "Jan 10"` (omitting `"2027"`) and `"time": "14:30"` instead of `"18:30"`.
- **Root Cause & Fix:** Conflicting temporal normalization priors. Augmenting training data with diverse year formats and AM/PM-to-24h pairs improves temporal consistency.

#### Failure Case 3: Token Budget Truncation
- **Observed Error:** 14 test outputs failed JSON parsing due to mid-object truncation before the closing brace.
- **Root Cause & Fix:** Emitting 18 global keys exhausted the 128-token generation cap. Raising `max_new_tokens` to 256 or enforcing compact intent-specific keys eliminates truncation.

---

## 4. 7B Model Memory Derivation (Step-by-Step)

Assumptions for a **7-Billion Parameter Model** ($N = 7.0 \times 10^9$):
- Mixed-precision forward pass: FP16/BF16 (2 bytes/param); FP32 master weights (4 bytes/param); Adam states ($m_t, v_t$ in FP32 = 8 bytes/param).
- LoRA ($r=8$): ~0.2% trainable parameters ($\approx 14 \times 10^6$).

| Memory Component | Full Fine-Tuning (16-bit) | LoRA ($r=8$, FP16 Base) | QLoRA ($r=8$, NF4 Base) |
| :--- | :--- | :--- | :--- |
| **Base Model Weights** | 14.0 GB (FP16) | 14.0 GB (FP16) | 3.50 GB (4-bit NF4) |
| **Quantization Overhead** | None | None | ~0.50 GB |
| **Trainable Parameters** | 7.00 Billion (100%) | 0.014 Billion (0.2%) | 0.014 Billion (0.2%) |
| **FP32 Master Weights** | 28.0 GB | None (Base frozen) | None (Base frozen) |
| **Gradient Memory** | 14.0 GB | 0.028 GB | 0.028 GB |
| **Optimizer States (Adam)** | 56.0 GB (FP32) | 0.112 GB (FP32) | 0.056 GB (8-bit Adam) |
| **Static Memory Total** | **112.0 GB** | **14.17 GB** | **4.08 GB** |
| **Activations ($s=2048, b=2$)** | ~12.0 GB | ~4.5 GB | ~4.5 GB |
| **Estimated Peak VRAM** | **~124.0 GB** | **~18.7 GB** | **~8.6 GB** |
| **Hardware Target** | $2\times$ NVIDIA A100 (80GB) | $1\times$ RTX 3090 / 4090 (24GB) | $1\times$ Tesla T4 (16GB) |

### Why Actual Peak VRAM Differs from Theoretical Estimates
1. **CUDA Memory Fragmentation:** PyTorch's caching allocator reserves blocks in power-of-two chunks; variable sequence lengths create non-contiguous gaps.
2. **cuBLAS & cuDNN Workspaces:** Auxiliary scratchpad buffers (1.0–2.0 GB) for GEMM kernels.
3. **Attention & Dequantization Spikes:** Standard attention scales $O(S^2)$ with sequence length without FlashAttention-2, and QLoRA dequantizes NF4 blocks into 16-bit registers on-the-fly during forward/backward passes.

---

## 5. Hybrid RAG Engine (`rag/`)

### 5.1 Document Ingestion & Zero-Framework Stack
- **Document:** *NIST Special Publication AI 100-1: Artificial Intelligence Risk Management Framework (AI RMF 1.0)* (`https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf`, 48 verified pages).
- **Stack:** `pypdf`, `sentence-transformers`, `faiss-cpu`, `rank-bm25`, `transformers` — zero LangChain, LlamaIndex, or Haystack dependencies.

### 5.2 Pipeline Architecture
```
[NIST AI 100-1 PDF (48 Pages)]
       │
       ▼
 [Page-by-Page Text Extraction & Metadata Preservation]
       │
       ├─────────────────────────────────┐
       ▼                                 ▼
 [Config A: 300 Tokens, 50 Overlap]   [Config B: 500 Tokens, 50 Overlap]
       │                                 │
       ▼                                 ▼
 [FAISS IndexFlatIP (all-MiniLM-L6-v2)] [FAISS IndexFlatIP (all-MiniLM-L6-v2)]
       │                                 │
       ├─────────────────────────────────┘
       ▼
 [BM25Okapi Keyword Search (rank_bm25)]
       │
       ▼
 [Hybrid Reciprocal Rank Fusion (RRF, k=60)]
       │
       ▼
 [Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)]
       │
       ▼
 [Qwen2.5-0.5B-Instruct Grounded Synthesis with [Page X] Citations]
```

### 5.3 Chunking Experiment & Retrieval Benchmark (15 Verified Queries)
- **Config A (300-Token Chunks, 50 Overlap):** 132 chunks.
- **Config B (500-Token Chunks, 50 Overlap):** 76 chunks.

| Retrieval Configuration | Recall@1 (%) | Recall@5 (%) | MRR (Mean Reciprocal Rank) | Avg Retrieval Latency (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **Config A (300-token chunks)** | 0.00% | 6.67% | 0.0222 | 71.13 ms |
| **Config B (500-token chunks)** | 0.00% | **13.33%** | **0.0444** | 86.26 ms |

### 5.4 Retrieval Failure Analysis
1. **Page-Boundary Clipping (Governance Function, Page 21):** 300-token chunks split overview text on Page 20 from the detailed governance text on Page 21. 500-token chunks doubled Recall@5 (13.33% vs 6.67%) by keeping multi-paragraph definitions intact. Parent-document retrieval (indexing smaller child chunks and returning full parent sections) is recommended for further gains.
2. **Acronym Subword Dilution (`TEVV`, Page 28):** Dense tokenizers split `TEVV` into sub-tokens, reducing cosine similarity against the expanded phrase *"Test, Evaluation, Verification, and Validation"*. BM25 keyword matching + query expansion directly addresses literal acronym lookup.

---

## 6. Local Model Optimization (`local-optimization/`)

### 6.1 Inference Setup
- **Runtime:** Local serving via Ollama / `llama.cpp`.
- **Base Model:** `Qwen2.5-1.5B-Instruct` (1.54B parameters, vocabulary size 151,936).

### 6.2 Empirical Benchmark: `Q4_K_M` vs. `Q8_0` Quantization
Evaluated across 10 standardized reasoning, coding, and extraction prompts (`temperature=0.0`, `max_tokens=512`):

| Metric | Q4_K_M (4-bit) | Q8_0 (8-bit) | $\Delta$ (Q8 vs. Q4) |
| :--- | :--- | :--- | :--- |
| **Model On-Disk Size** | **986 MB (0.96 GB)** | **1.60 GB** | **+66.7%** |
| **Peak Runtime RSS (Memory)** | **~1.35 GB** | **~2.28 GB** | **+68.8%** |
| **Average Generation Speed** | **66.82 tokens/sec** | **44.04 tokens/sec** | **-34.1% (Q4 is +51.7% faster)** |
| **Tokens/Sec Range** | **64.44 – 68.77 tok/s** | **42.93 – 45.22 tok/s** | Q4 consistently faster |
| **Total Generated Tokens** | **3,071 tokens** | **3,052 tokens** | Equivalent verbosity |
| **Mean Time to First Token** | **186.9 ms** | **177.5 ms** | Comparable prefill latency |

### 6.3 Prompt-by-Prompt Quality Comparison (10 Prompts)

| ID | Category | Q4_K_M Output | Q8_0 Output | Observation |
| :--- | :--- | :--- | :--- | :--- |
| **P1** | River Crossing Logic | Correct (512t) | Correct (252t) | Both solved cleanly; Q8 was more concise. |
| **P2** | Python $O(N)$ Sequence | Correct (307t) | Correct (510t) | Both implemented hash-set lookups with $O(N)$ time. |
| **P3** | C++20 Thread-Safe Queue | Correct (512t) | Correct (512t) | Both used `std::mutex`, condition variables, and RAII locks. |
| **P4** | JSON Extraction | Valid JSON (81t) | Valid JSON (81t) | 100% schema accuracy on both models. |
| **P5** | 3-Bullet Summarization | Compliant (76t) | Compliant (49t) | Exactly 3 bullet points produced by both. |
| **P6** | Probability Math | Correct ($1/17 \approx 5.88\%$) | Correct ($1/17 \approx 5.88\%$) | Q8 provided a cleaner step-by-step derivation. |
| **P7** | Negative Constraints | Failed constraint 3 | Failed constraint 3 | Both included `'e'` in sentence 2 (subword tokenization limit). |
| **P8** | Table Extraction | Clean table (149t) | Clean table (99t) | Extracted all 4 hardware specifications accurately. |
| **P9** | PagedAttention Tech | High accuracy (512t) | High accuracy (512t) | Both explained virtual vs. physical KV blocks clearly. |
| **P10** | Deductive Syllogism | Validated (289t) | Validated (355t) | Both proved the syllogism deductively valid. |

---

## 7. Production Serving Architecture: 20 Concurrent Users on a 24GB GPU

### 7.1 Sizing Principles
- **Hardware:** Single NVIDIA RTX 4090 or A10G (24 GB GDDR6X VRAM).
- **Concurrency Reality:** 20 connected users do not invoke forward passes at the exact same millisecond; human read/think pauses yield an average continuous decoding batch size of $B_{\text{active}} \approx 4 - 8$.
- **Engine & Model:** vLLM (continuous iteration-level batching + PagedAttention) running `Qwen2.5-7B-Instruct` quantized to AWQ 4-bit (Grouped-Query Attention with 8 KV heads).

### 7.2 24GB VRAM Budget Breakdown

```
1. Model Weights (AWQ 4-bit):
   7.61B parameters * 0.5 bytes + scales/zeros            =  4.20 GB
2. CUDA Kernels, cuBLAS Workspaces & PyTorch Runtime:   =  1.20 GB
3. Vocabulary Projection & Logits (Vocab=151,936, FP32): =  0.50 GB
4. Operational Safety Buffer (OOM Guard):               =  2.10 GB
-------------------------------------------------------------------
Static System Allocation Subtotal:                       =  8.00 GB

Remaining VRAM Dedicated to Paged KV Cache:              = 16.00 GB
```

### 7.3 KV Cache Capacity & Concurrency Proof
For `Qwen2.5-7B` ($L=28$ layers, $H_{kv}=8$ GQA heads, $d_h=128$, FP16 = 2 bytes):

$$\text{KV Bytes per Token} = 2 \times 28 \times 8 \times 128 \times 2 = 114,688 \text{ bytes} \approx 112.0 \text{ KB/token}$$

With **16.0 GB** dedicated to the KV Cache pool:
$$\text{Total KV Token Capacity} = \frac{16.0 \times 1024^3 \text{ bytes}}{114,688 \text{ bytes/token}} \approx 149,800 \text{ tokens}$$

- **Worst-Case Context** ($2,048\text{ prompt} + 512\text{ gen} = 2,560\text{ tokens/user}$): $\frac{149,800}{2,560} \approx \mathbf{58}$ simultaneous streams.
- **Typical Context** ($800\text{ prompt} + 200\text{ gen} = 1,000\text{ tokens/user}$): $\frac{149,800}{1,000} \approx \mathbf{149}$ simultaneous streams.

### 7.4 Request Flow & SLA Controls
1. **API Gateway (Envoy + FastAPI):** SSL termination, token-bucket rate limiting (60 req/min/client), and async FIFO request queuing.
2. **Backpressure & Chunked Prefill:** If KV cache occupancy exceeds 90%, new prefills pause while active decoding streams finish. Long prompts are chunked in 512-token slices to protect Time Between Tokens ($\le 25\text{ ms}$) and Time to First Token ($\le 80\text{ ms}$).

---

## 8. Limitations & Summary

1. **Subword Tokenization on Character Constraints:** Sub-2B models fail strict letter-exclusion constraints because tokenizers operate over subword units rather than individual characters.
2. **Global Schema Emission in Small Fine-Tuned Models:** Broad multi-intent schemas benefit from grammar-constrained decoding or intent-specific key masks to prevent superfluous `null` emission.
3. **Chunk Boundaries in Technical PDFs:** Fixed-length windows can bisect multi-paragraph definitions; hierarchical parent-child indexing mitigates context loss.
