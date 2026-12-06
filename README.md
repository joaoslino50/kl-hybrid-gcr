# Graph-Constrained Reasoning for Reliable LLM Question Answering (`kl-hybrid-gcr`)

A 3-stage hybrid **Knowledge Graph Question Answering (KGQA)** research pipeline combining **G-Retriever's** Prize-Collecting Steiner Tree (PCST) subgraph retrieval with **Graph-Constrained Reasoning (GCR)** via a localized prefix `KGTrie`.

---

## 1. Architecture Overview

```text
  [Question + Entities]
           │
           ▼
  ┌───────────────────────────────────────────────────────────────────┐
  │ Stage 1: Graph Acquisition (`src/acquisition/`)                   │
  │  • Benchmarks: `rmanluo/RoG-webqsp` & `rmanluo/RoG-cwq` (Freebase)│
  │  • Open-world: Live L-hop Wikidata SPARQL + PyVis HTML export     │
  └───────────────────────────────────────────────────────────────────┘
           │  SubgraphData (Full L-hop neighborhood)
           ▼
  ┌───────────────────────────────────────────────────────────────────┐
  │ Stage 2: Subgraph Retrieval (`src/retrieval/`)                    │
  │  • SentenceBERT question/node/relation embeddings                 │
  │  • Prize-Collecting Steiner Tree (`pcst_fast`) pruning            │
  └───────────────────────────────────────────────────────────────────┘
           │  SubgraphData (Compact, question-relevant subgraph)
           ▼
  ┌───────────────────────────────────────────────────────────────────┐
  │ Stage 3: Graph-Constrained Decoding (`src/decoding/`)             │
  │  • BFS path indexing + Prefix `KGTrie` + `KGTrieLogitsProcessor`  │
  │  • Shared `Meta-Llama-3-8B-Instruct` constrained path & QA        │
  └───────────────────────────────────────────────────────────────────┘
           │  ReasoningOutput (Generated KG paths, final answer, ms)
           ▼
  [Evaluation & Error Analysis (`src/evaluation/`, `scripts/analyze_errors.py`)]
  Hit@1 | F1 | Faithful Reasoning Ratio | Answer-Path Recall | Trie Size | Latency
```

### Evaluated Methods (`ALL_MODES`)
- **`llm_only_zero_shot`**: Parametric `Llama-3-8B-Instruct` without KG access (zero-shot).
- **`llm_only_cot`**: Parametric `Llama-3-8B-Instruct` structured Chain-of-Thought without KG.
- **`standard_rag`**: Top-$k$ SentenceBERT triple retrieval + unconstrained `Llama-3-8B-Instruct` path & answer generation.
- **`rog`**: Reasoning on Graphs (unconstrained LLM relation-path planning + KG path grounding + answer deduction).
- **`full_gcr`**: Full-KG Graph-Constrained Reasoning (`KGTrie` over unpruned $L$-hop BFS paths without PCST).
- **`hybrid` *(Ours)***: PCST subgraph pruning + localized `KGTrie` constrained beam decoding + grounded answer deduction.

---

## 2. Repository Structure

```text
kl-hybrid-gcr/
├── configs/
│   └── default.yaml           # PCST, KGTrie, Llama-3-8B, and baseline hyperparameters
├── notebooks/
│   └── colab_runner.ipynb     # One-click Google Colab GPU runner (crash-safe to Drive)
├── src/
│   ├── utils/                 # `device.py` (CUDA -> MPS -> CPU) & `types.py` contracts
│   ├── acquisition/           # WebQSP/CWQ HF loader, Wikidata SPARQL, PyVis HTML export
│   ├── retrieval/             # SentenceBERT `GraphEmbedder` & `PCSTRetriever`
│   ├── decoding/              # `KGTrie`, `ConstrainedPathGenerator`, `FinalAnswerReasoner`
│   ├── baselines/             # `llm_only.py`, `standard_rag.py`, `rog.py`
│   └── evaluation/            # Hit@1, F1, Faithfulness, Answer-Path Recall, Latency
├── scripts/
│   ├── verify_setup.py        # Smoke test for dependencies, device, and KGTrie masking
│   ├── run_pipeline.py        # Single/multi-mode CLI entry point + PyVis HTML export
│   ├── eval_retrieval.py      # Fast SentenceBERT + PCST recall benchmark (no LLM needed)
│   ├── eval_baselines.py      # Crash-safe JSONL batch evaluator (`--mode all --resume`)
│   ├── analyze_errors.py      # Automated Checkpoint 2 tables, 5-bucket error analysis & cases
│   └── debug_pcst.py          # Diagnostic inspection of PCST prizes/costs
└── tests/
    └── test_interfaces.py     # Pytest suite covering data contracts, BFS Trie, baselines & errors
```

---

## 3. Environment Setup

Compatible with **NVIDIA GPUs (`cuda` / Google Colab)**, **Apple Silicon (`mps`)**, and **CPU** on Python 3.11.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Hugging Face Authentication (for gated `meta-llama/Meta-Llama-3-8B-Instruct`)
No OpenAI API key is required — all stages share `Meta-Llama-3-8B-Instruct` in GPU VRAM by default (`OPENAI_API_KEY` is optional only if overriding with `--openai-model gpt-4o-mini`). Set `HF_TOKEN` in `.env` or log in via `huggingface_hub` on Colab:
```ini
HF_TOKEN=hf_...
```

---

## 4. Verification, Evaluation & Error Analysis

### 1. Local Verification & Unit Tests
```bash
python scripts/verify_setup.py
pytest
python scripts/run_pipeline.py --source mock --mode all --use-mock-models
```

### 2. PCST Retrieval Evaluation (Runs Locally on CPU/MPS — No LLM Needed)
```bash
python scripts/eval_retrieval.py --source webqsp --max-samples 200
python scripts/eval_retrieval.py --source cwq --max-samples 200
```

### 3. Full Benchmark Evaluation Across All 6 Modes (Colab GPU, Crash-Safe `--resume`)
```bash
# Evaluate all 6 modes on WebQSP & CWQ (incremental JSONL + --resume)
python scripts/eval_baselines.py --mode all --source webqsp --max-samples 100 --resume --out-dir outputs
python scripts/eval_baselines.py --mode all --source cwq --max-samples 100 --resume --out-dir outputs
```

### 4. Generate Checkpoint 2 Comparison Tables & Error Analysis Report
```bash
python scripts/analyze_errors.py --input-dir outputs --source webqsp
python scripts/analyze_errors.py --input-dir outputs --source cwq
```

### 5. Live Wikidata Open-World Demo & Interactive PyVis Visualization
```bash
python scripts/run_pipeline.py --source wikidata --mode hybrid --export-html outputs/wikidata_demo.html
```

---

## 5. References

1. L. Luo et al., *Graph-constrained Reasoning: Faithful Reasoning on Knowledge Graphs with Large Language Models*, ICML 2025.
2. X. He et al., *G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering*, NeurIPS 2024.
3. L. Chen et al., *Plan-on-Graph: Self-Correcting Adaptive Planning of Large Language Model on Knowledge Graphs*, NeurIPS 2024.
4. L. Luo et al., *Reasoning on Graphs: Faithful and Interpretable Large Language Model Reasoning*, ICLR 2024.
