#!/usr/bin/env python3
"""Crash-safe Checkpoint 2 batch evaluator across all KGQA modes on WebQSP / CWQ.

Supported modes (`--mode`):
  - llm_only_zero_shot : Parametric LLM without KG (zero-shot)
  - llm_only_cot       : Parametric LLM without KG (structured Chain-of-Thought)
  - standard_rag       : Top-k SentenceBERT triple retrieval + unconstrained LLM
  - rog                : Reasoning on Graphs (unconstrained relation planning + KG grounding)
  - full_gcr           : Graph-Constrained Reasoning (`KGTrie` over full L-hop subgraph)
  - hybrid             : Proposed Hybrid (`PCST` subgraph pruning + localized `KGTrie`)
  - all                : Runs all 6 modes on the exact same benchmark questions sharing GPU VRAM

Every completed question is flushed immediately to JSONL so Colab disconnects lose zero work:
re-run with `--resume` to pick up seamlessly from the last completed question.

Examples (from repo root):
  python scripts/eval_baselines.py --mode all --source webqsp --max-samples 100 --resume
  python scripts/eval_baselines.py --mode all --source cwq --max-samples 100 --resume
  python scripts/eval_baselines.py --mode hybrid --source webqsp --max-samples 200 --resume
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml

from src.acquisition.dataset_loader import BenchmarkDatasetLoader, load_mock_subgraphs
from src.baselines.llm_only import LLMOnlyBaseline
from src.baselines.rog import RoGBaseline
from src.baselines.standard_rag import StandardRAGBaseline
from src.decoding.constrained_llm import ConstrainedPathGenerator
from src.decoding.final_reasoner import FinalAnswerReasoner
from src.evaluation.metrics import (
    check_gold_in_paths,
    compute_answer_path_recall,
    compute_entity_pair_faithfulness,
    compute_f1,
    compute_faithful_reasoning_ratio,
    compute_hit_at_1,
)
from src.retrieval.embedder import GraphEmbedder
from src.retrieval.pcst_retriever import PCSTRetriever
from src.utils.device import get_device
from src.utils.types import SubgraphData

ALL_MODES: tuple[str, ...] = (
    "llm_only_zero_shot",
    "llm_only_cot",
    "standard_rag",
    "rog",
    "full_gcr",
    "hybrid",
)


def read_done(path: Path) -> list[dict[str, Any]]:
    """Load existing JSONL rows for crash-safe `--resume`."""
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def resolve_jsonl_path(
    mode: str,
    source: str,
    max_samples: int,
    out_arg: str | None,
    out_dir_arg: str | None,
    multi_mode: bool,
) -> Path:
    """Determine the target JSONL output path for `mode`."""
    if out_arg and not multi_mode:
        return Path(out_arg).expanduser().resolve()
    base_dir = (
        Path(out_dir_arg).expanduser().resolve()
        if out_dir_arg
        else (Path(out_arg).expanduser().resolve() if out_arg else REPO_ROOT / "outputs")
    )
    return base_dir / f"{mode}_{source}_{max_samples}.jsonl"


def summarize_rows(mode: str, source: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-question JSONL metrics into a summary dictionary."""
    n = len(rows)
    if n == 0:
        return {}
    ok = [r for r in rows if not r.get("error")]
    return {
        "mode": mode,
        "source": source,
        "num_samples": n,
        "num_failed": n - len(ok),
        "hit_at_1": statistics.fmean(float(r.get("hit1", r.get("hit_at_1", 0.0))) for r in rows),
        "f1": statistics.fmean(float(r.get("f1", 0.0)) for r in rows),
        "faithful_reasoning_ratio": statistics.fmean(
            float(r.get("faithful_reasoning_ratio", 0.0)) for r in rows
        ),
        "entity_pair_faithfulness": statistics.fmean(
            float(r.get("entity_pair_faithfulness", 0.0)) for r in rows
        ),
        "recall_full": statistics.fmean(float(r.get("recall_full", 0.0)) for r in rows),
        "answer_path_recall": statistics.fmean(
            float(r.get("recall_active", r.get("answer_path_recall", 0.0))) for r in rows
        ),
        "mean_triples_in": statistics.fmean(float(r.get("triples_in", 0)) for r in rows),
        "mean_triples_active": statistics.fmean(float(r.get("triples_active", 0)) for r in rows),
        "mean_trie_nodes": statistics.fmean(float(r.get("trie_nodes", 0)) for r in rows),
        "mean_trie_build_ms": (
            statistics.fmean(float(r.get("trie_build_ms", 0.0)) for r in ok) if ok else 0.0
        ),
        "mean_latency_ms": (
            statistics.fmean(float(r.get("latency_ms", 0.0)) for r in ok) if ok else 0.0
        ),
        "median_latency_ms": (
            statistics.median(float(r.get("latency_ms", 0.0)) for r in ok) if ok else 0.0
        ),
    }


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    p = argparse.ArgumentParser(
        description="Crash-safe Checkpoint 2 batch evaluator for WebQSP and CWQ."
    )
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    p.add_argument(
        "--mode",
        required=True,
        choices=[*ALL_MODES, "all"],
        help="Single mode or 'all' to evaluate all baselines + hybrid on the same samples.",
    )
    p.add_argument("--source", choices=["webqsp", "cwq", "mock"], default="webqsp")
    p.add_argument("--split", default="test")
    p.add_argument("--max-samples", type=int, default=100)
    p.add_argument(
        "--model",
        default=None,
        help="Override HF CausalLM checkpoint (defaults to configs/default.yaml).",
    )
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument(
        "--openai-model",
        default=None,
        help="Optional OpenAI model (e.g. gpt-4o-mini) to override final answer reasoner.",
    )
    p.add_argument("--top-k", type=int, default=None, help="Override top-k triples for standard_rag")
    p.add_argument("--num-beams", type=int, default=None, help="Override beam width for GCR/Hybrid")
    p.add_argument("--out", default=None, help="Output JSONL file (single mode) or directory ('all')")
    p.add_argument("--out-dir", default=None, help="Directory for JSONL and summary outputs")
    p.add_argument("--resume", action="store_true", help="Resume from existing JSONL files")
    p.add_argument("--use-mock-models", action="store_true", help="Run offline with mock models")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    ret_cfg = cfg.get("retrieval", {})
    pcst_cfg = ret_cfg.get("pcst", {})
    dec_cfg = cfg.get("decoding", {})
    pgen_cfg = dec_cfg.get("path_generator", {})
    fres_cfg = dec_cfg.get("final_reasoner", {})
    base_cfg = cfg.get("baselines", {})
    rog_cfg = base_cfg.get("rog", {})

    hf_model = args.model or pgen_cfg.get("model_name", "meta-llama/Meta-Llama-3-8B-Instruct")
    reasoner_model = args.openai_model or args.model or fres_cfg.get("model_name", hf_model)
    modes_to_run = list(ALL_MODES) if args.mode == "all" else [args.mode]
    multi_mode = len(modes_to_run) > 1

    device = get_device()
    print(
        f"Device: {device} | modes: {modes_to_run} | source: {args.source}/{args.split} "
        f"| max_samples: {args.max_samples}"
    )

    # Materialize target benchmark slice once so all modes evaluate the exact same questions
    if args.source == "mock":
        subgraphs: list[SubgraphData] = load_mock_subgraphs()[: args.max_samples]
    else:
        loader = BenchmarkDatasetLoader(
            dataset_name=args.source, split=args.split, streaming=True
        )
        subgraphs = loader.load(max_samples=args.max_samples)

    if not subgraphs:
        print("No samples loaded.")
        return 1
    print(f"Loaded {len(subgraphs)} subgraphs from {args.source}/{args.split}.")

    # Shared components (loaded lazily / warmed up once in VRAM)
    embedder = GraphEmbedder(
        model_name=ret_cfg.get("embedder_model", "sentence-transformers/all-MiniLM-L6-v2"),
        device=device,
        batch_size=int(ret_cfg.get("batch_size", 64)),
        use_mock=args.use_mock_models,
    )
    pcst_retriever = PCSTRetriever(
        embedder=embedder,
        topk_nodes=int(pcst_cfg.get("topk_nodes", 50)),
        topk_edges=int(pcst_cfg.get("topk_edges", 50)),
        base_edge_cost=float(pcst_cfg.get("base_edge_cost", 0.2)),
        anchor_prize=float(pcst_cfg.get("anchor_prize", 4.0)),
        num_clusters=int(pcst_cfg.get("num_clusters", 1)),
        pruning=str(pcst_cfg.get("pruning", "gw")),
    )
    path_generator = ConstrainedPathGenerator(
        model_name=hf_model,
        max_path_hops=int(pgen_cfg.get("max_path_hops", 2)),
        max_paths_in_trie=int(pgen_cfg.get("max_paths_in_trie", 1024)),
        num_beams=int(args.num_beams or pgen_cfg.get("num_beams", 5)),
        max_new_tokens=int(pgen_cfg.get("max_new_tokens", 64)),
        device=device,
        use_mock=args.use_mock_models,
    )
    full_gcr_max_paths = int(pgen_cfg.get("full_gcr_max_paths", 4096))
    reasoner = FinalAnswerReasoner(
        model_name=reasoner_model,
        temperature=float(fres_cfg.get("temperature", 0.0)),
        max_tokens=args.max_new_tokens,
        device=device,
        use_mock=args.use_mock_models,
    )
    if reasoner.is_openai_model and not reasoner.api_key and not args.use_mock_models:
        print(
            "ERROR: OPENAI_API_KEY not found for OpenAI model. Omit --openai-model to run on "
            "GPU with Hugging Face, or set OPENAI_API_KEY in .env."
        )
        return 1

    if any(m in {"standard_rag", "rog", "hybrid"} for m in modes_to_run):
        embedder.warmup()
    if any(m in {"full_gcr", "hybrid"} for m in modes_to_run):
        path_generator.warmup()
    if any(m in {"standard_rag", "rog", "full_gcr", "hybrid"} for m in modes_to_run):
        reasoner.warmup()

    # Cache PCST-pruned subgraphs when running hybrid (or reuse if needed)
    pcst_cache: dict[str, tuple[SubgraphData, float]] = {}

    summaries: dict[str, dict[str, Any]] = {}
    written_files: dict[str, str] = {}

    for current_mode in modes_to_run:
        out_path = resolve_jsonl_path(
            mode=current_mode,
            source=args.source,
            max_samples=len(subgraphs),
            out_arg=args.out,
            out_dir_arg=args.out_dir,
            multi_mode=multi_mode,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        written_files[current_mode] = str(out_path)

        rows = read_done(out_path) if args.resume else []
        done_ids = {r["id"] for r in rows}
        if not args.resume and out_path.exists():
            out_path.unlink()

        print(f"\n>>> Running mode: {current_mode} -> {out_path}")
        if done_ids:
            print(f"    Resuming: {len(done_ids)}/{len(subgraphs)} already completed.")

        llm_only_runner = None
        rag_runner = None
        rog_runner = None

        if current_mode in {"llm_only_zero_shot", "llm_only_cot"}:
            llm_only_runner = LLMOnlyBaseline(
                model_name=hf_model,
                mode="cot" if current_mode.endswith("cot") else "zero_shot",
                max_new_tokens=args.max_new_tokens,
                device=device,
                use_mock=args.use_mock_models,
            )
            llm_only_runner.warmup()
        elif current_mode == "standard_rag":
            top_k = int(args.top_k or base_cfg.get("standard_rag", {}).get("top_k", 10))
            rag_runner = StandardRAGBaseline(embedder=embedder, reasoner=reasoner, top_k=top_k)
        elif current_mode == "rog":
            rog_runner = RoGBaseline(
                model_name=hf_model,
                embedder=embedder,
                reasoner=reasoner,
                max_path_hops=int(rog_cfg.get("max_path_hops", 2)),
                num_plans=int(rog_cfg.get("num_plans", 3)),
                max_grounded_paths=int(rog_cfg.get("max_grounded_paths", 15)),
                max_new_tokens=args.max_new_tokens,
                device=device,
                use_mock=args.use_mock_models,
            )
            rog_runner.warmup()

        t_mode_start = time.perf_counter()
        new_count = 0

        with out_path.open("a", encoding="utf-8") as fh:
            for sg in subgraphs:
                if sg.question_id in done_ids:
                    continue

                active_sg = sg
                retrieval_ms = 0.0
                trie_seqs = 0
                trie_nodes = 0
                trie_build_ms = 0.0
                err: str | None = None

                try:
                    if current_mode == "hybrid":
                        if sg.question_id in pcst_cache:
                            active_sg, retrieval_ms = pcst_cache[sg.question_id]
                        else:
                            t_ret = time.perf_counter()
                            active_sg = pcst_retriever.retrieve(sg)
                            retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
                            pcst_cache[sg.question_id] = (active_sg, retrieval_ms)

                        t_gen = time.perf_counter()
                        paths = path_generator.generate_paths(active_sg)
                        gen_ms = (time.perf_counter() - t_gen) * 1000.0
                        trie_seqs = int(path_generator.last_stats.get("trie_sequences", 0))
                        trie_nodes = int(path_generator.last_stats.get("trie_nodes", 0))
                        trie_build_ms = float(path_generator.last_stats.get("trie_build_ms", 0.0))
                        res = reasoner.deduce_answer(
                            active_sg, paths, prior_latency_ms=retrieval_ms + gen_ms
                        )
                    elif current_mode == "full_gcr":
                        t_gen = time.perf_counter()
                        paths = path_generator.generate_paths(
                            sg, max_paths_override=full_gcr_max_paths
                        )
                        gen_ms = (time.perf_counter() - t_gen) * 1000.0
                        trie_seqs = int(path_generator.last_stats.get("trie_sequences", 0))
                        trie_nodes = int(path_generator.last_stats.get("trie_nodes", 0))
                        trie_build_ms = float(path_generator.last_stats.get("trie_build_ms", 0.0))
                        res = reasoner.deduce_answer(sg, paths, prior_latency_ms=gen_ms)
                    elif current_mode == "standard_rag":
                        assert rag_runner is not None
                        res = rag_runner.answer(sg)
                        active_sg = SubgraphData(
                            question_id=sg.question_id,
                            question=sg.question,
                            q_entities=sg.q_entities,
                            a_entities=sg.a_entities,
                            triples=rag_runner.last_retrieved_triples,
                        )
                    elif current_mode == "rog":
                        assert rog_runner is not None
                        res = rog_runner.answer(sg)
                    elif current_mode in {"llm_only_zero_shot", "llm_only_cot"}:
                        assert llm_only_runner is not None
                        res = llm_only_runner.answer(sg)
                        active_sg = SubgraphData(
                            question_id=sg.question_id,
                            question=sg.question,
                            q_entities=sg.q_entities,
                            a_entities=sg.a_entities,
                            triples=[],
                        )
                    else:
                        raise ValueError(f"Unsupported mode: {current_mode}")

                    pred = res.final_answer
                    gen_paths = res.generated_paths
                    latency = res.latency_ms
                except Exception as exc:
                    pred, gen_paths, latency = "", [], 0.0
                    err = f"{type(exc).__name__}: {exc}"
                    print(f"    [warn] {sg.question_id} failed: {err}")

                hit1 = compute_hit_at_1(pred, sg.a_entities) if pred else 0.0
                f1 = compute_f1(pred, sg.a_entities) if pred else 0.0
                faith = compute_faithful_reasoning_ratio(gen_paths, sg)
                pair_faith = compute_entity_pair_faithfulness(gen_paths, sg)
                rec_full = compute_answer_path_recall(sg)
                rec_active = compute_answer_path_recall(active_sg)
                gold_in_p = check_gold_in_paths(gen_paths, sg.a_entities)

                row = {
                    "id": sg.question_id,
                    "mode": current_mode,
                    "question": sg.question,
                    "q_entities": sg.q_entities,
                    "gold": sg.a_entities,
                    "prediction": pred,
                    "generated_paths": [[asdict(t) for t in path] for path in gen_paths],
                    "hit1": hit1,
                    "hit_at_1": hit1,
                    "f1": f1,
                    "faithful_reasoning_ratio": faith,
                    "entity_pair_faithfulness": pair_faith,
                    "recall_full": rec_full,
                    "recall_active": rec_active,
                    "answer_path_recall": rec_active,
                    "gold_in_paths": gold_in_p,
                    "triples_in": len(sg.triples),
                    "triples_active": len(active_sg.triples),
                    "trie_sequences": trie_seqs,
                    "trie_nodes": trie_nodes,
                    "retrieval_ms": retrieval_ms,
                    "trie_build_ms": trie_build_ms,
                    "latency_ms": latency,
                    "error": err,
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                rows.append(row)
                new_count += 1

                if new_count % 10 == 0:
                    cur_hit = statistics.fmean(float(r["hit1"]) for r in rows)
                    cur_f1 = statistics.fmean(float(r["f1"]) for r in rows)
                    print(
                        f"    [{current_mode}] {len(rows)}/{len(subgraphs)} done "
                        f"| Hit@1={cur_hit:.3f} | F1={cur_f1:.3f}"
                    )

        summary = summarize_rows(current_mode, args.source, rows)
        summaries[current_mode] = summary
        elapsed = time.perf_counter() - t_mode_start
        print(
            f"  Completed {current_mode} (N={summary['num_samples']}, +{new_count} new in {elapsed:.1f}s): "
            f"Hit@1={summary['hit_at_1']:.4f} | F1={summary['f1']:.4f} | "
            f"Faithful={summary['faithful_reasoning_ratio']:.4f} | "
            f"Recall={summary['answer_path_recall']:.4f} | "
            f"Mean={summary['mean_latency_ms']:.0f}ms"
        )

    print("\n" + "=" * 108)
    print(f"Checkpoint 2 Comparison Table ({args.source}/{args.split}, N={len(subgraphs)}, model={hf_model})")
    print("=" * 108)
    print(
        f"{'Mode':<20} | {'Hit@1':>7} | {'F1':>7} | {'Faithful':>9} | "
        f"{'Recall':>7} | {'Triples':>8} | {'TrieNodes':>9} | {'Mean ms':>8}"
    )
    print("-" * 108)
    for m_name, s in summaries.items():
        print(
            f"{m_name:<20} | {s['hit_at_1']:>7.4f} | {s['f1']:>7.4f} | "
            f"{s['faithful_reasoning_ratio']:>9.4f} | {s['answer_path_recall']:>7.4f} | "
            f"{s['mean_triples_active']:>8.1f} | {s['mean_trie_nodes']:>9.1f} | "
            f"{s['mean_latency_ms']:>8.1f}"
        )
    print("=" * 108)

    # Save aggregate summary JSON alongside JSONL files
    summary_dir = Path(next(iter(written_files.values()))).parent
    summary_path = summary_dir / f"summary_{args.source}_{len(subgraphs)}.json"
    summary_payload = {
        "source": args.source,
        "split": args.split,
        "num_samples": len(subgraphs),
        "model": hf_model,
        "files": written_files,
        "summaries": summaries,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Saved aggregate summary JSON to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
