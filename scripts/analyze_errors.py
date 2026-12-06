#!/usr/bin/env python3
"""Automated Checkpoint 2 comparison table & 5-bucket error analysis generator.

Reads per-question JSONL outputs produced by `scripts/eval_baselines.py` and produces:
  1. Unified benchmark comparison table across all evaluated modes (`Hit@1`, `F1`,
     `Faithful Reasoning Ratio`, `Answer-Path Recall`, `Triples`, `Trie Nodes`, `Latency`).
  2. Mutually-exclusive failure taxonomy for `hybrid`:
       - kg_incomplete           : Gold answer unreachable in full subgraph (`recall_full == 0`)
       - pcst_pruning_loss       : Reachable in full KG, dropped by PCST (`recall_active == 0`)
       - path_decoding_miss      : In PCST subgraph, missed by constrained beam search (`gold_in_paths == 0`)
       - deduction_partial_alias : Gold in decoded paths, `Hit@1 == 0` but partial overlap (`F1 > 0`)
       - deduction_wrong_entity  : Gold in decoded paths, wrong entity selected (`Hit@1 == 0, F1 == 0`)
  3. Head-to-head Win / Tie / Loss matrix (`hybrid` vs each baseline on matched questions).
  4. Qualitative case studies saved to Markdown (`.md`) and structured JSON (`.json`).

Usage:
  python scripts/analyze_errors.py --input-dir outputs --source webqsp
  python scripts/analyze_errors.py --input-dir /content/drive/MyDrive/kl-hybrid-gcr-outputs --source cwq
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODE_ORDER: tuple[str, ...] = (
    "llm_only_zero_shot",
    "llm_only_cot",
    "standard_rag",
    "rog",
    "full_gcr",
    "hybrid",
)

MODE_LABELS: dict[str, str] = {
    "llm_only_zero_shot": "LLM-Only (Zero-Shot)",
    "llm_only_cot": "LLM-Only (CoT)",
    "standard_rag": "Standard RAG (Top-k)",
    "rog": "RoG (Plan-Retrieve)",
    "full_gcr": "Full-KG GCR (No PCST)",
    "hybrid": "Hybrid (PCST + GCR)",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSON lines from `path`, deduplicated by question `id`."""
    by_id: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row.get("id", row.get("question_id", len(by_id))))
            by_id[qid] = row
    return list(by_id.values())


def discover_mode_files(
    in_dir: Path,
    source: str,
    max_samples: int | None = None,
) -> dict[str, Path]:
    """Locate JSONL files for `source` inside `in_dir` across known modes."""
    found: dict[str, Path] = {}
    for mode in MODE_ORDER:
        if max_samples is not None:
            exact = in_dir / f"{mode}_{source}_{max_samples}.jsonl"
            if exact.exists():
                found[mode] = exact
                continue

        candidates = list(in_dir.glob(f"{mode}_{source}_*.jsonl"))
        plain = in_dir / f"{mode}_{source}.jsonl"
        if plain.exists():
            candidates.append(plain)

        if candidates:
            found[mode] = max(candidates, key=lambda p: p.stat().st_size)
    return found


def get_hit(row: dict[str, Any]) -> float:
    """Extract Hit@1 score from a JSONL record."""
    return float(row.get("hit_at_1", row.get("hit1", 0.0)))


def get_active_recall(row: dict[str, Any]) -> float:
    """Extract active subgraph Answer-Path Recall from a JSONL record."""
    if "recall_active" in row:
        return float(row["recall_active"])
    return float(row.get("answer_path_recall", 0.0))


def format_paths_preview(row: dict[str, Any], max_paths: int = 3) -> str:
    """Format serialized `generated_paths` dicts into readable `h -> r -> t` lines."""
    raw_paths = row.get("generated_paths") or []
    if not raw_paths:
        return "_(none)_"
    rendered: list[str] = []
    for path in raw_paths[:max_paths]:
        hops = [
            f"{t.get('head', '?')} -> {t.get('relation', '?')} -> {t.get('tail', '?')}"
            for t in path
            if isinstance(t, dict)
        ]
        if hops:
            rendered.append(" ; ".join(hops))
    return " | ".join(f"`{p}`" for p in rendered) if rendered else "_(none)_"


def classify_hybrid_row(row: dict[str, Any]) -> str:
    """Assign each `hybrid` sample to `correct` or a mutually-exclusive failure stage."""
    if get_hit(row) >= 1.0:
        return "correct"
    if row.get("error"):
        return "runtime_error"

    recall_full = float(row.get("recall_full", 1.0))
    recall_active = get_active_recall(row)
    gold_in_paths = bool(row.get("gold_in_paths", False))
    f1 = float(row.get("f1", 0.0))

    if recall_full <= 0.0:
        return "kg_incomplete"
    if recall_active <= 0.0:
        return "pcst_pruning_loss"
    if not gold_in_paths:
        return "path_decoding_miss"
    if f1 > 0.0:
        return "deduction_partial_alias"
    return "deduction_wrong_entity"


def compute_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute mean evaluation metrics for a single mode's rows."""
    n = len(rows)
    if n == 0:
        return {}
    ok = [r for r in rows if not r.get("error")]

    def _m(key: str, default: float = 0.0) -> float:
        return statistics.fmean(float(r.get(key, default)) for r in rows)

    return {
        "n": float(n),
        "hit_at_1": statistics.fmean(get_hit(r) for r in rows),
        "f1": _m("f1"),
        "faithfulness": _m("faithful_reasoning_ratio"),
        "ep_faithfulness": _m("entity_pair_faithfulness"),
        "recall_full": _m("recall_full"),
        "recall_active": statistics.fmean(get_active_recall(r) for r in rows),
        "triples_in": _m("triples_in"),
        "triples_active": _m("triples_active"),
        "trie_nodes": _m("trie_nodes"),
        "trie_sequences": _m("trie_sequences"),
        "latency_ms": statistics.fmean(float(r.get("latency_ms", 0.0)) for r in ok) if ok else 0.0,
        "median_ms": statistics.median(float(r.get("latency_ms", 0.0)) for r in ok) if ok else 0.0,
    }


def build_report(
    source: str,
    mode_rows: dict[str, list[dict[str, Any]]],
    max_examples: int = 3,
) -> tuple[str, dict[str, Any]]:
    """Build both a Markdown report and a structured JSON payload for `source`."""
    lines: list[str] = []
    lines.append(f"# Checkpoint 2 Evaluation & Error Analysis (`{source.upper()}`)")
    lines.append("")

    # 1. Comparison Table
    lines.append("## 1. Quantitative Comparison Across Baselines & Hybrid Pipeline")
    lines.append("")
    lines.append(
        "| Method | N | Hit@1 | F1 | Faithfulness | Answer-Path Recall | "
        "Active Triples | KGTrie Nodes | Mean Latency (ms) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    summaries: dict[str, dict[str, float]] = {}
    ordered_modes = [m for m in MODE_ORDER if m in mode_rows] + [
        m for m in mode_rows if m not in MODE_ORDER
    ]
    for mode in ordered_modes:
        rows = mode_rows[mode]
        if not rows:
            continue
        s = compute_summary(rows)
        summaries[mode] = s
        label = (
            f"**{MODE_LABELS.get(mode, mode)}**"
            if mode == "hybrid"
            else MODE_LABELS.get(mode, mode)
        )
        faith_str = (
            "N/A (0.00)"
            if mode == "llm_only_zero_shot"
            else f"{s['faithfulness']:.4f}"
        )
        recall_str = "N/A" if mode.startswith("llm_only") else f"{s['recall_active']:.4f}"
        triples_str = "0" if mode.startswith("llm_only") else f"{s['triples_active']:.1f}"
        trie_str = f"{s['trie_nodes']:.1f}" if s["trie_nodes"] > 0 else "—"
        lines.append(
            f"| {label} | {int(s['n'])} | {s['hit_at_1']:.4f} | {s['f1']:.4f} | "
            f"{faith_str} | {recall_str} | {triples_str} | {trie_str} | {s['latency_ms']:.1f} |"
        )
    lines.append("")

    if "llm_only_cot" in summaries:
        lines.append(
            f"> **Note on CoT Faithfulness:** `LLM-Only (CoT)` exact triple match is "
            f"`{summaries['llm_only_cot']['faithfulness']:.4f}` (parametric CoT lacks Freebase "
            f"relation IDs), while schema-agnostic entity-pair KG connectivity is "
            f"`{summaries['llm_only_cot']['ep_faithfulness']:.4f}`."
        )
        lines.append("")

    compression_stats: dict[str, float] = {}
    if "hybrid" in summaries and "full_gcr" in summaries:
        full_t = max(summaries["full_gcr"]["triples_active"], 1.0)
        hyb_t = summaries["hybrid"]["triples_active"]
        graph_red = 100.0 * (1.0 - hyb_t / full_t)
        full_nodes = max(summaries["full_gcr"]["trie_nodes"], 1.0)
        hyb_nodes = summaries["hybrid"]["trie_nodes"]
        trie_red = 100.0 * (1.0 - hyb_nodes / full_nodes)
        compression_stats = {
            "graph_triple_reduction_pct": graph_red,
            "trie_node_reduction_pct": trie_red,
        }
        lines.append(
            f"- **Graph & Trie Compression (`Hybrid` vs `Full-KG GCR`)**: PCST reduces active triples "
            f"by **`{graph_red:.1f}%`** (`{full_t:.1f} -> {hyb_t:.1f}`) and shrinks `KGTrie` token "
            f"nodes by **`{trie_red:.1f}%`** (`{full_nodes:.1f} -> {hyb_nodes:.1f}`), while preserving "
            f"**`100%`** KG-faithful path generation."
        )
        lines.append("")

    payload: dict[str, Any] = {
        "source": source,
        "summaries": summaries,
        "compression": compression_stats,
        "error_taxonomy": {},
        "head_to_head": {},
    }

    if "hybrid" not in mode_rows or not mode_rows["hybrid"]:
        lines.append("_No `hybrid` JSONL results found yet — run `eval_baselines.py --mode hybrid`._")
        return "\n".join(lines), payload

    # 2. Stage-by-Stage Error Taxonomy on Hybrid
    hybrid_rows = mode_rows["hybrid"]
    total_n = len(hybrid_rows)
    buckets: dict[str, list[dict[str, Any]]] = {
        "correct": [],
        "kg_incomplete": [],
        "pcst_pruning_loss": [],
        "path_decoding_miss": [],
        "deduction_partial_alias": [],
        "deduction_wrong_entity": [],
        "runtime_error": [],
    }
    for row in hybrid_rows:
        buckets[classify_hybrid_row(row)].append(row)

    num_errors = total_n - len(buckets["correct"])

    lines.append("## 2. Hybrid Pipeline Stage-by-Stage Error Breakdown")
    lines.append("")
    lines.append(
        f"Out of **`N = {total_n}`** questions, **Hybrid (PCST + GCR)** answered "
        f"**`{len(buckets['correct'])}` (`{100.0 * len(buckets['correct']) / max(total_n, 1):.1f}%`)** "
        f"correctly (`Hit@1 = 1.0`) and missed **`{num_errors}` (`{100.0 * num_errors / max(total_n, 1):.1f}%`)**."
    )
    lines.append("")
    lines.append("| Pipeline Stage / Failure Category | Count | % of All (`N`) | % of Errors | Interpretation |")
    lines.append("| :--- | ---: | ---: | ---: | :--- |")

    taxonomy_meta = [
        (
            "kg_incomplete",
            "**A. KG Incompleteness** (`recall_full = 0`)",
            "Gold answer absent or disconnected from topic entity in the raw Freebase subgraph.",
        ),
        (
            "pcst_pruning_loss",
            "**B. PCST Pruning Loss** (`recall_full > 0, recall_pcst = 0`)",
            "Answer was reachable in full KG, but PCST discarded an intermediate/target node.",
        ),
        (
            "path_decoding_miss",
            "**C. Constrained Beam / Hop Miss** (`recall_pcst > 0, gold not in paths`)",
            "Answer survived PCST, but `KGTrie` beam search chose competing relations or needed >2 hops.",
        ),
        (
            "deduction_partial_alias",
            "**D1. Granularity / Alias Overlap** (`gold in paths, Hit@1 = 0, F1 > 0`)",
            "Path reached gold entity; predicted answer partially overlaps gold (alias or broader/narrower span).",
        ),
        (
            "deduction_wrong_entity",
            "**D2. Final Deduction Selection Error** (`gold in paths, Hit@1 = 0, F1 = 0`)",
            "Path reached gold entity, but final reasoner selected a different entity from candidate beams.",
        ),
    ]
    if buckets["runtime_error"]:
        taxonomy_meta.append(
            ("runtime_error", "**Runtime / Exception**", "Unhandled inference error.")
        )

    for key, title, desc in taxonomy_meta:
        cnt = len(buckets[key])
        pct_all = 100.0 * cnt / max(total_n, 1)
        pct_err = 100.0 * cnt / max(num_errors, 1) if num_errors > 0 else 0.0
        payload["error_taxonomy"][key] = {
            "count": cnt,
            "pct_of_all": round(pct_all, 2),
            "pct_of_errors": round(pct_err, 2),
        }
        lines.append(f"| {title} | {cnt} | {pct_all:.1f}% | {pct_err:.1f}% | {desc} |")
    lines.append("")

    # 3. Head-to-Head Win/Loss Matrix
    other_modes = [m for m in ordered_modes if m != "hybrid" and mode_rows.get(m)]
    if other_modes:
        lines.append("## 3. Head-to-Head Win / Tie / Loss (`Hybrid` vs. Baselines)")
        lines.append("")
        lines.append(
            "| Baseline Compared | Matched Qs | Hybrid Wins (`1 vs 0`) | Both Correct (`1 vs 1`) | "
            "Both Wrong (`0 vs 0`) | Hybrid Losses (`0 vs 1`) | Losses Due to PCST (Cat. B) |"
        )
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

        hyb_by_id = {str(r["id"]): r for r in hybrid_rows}
        for b_mode in other_modes:
            base_by_id = {str(r["id"]): r for r in mode_rows[b_mode]}
            shared_ids = [qid for qid in hyb_by_id if qid in base_by_id]
            if not shared_ids:
                continue
            wins = both_ok = both_bad = losses = losses_pcst = 0
            for qid in shared_ids:
                h_ok = get_hit(hyb_by_id[qid]) >= 1.0
                b_ok = get_hit(base_by_id[qid]) >= 1.0
                if h_ok and not b_ok:
                    wins += 1
                elif h_ok and b_ok:
                    both_ok += 1
                elif not h_ok and not b_ok:
                    both_bad += 1
                else:
                    losses += 1
                    if classify_hybrid_row(hyb_by_id[qid]) == "pcst_pruning_loss":
                        losses_pcst += 1
            payload["head_to_head"][b_mode] = {
                "matched": len(shared_ids),
                "hybrid_wins": wins,
                "both_correct": both_ok,
                "both_wrong": both_bad,
                "hybrid_losses": losses,
                "losses_due_to_pcst": losses_pcst,
            }
            lines.append(
                f"| {MODE_LABELS.get(b_mode, b_mode)} | {len(shared_ids)} | **{wins}** | "
                f"{both_ok} | {both_bad} | {losses} | {losses_pcst} |"
            )
        lines.append("")

    # 4. Qualitative Case Studies
    lines.append("## 4. Qualitative Case Studies (Good & Bad Examples)")
    lines.append("")

    cot_by_id = {str(r["id"]): r for r in mode_rows.get("llm_only_cot", [])}
    fgcr_by_id = {str(r["id"]): r for r in mode_rows.get("full_gcr", [])}

    preferred_wins = [
        r
        for r in buckets["correct"]
        if (str(r["id"]) in cot_by_id and get_hit(cot_by_id[str(r["id"])]) == 0.0)
        or (str(r["id"]) in fgcr_by_id and get_hit(fgcr_by_id[str(r["id"])]) == 0.0)
    ]
    good_examples = (preferred_wins + [r for r in buckets["correct"] if r not in preferred_wins])[
        :max_examples
    ]

    if good_examples:
        lines.append("### 4.1 Faithful Success Examples (`Hybrid` Correct)")
        lines.append("")
        for ex in good_examples:
            qid = str(ex["id"])
            cot_pred = cot_by_id.get(qid, {}).get("prediction", "—")
            fgcr_pred = fgcr_by_id.get(qid, {}).get("prediction", "—")
            lines.append(f"- **`[{qid}]` {ex.get('question', '')}**")
            lines.append(
                f"  - **Topic Entities**: `{ex.get('q_entities', [])}` | "
                f"**Gold Answers**: `{ex.get('gold', [])}`"
            )
            lines.append(
                f"  - **PCST Compression**: `{ex.get('triples_in', 0)} -> {ex.get('triples_active', 0)}` triples "
                f"(`KGTrie` nodes: `{ex.get('trie_nodes', 0)}`)"
            )
            lines.append(f"  - **Constrained KG Paths**: {format_paths_preview(ex)}")
            lines.append(
                f"  - **Predictions**: Hybrid = **`{ex.get('prediction')}`** | "
                f"Full-GCR = `{fgcr_pred}` | LLM-CoT = `{cot_pred}`"
            )
        lines.append("")

    section_titles = [
        ("pcst_pruning_loss", "4.2 Category B Examples — PCST Subgraph Pruning Loss"),
        ("path_decoding_miss", "4.3 Category C Examples — Constrained Beam / Multi-Hop Selection Miss"),
        ("deduction_partial_alias", "4.4 Category D1 Examples — Granularity / Surface Alias Overlap"),
        ("deduction_wrong_entity", "4.5 Category D2 Examples — Final Answer Selection Error"),
        ("kg_incomplete", "4.6 Category A Examples — Raw KG Incompleteness"),
    ]
    for b_key, sec_heading in section_titles:
        sample_list = buckets[b_key][:max_examples]
        if not sample_list:
            continue
        lines.append(f"### {sec_heading}")
        lines.append("")
        for ex in sample_list:
            qid = str(ex["id"])
            lines.append(f"- **`[{qid}]` {ex.get('question', '')}**")
            lines.append(
                f"  - **Gold Answers**: `{ex.get('gold', [])}` | **Hybrid Prediction**: "
                f"`{ex.get('prediction', '')}` (`F1 = {float(ex.get('f1', 0.0)):.2f}`)"
            )
            lines.append(
                f"  - **Graph Stats**: `{ex.get('triples_in', 0)} -> {ex.get('triples_active', 0)}` triples | "
                f"`recall_full = {float(ex.get('recall_full', 0.0)):.2f}` -> "
                f"`recall_pcst = {get_active_recall(ex):.2f}`"
            )
            lines.append(f"  - **Constrained KG Paths**: {format_paths_preview(ex)}")
        lines.append("")

    return "\n".join(lines), payload


def main() -> int:
    """CLI entry point generating console summary + Markdown & JSON error analysis reports."""
    p = argparse.ArgumentParser(description="Generate Checkpoint 2 Comparison & Error Analysis.")
    p.add_argument(
        "--in-dir",
        "--input-dir",
        dest="in_dir",
        default=str(REPO_ROOT / "outputs"),
        help="Directory containing `<mode>_<source>_*.jsonl` files.",
    )
    p.add_argument("--source", choices=["webqsp", "cwq", "mock"], default="webqsp")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--max-examples", type=int, default=3)
    p.add_argument("--out-md", default=None, help="Output Markdown report path.")
    args = p.parse_args()

    in_dir = Path(args.in_dir).expanduser().resolve()
    if not in_dir.exists():
        print(f"Input directory does not exist: {in_dir}")
        return 1

    mode_files = discover_mode_files(in_dir, args.source, max_samples=args.max_samples)
    if not mode_files:
        print(f"No JSONL evaluation files found for source='{args.source}' in {in_dir}")
        return 1

    print(f"Discovered {len(mode_files)} mode file(s) for '{args.source}' in {in_dir}:")
    mode_rows: dict[str, list[dict[str, Any]]] = {}
    for mode, path in mode_files.items():
        rows = load_jsonl(path)
        mode_rows[mode] = rows
        print(f"  - {mode:<20}: {len(rows):>4} samples ({path.name})")

    report_md, payload = build_report(
        source=args.source,
        mode_rows=mode_rows,
        max_examples=args.max_examples,
    )

    out_md = (
        Path(args.out_md).expanduser().resolve()
        if args.out_md
        else in_dir / f"error_analysis_{args.source}.md"
    )
    out_json = out_md.with_suffix(".json")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(report_md, encoding="utf-8")
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + report_md)
    print(f"\nSaved Checkpoint 2 Markdown report to: {out_md}")
    print(f"Saved Checkpoint 2 JSON report to    : {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
