"""Reasoning on Graphs (RoG, Luo et al. ICLR 2024) Plan-Retrieval-Reasoning baseline."""

from __future__ import annotations

from collections import deque
import logging
import re
import time
from typing import Any

import torch

from src.decoding.constrained_llm import get_hf_stop_token_ids, load_shared_hf_causal_lm
from src.decoding.final_reasoner import FinalAnswerReasoner
from src.retrieval.embedder import GraphEmbedder
from src.utils.device import get_device
from src.utils.types import ReasoningOutput, SubgraphData, Triple

logger = logging.getLogger(__name__)


def _norm_rel(relation: str) -> str:
    """Normalize a relation label for case- and whitespace-insensitive matching."""
    return " ".join(relation.strip().lower().split())


class RoGBaseline:
    """Plan-Retrieval-Reasoning KGQA baseline inspired by Reasoning on Graphs (ICLR 2024).

    1. Planning: Unconstrained LLM proposes up to `num_plans` candidate relation paths
       (`r_1 -> r_2`) given the question and local schema relations.
    2. Retrieval / Grounding: Executes planned relation chains starting from `q_entities`
       over `subgraph.triples`. Plans that fail to match valid KG paths are recorded as
       ungrounded plans so `compute_faithful_reasoning_ratio` captures planning hallucinations.
    3. Reasoning: `FinalAnswerReasoner` deduces the final answer from grounded KG paths.
    """

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        embedder: GraphEmbedder | None = None,
        reasoner: FinalAnswerReasoner | None = None,
        max_path_hops: int = 2,
        num_plans: int = 3,
        max_candidate_relations: int = 60,
        max_grounded_paths: int = 15,
        max_new_tokens: int = 96,
        device: torch.device | None = None,
        use_mock: bool = True,
    ) -> None:
        """Initialize the RoG Plan-Retrieval-Reasoning baseline."""
        self.model_name = model_name
        self.device = device if device is not None else get_device()
        self.use_mock = use_mock
        self.max_path_hops = max_path_hops
        self.num_plans = num_plans
        self.max_candidate_relations = max_candidate_relations
        self.max_grounded_paths = max_grounded_paths
        self.max_new_tokens = max_new_tokens

        self.embedder = (
            embedder
            if embedder is not None
            else GraphEmbedder(device=self.device, use_mock=use_mock)
        )
        self.reasoner = (
            reasoner
            if reasoner is not None
            else FinalAnswerReasoner(
                model_name=model_name,
                device=self.device,
                use_mock=use_mock,
            )
        )

    def warmup(self) -> None:
        """Pre-load SentenceBERT and shared Hugging Face CausalLM before timed inference."""
        self.embedder.warmup()
        if not self.use_mock:
            load_shared_hf_causal_lm(self.model_name, self.device)
        self.reasoner.warmup()

    def _collect_candidate_relations(self, subgraph: SubgraphData) -> list[str]:
        """Collect distinct KG relation labels reachable within `max_path_hops` of `q_entities`."""
        if not subgraph.triples:
            return []

        adj: dict[str, list[tuple[str, str]]] = {}
        for t in subgraph.triples:
            adj.setdefault(t.head, []).append((t.relation, t.tail))
            adj.setdefault(t.tail, []).append((t.relation, t.head))

        seeds = [q for q in subgraph.q_entities if q in adj] or list(adj.keys())[:5]
        discovered_rels: list[str] = []
        seen_rels: set[str] = set()
        visited_entities: set[str] = set(seeds)
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)

        while queue:
            ent, depth = queue.popleft()
            if depth >= self.max_path_hops:
                continue
            for rel, nbr in adj.get(ent, []):
                if rel not in seen_rels:
                    seen_rels.add(rel)
                    discovered_rels.append(rel)
                if nbr not in visited_entities and depth + 1 < self.max_path_hops:
                    visited_entities.add(nbr)
                    queue.append((nbr, depth + 1))

        if not discovered_rels:
            discovered_rels = list(dict.fromkeys(t.relation for t in subgraph.triples))

        if len(discovered_rels) <= self.max_candidate_relations:
            return discovered_rels

        verbalized = [r.replace("_", " ").replace(".", " ") for r in discovered_rels]
        sims = self.embedder.compute_similarities(subgraph.question, verbalized).detach().cpu()
        top_idx = torch.topk(sims, k=self.max_candidate_relations).indices.tolist()
        return [discovered_rels[i] for i in top_idx]

    def _build_planning_messages(
        self,
        question: str,
        q_entities: list[str],
        candidate_relations: list[str],
    ) -> list[dict[str, str]]:
        """Build chat prompt asking the LLM to plan `num_plans` relation chains."""
        rels_text = "\n".join(f"- {r}" for r in candidate_relations)
        entities_str = ", ".join(q_entities) if q_entities else "the question entity"
        return [
            {
                "role": "system",
                "content": (
                    "You are a Knowledge Graph relation-path planner (Reasoning on Graphs). "
                    f"Given a question, topic entity, and available KG relations, output up to "
                    f"{self.num_plans} candidate relation paths (1 to {self.max_path_hops} hops) "
                    "that lead from the topic entity to the answer. Format each plan on its own "
                    "line as 'Plan: <relation_1>' or 'Plan: <relation_1> -> <relation_2>' using "
                    "exact relation names from the list."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n"
                    f"Topic Entities: {entities_str}\n\n"
                    f"Available KG Relations:\n{rels_text}\n\n"
                    "Planned Relation Paths:"
                ),
            },
        ]

    @staticmethod
    def _parse_relation_plans(raw_text: str, max_hops: int, num_plans: int) -> list[list[str]]:
        """Parse LLM-generated `Plan: r1 -> r2` lines into relation lists."""
        plans: list[list[str]] = []
        seen: set[tuple[str, ...]] = set()
        for line in raw_text.splitlines():
            cleaned = line.strip()
            if not cleaned:
                continue
            cleaned = re.sub(r"^(?:plan\s*\d*[:.\-]\s*|\d+[.)]\s*|[-*]\s*)", "", cleaned, flags=re.I)
            if not cleaned:
                continue
            hops = [h.strip(" \"'`") for h in cleaned.split("->") if h.strip(" \"'`")]
            if 1 <= len(hops) <= max_hops:
                key = tuple(_norm_rel(h) for h in hops)
                if key not in seen:
                    seen.add(key)
                    plans.append(hops)
            if len(plans) >= num_plans:
                break
        return plans

    def _plan_relations(self, subgraph: SubgraphData) -> list[list[str]]:
        """Generate `num_plans` relation chains via mock similarity or unconstrained HF LLM."""
        candidate_rels = self._collect_candidate_relations(subgraph)
        if not candidate_rels:
            return []

        if self.use_mock:
            verbalized = [r.replace("_", " ").replace(".", " ") for r in candidate_rels]
            sims = self.embedder.compute_similarities(subgraph.question, verbalized).detach().cpu()
            k = min(self.num_plans, len(candidate_rels))
            top_indices = torch.topk(sims, k=k).indices.tolist()
            plans: list[list[str]] = [[candidate_rels[idx]] for idx in top_indices]
            if len(top_indices) >= 2 and self.max_path_hops >= 2:
                plans.insert(0, [candidate_rels[top_indices[0]], candidate_rels[top_indices[1]]])
            return plans[: self.num_plans]

        tokenizer, model = load_shared_hf_causal_lm(self.model_name, self.device)
        messages = self._build_planning_messages(
            subgraph.question, subgraph.q_entities, candidate_rels
        )
        if getattr(tokenizer, "chat_template", None):
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = f"{messages[0]['content']}\n\n{messages[1]['content']}\n"

        inputs = tokenizer(prompt_text, return_tensors="pt").to(self.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                max_length=None,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=get_hf_stop_token_ids(tokenizer, model),
            )
        decoded = tokenizer.decode(output_ids[0, prompt_len:], skip_special_tokens=True)
        return self._parse_relation_plans(decoded, self.max_path_hops, self.num_plans)

    def _ground_plans(
        self,
        subgraph: SubgraphData,
        plans: list[list[str]],
    ) -> tuple[list[list[Triple]], list[list[Triple]]]:
        """Ground planned relation chains on `subgraph`, tracking grounded & ungrounded plans."""
        outgoing: dict[str, list[Triple]] = {}
        incoming: dict[str, list[Triple]] = {}
        for triple in subgraph.triples:
            outgoing.setdefault(triple.head, []).append(triple)
            incoming.setdefault(triple.tail, []).append(triple)

        seeds = [e for e in subgraph.q_entities if e in outgoing or e in incoming]
        if not seeds:
            seeds = list(outgoing.keys())[:3]

        grounded_paths: list[list[Triple]] = []
        seen_grounded: set[tuple[Triple, ...]] = set()
        ungrounded_records: list[list[Triple]] = []

        for plan in plans:
            norm_plan = [_norm_rel(r) for r in plan]
            matched_this_plan: list[list[Triple]] = []

            queue: deque[tuple[str, int, list[Triple], frozenset[str]]] = deque(
                (seed, 0, [], frozenset({seed})) for seed in seeds
            )
            while queue and len(matched_this_plan) < self.max_grounded_paths:
                curr, step_idx, path_so_far, visited = queue.popleft()
                target_rel = norm_plan[step_idx]

                for triple in outgoing.get(curr, []):
                    if _norm_rel(triple.relation) == target_rel and triple.tail not in visited:
                        next_path = [*path_so_far, triple]
                        if step_idx + 1 == len(norm_plan):
                            matched_this_plan.append(next_path)
                        else:
                            queue.append(
                                (triple.tail, step_idx + 1, next_path, visited | {triple.tail})
                            )

                for triple in incoming.get(curr, []):
                    if _norm_rel(triple.relation) == target_rel and triple.head not in visited:
                        next_path = [*path_so_far, triple]
                        if step_idx + 1 == len(norm_plan):
                            matched_this_plan.append(next_path)
                        else:
                            queue.append(
                                (triple.head, step_idx + 1, next_path, visited | {triple.head})
                            )

            if matched_this_plan:
                for mp in matched_this_plan:
                    key = tuple(mp)
                    if key not in seen_grounded and len(grounded_paths) < self.max_grounded_paths:
                        seen_grounded.add(key)
                        grounded_paths.append(mp)
            else:
                anchor = subgraph.q_entities[0] if subgraph.q_entities else "Unknown"
                ungrounded_records.append(
                    [Triple(head=anchor, relation=" -> ".join(plan), tail="<UNGROUNDED_PLAN>")]
                )

        return grounded_paths, ungrounded_records

    def answer(self, subgraph: SubgraphData) -> ReasoningOutput:
        """Execute RoG 2-stage Plan -> Ground -> Deduce pipeline."""
        t0 = time.perf_counter()
        plans = self._plan_relations(subgraph)
        grounded_paths, ungrounded_plans = self._ground_plans(subgraph, plans)
        plan_and_ground_ms = (time.perf_counter() - t0) * 1000.0

        deduction = self.reasoner.deduce_answer(
            subgraph=subgraph,
            generated_paths=grounded_paths,
            prior_latency_ms=plan_and_ground_ms,
        )
        all_recorded_paths = [*grounded_paths, *ungrounded_plans]
        return ReasoningOutput(
            question_id=subgraph.question_id,
            generated_paths=all_recorded_paths,
            final_answer=deduction.final_answer,
            latency_ms=deduction.latency_ms,
        )
