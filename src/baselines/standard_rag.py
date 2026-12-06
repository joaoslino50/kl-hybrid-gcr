"""Standard RAG baseline retrieving top-k KG triples via SentenceBERT cosine similarity."""

from __future__ import annotations

import time
from typing import Sequence

import torch

from src.decoding.constrained_llm import get_hf_stop_token_ids, load_shared_hf_causal_lm
from src.decoding.final_reasoner import FinalAnswerReasoner
from src.decoding.kg_trie import parse_reasoning_path
from src.retrieval.embedder import GraphEmbedder
from src.utils.types import ReasoningOutput, SubgraphData, Triple


class StandardRAGBaseline:
    """Top-k single-triple semantic retrieval followed by unconstrained LLM path + answer generation."""

    def __init__(
        self,
        embedder: GraphEmbedder | None = None,
        reasoner: FinalAnswerReasoner | None = None,
        top_k: int = 10,
    ) -> None:
        """Initialize the Standard Triple-RAG baseline.

        Args:
            embedder: `GraphEmbedder` encoding verbalized triples and questions.
            reasoner: `FinalAnswerReasoner` providing LLM configuration and device.
            top_k: Number of highest-similarity triples retrieved into context.
        """
        self.embedder = embedder if embedder is not None else GraphEmbedder(use_mock=True)
        self.reasoner = reasoner if reasoner is not None else FinalAnswerReasoner(use_mock=True)
        self.top_k = top_k
        self.last_retrieved_triples: list[Triple] = []

    def retrieve_top_k_triples(self, subgraph: SubgraphData) -> list[Triple]:
        """Rank `subgraph.triples` by SentenceBERT cosine similarity to `subgraph.question`."""
        if not subgraph.triples or self.top_k <= 0:
            self.last_retrieved_triples = []
            return []

        verbalized = [
            f"{t.head} {t.relation.replace('_', ' ').replace('.', ' ')} {t.tail}"
            for t in subgraph.triples
        ]
        sims = self.embedder.compute_similarities(subgraph.question, verbalized).detach().cpu()
        k = min(self.top_k, len(subgraph.triples))
        _, top_indices = torch.topk(sims, k=k)
        retrieved = [subgraph.triples[idx] for idx in top_indices.tolist()]
        self.last_retrieved_triples = retrieved
        return retrieved

    @staticmethod
    def build_rag_messages(
        question: str,
        retrieved_triples: Sequence[Triple],
    ) -> list[dict[str, str]]:
        """Build prompt instructing the unconstrained LLM to emit its supporting path + answer."""
        if retrieved_triples:
            triples_block = "\n".join(
                f"{idx + 1}. {triple.to_text()}" for idx, triple in enumerate(retrieved_triples)
            )
        else:
            triples_block = "(No Knowledge Graph triples retrieved)"

        return [
            {
                "role": "system",
                "content": (
                    "You are a Knowledge Graph Question Answering assistant. Using the retrieved "
                    "Knowledge Graph triples, first write the supporting reasoning path strictly "
                    "as 'Reasoning Path: head -> relation -> tail' (joined by ' ; ' if multi-hop), "
                    "copying entity and relation names accurately. Then on a new line write "
                    "'Final Answer: <entity>' (separated by ' | ' if multiple entities apply)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Retrieved Knowledge Graph Triples:\n{triples_block}\n\n"
                    f"Question: {question}\n"
                    "Reasoning Path:"
                ),
            },
        ]

    @staticmethod
    def _parse_rag_response(raw_text: str) -> tuple[list[list[Triple]], str]:
        """Parse unconstrained LLM-generated `Reasoning Path:` lines and `Final Answer:`."""
        cleaned = raw_text.strip()
        generated_paths: list[list[Triple]] = []
        seen_paths: set[tuple[Triple, ...]] = set()

        for line in cleaned.splitlines():
            stripped = line.strip()
            lower_line = stripped.lower()
            if lower_line.startswith("final answer:"):
                break
            if lower_line.startswith("reasoning path:"):
                stripped = stripped[len("reasoning path:") :].strip()
            if "->" in stripped:
                parsed = parse_reasoning_path(stripped)
                key = tuple(parsed)
                if parsed and key not in seen_paths:
                    seen_paths.add(key)
                    generated_paths.append(parsed)

        answer = FinalAnswerReasoner._clean_generated_answer(cleaned)
        return generated_paths, answer

    def answer(self, subgraph: SubgraphData) -> ReasoningOutput:
        """Retrieve top-k triples and generate unconstrained reasoning path(s) + final answer."""
        start_time = time.perf_counter()
        top_triples = self.retrieve_top_k_triples(subgraph)
        retrieval_ms = (time.perf_counter() - start_time) * 1000.0

        if self.reasoner.use_mock:
            pseudo_paths: list[list[Triple]] = [[triple] for triple in top_triples[:3]]
            return self.reasoner.deduce_answer(
                subgraph=subgraph,
                generated_paths=pseudo_paths,
                prior_latency_ms=retrieval_ms,
            )

        t_gen = time.perf_counter()
        messages = self.build_rag_messages(subgraph.question, top_triples)

        if self.reasoner.is_openai_model:
            client = self.reasoner._get_openai_client()
            response = client.chat.completions.create(
                model=self.reasoner.model_name,
                messages=messages,
                temperature=self.reasoner.temperature,
                max_tokens=max(128, self.reasoner.max_tokens),
            )
            decoded = response.choices[0].message.content or ""
        else:
            tokenizer, model = load_shared_hf_causal_lm(
                self.reasoner.model_name, self.reasoner.device
            )
            if getattr(tokenizer, "chat_template", None):
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                prompt_text = f"{messages[0]['content']}\n\n{messages[1]['content']} "

            inputs = tokenizer(prompt_text, return_tensors="pt").to(self.reasoner.device)
            prompt_len = int(inputs["input_ids"].shape[1])
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max(128, self.reasoner.max_tokens),
                    max_length=None,
                    do_sample=self.reasoner.temperature > 0.0,
                    temperature=(
                        self.reasoner.temperature if self.reasoner.temperature > 0.0 else None
                    ),
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=get_hf_stop_token_ids(tokenizer, model),
                )
            decoded = tokenizer.decode(output_ids[0, prompt_len:], skip_special_tokens=True)

        generated_paths, final_answer = self._parse_rag_response(decoded)
        gen_ms = (time.perf_counter() - t_gen) * 1000.0
        return ReasoningOutput(
            question_id=subgraph.question_id,
            generated_paths=generated_paths,
            final_answer=final_answer,
            latency_ms=retrieval_ms + gen_ms,
        )
