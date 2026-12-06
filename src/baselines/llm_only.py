"""LLM-only baseline (Zero-shot and Chain-of-Thought prompting without KG access)."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

import torch

from src.decoding.constrained_llm import get_hf_stop_token_ids, load_shared_hf_causal_lm
from src.decoding.kg_trie import parse_reasoning_path
from src.utils.device import get_device
from src.utils.types import ReasoningOutput, SubgraphData, Triple

logger = logging.getLogger(__name__)


class LLMOnlyBaseline:
    """Parametric-memory LLM baseline operating without Knowledge Graph context."""

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        mode: Literal["zero_shot", "cot"] = "zero_shot",
        max_new_tokens: int = 128,
        device: torch.device | None = None,
        use_mock: bool = True,
    ) -> None:
        """Initialize the LLM-only baseline.

        Args:
            model_name: Hugging Face CausalLM checkpoint.
            mode: `"zero_shot"` for direct answer or `"cot"` for Chain-of-Thought prompting.
            max_new_tokens: Generation token budget.
            device: PyTorch device; defaults to `get_device()`.
            use_mock: Return deterministic mock parametric predictions without loading weights.
        """
        if mode not in {"zero_shot", "cot"}:
            raise ValueError(f"Unsupported LLMOnlyBaseline mode: {mode!r}")
        self.model_name = model_name
        self.mode = mode
        self.max_new_tokens = max_new_tokens
        self.device = device if device is not None else get_device()
        self.use_mock = use_mock

        self._tokenizer = None
        self._model = None

    def _load_hf_model(self):
        """Lazily load or reuse the shared Hugging Face tokenizer and CausalLM."""
        if self._tokenizer is None or self._model is None:
            self._tokenizer, self._model = load_shared_hf_causal_lm(self.model_name, self.device)
        return self._tokenizer, self._model

    def warmup(self) -> None:
        """Pre-load the Hugging Face CausalLM onto `self.device` before timed evaluation."""
        if not self.use_mock:
            self._load_hf_model()

    def build_messages(self, question: str) -> list[dict[str, str]]:
        """Build chat messages for either zero-shot or structured CoT prompting without KG."""
        if self.mode == "cot":
            return [
                {
                    "role": "system",
                    "content": (
                        "You are a Question Answering assistant relying only on your internal "
                        "knowledge. First write your step-by-step relational reasoning as "
                        "'Reasoning Path: entity -> relation -> entity' (joined by ' ; ' for "
                        "multi-hop steps), then on a new line write 'Final Answer: <entity>' "
                        "(if multiple entities answer the question, separate them with ' | ')."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Example Question: Where was the author of Os Lusiadas born?\n"
                        "Reasoning Path: Os Lusiadas -> author -> Luis de Camoes ; "
                        "Luis de Camoes -> place_of_birth -> Lisbon\n"
                        "Final Answer: Lisbon\n\n"
                        f"Question: {question}"
                    ),
                },
            ]
        return [
            {
                "role": "system",
                "content": (
                    "You are a concise Question Answering assistant. Answer the question with "
                    "ONLY the exact entity name(s) (separated by ' | ' if multiple) and no "
                    "explanations or extra text."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\nFinal Answer:",
            },
        ]

    def build_prompt(self, question: str, tokenizer: Any | None = None) -> str:
        """Build either a chat-templated or plain prompt without KG triples."""
        messages = self.build_messages(question)
        if tokenizer is not None and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"{messages[0]['content']}\n\n{messages[1]['content']}\n"

    @staticmethod
    def _extract_paths_and_answer(raw_text: str, is_cot: bool) -> tuple[list[list[Triple]], str]:
        """Extract any structured CoT reasoning paths and the final concise entity answer."""
        cleaned = raw_text.strip()
        paths: list[list[Triple]] = []

        if is_cot:
            for line in cleaned.splitlines():
                stripped = line.strip()
                lower_line = stripped.lower()
                if lower_line.startswith("final answer:"):
                    break
                if lower_line.startswith("reasoning path:"):
                    stripped = stripped[len("reasoning path:") :].strip()
                if "->" in stripped:
                    parsed = parse_reasoning_path(stripped)
                    if parsed:
                        paths.append(parsed)

        marker = "final answer:"
        lower_text = cleaned.lower()
        if marker in lower_text:
            idx = lower_text.rfind(marker) + len(marker)
            tail_lines = [line.strip() for line in cleaned[idx:].strip().splitlines() if line.strip()]
            raw_ans = tail_lines[0] if tail_lines else ""
        else:
            non_path_lines = [
                line.strip()
                for line in cleaned.splitlines()
                if line.strip() and not line.strip().lower().startswith("reasoning path:")
            ]
            raw_ans = non_path_lines[-1] if non_path_lines else ""

        raw_ans = raw_ans.strip(" .\"'")
        if "|" in raw_ans:
            parts = [p.strip(" .\"'") for p in raw_ans.split("|") if p.strip(" .\"'")]
            final_answer = " | ".join(dict.fromkeys(parts)) if parts else "Unknown"
        else:
            final_answer = raw_ans or "Unknown"

        return paths, final_answer

    def answer(self, subgraph: SubgraphData) -> ReasoningOutput:
        """Answer `subgraph.question` without inspecting `subgraph.triples`."""
        start_time = time.perf_counter()

        if self.use_mock:
            # Deliberately ignores subgraph.triples to simulate parametric-only prediction
            guess = subgraph.q_entities[0] if subgraph.q_entities else "Unknown"
            final_answer = f"Unverified ({guess})"
            generated_paths = (
                [[Triple(guess, "unverified_parametric_relation", final_answer)]]
                if self.mode == "cot"
                else []
            )
        else:
            tokenizer, model = self._load_hf_model()
            prompt = self.build_prompt(subgraph.question, tokenizer=tokenizer)
            inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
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
            generated_paths, final_answer = self._extract_paths_and_answer(
                decoded, is_cot=(self.mode == "cot")
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return ReasoningOutput(
            question_id=subgraph.question_id,
            generated_paths=generated_paths,
            final_answer=final_answer,
            latency_ms=elapsed_ms,
        )
