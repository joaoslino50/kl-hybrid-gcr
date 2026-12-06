"""Graph-constrained reasoning path generator combining Llama-3-8B and `KGTrieLogitsProcessor`."""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from src.decoding.kg_trie import (
    KGTrie,
    KGTrieLogitsProcessor,
    enumerate_kg_paths,
    format_reasoning_path,
    parse_reasoning_path,
)
from src.retrieval.embedder import GraphEmbedder
from src.utils.device import get_device
from src.utils.types import SubgraphData, Triple

logger = logging.getLogger(__name__)

# Shared process-wide cache so Stage 3b, Stage 3c, and Baselines share a single LLM in GPU VRAM
_SHARED_HF_LM_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def get_hf_stop_token_ids(tokenizer: Any, model: Any | None = None) -> list[int] | int | None:
    """Collect all valid EOS / chat-turn-end (`<|eot_id|>`) token IDs for `model.generate`."""
    stop_ids: list[int] = []
    sources: list[Any] = [getattr(tokenizer, "eos_token_id", None)]
    if model is not None and getattr(model, "generation_config", None) is not None:
        sources.append(getattr(model.generation_config, "eos_token_id", None))

    for src in sources:
        if isinstance(src, int) and src not in stop_ids:
            stop_ids.append(src)
        elif isinstance(src, (list, tuple)):
            for item in src:
                if isinstance(item, int) and item not in stop_ids:
                    stop_ids.append(item)

    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
            unk = getattr(tokenizer, "unk_token_id", None)
            if isinstance(eot, int) and eot >= 0 and eot != unk and eot not in stop_ids:
                stop_ids.append(eot)
        except Exception:
            pass

    if not stop_ids:
        return None
    return stop_ids[0] if len(stop_ids) == 1 else stop_ids


def load_shared_hf_causal_lm(
    model_name: str,
    device: torch.device,
) -> tuple[Any, Any]:
    """Load or reuse a cached Hugging Face `(tokenizer, model)` pair on `device`."""
    cache_key = (model_name, str(device))
    if cache_key not in _SHARED_HF_LM_CACHE:
        logger.info("Loading Hugging Face CausalLM '%s' onto %s...", model_name, device)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif device.type in {"cuda", "mps"}:
            dtype = torch.float16
        else:
            dtype = torch.float32

        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=dtype,
            ).to(device)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
            ).to(device)
        model.eval()
        _SHARED_HF_LM_CACHE[cache_key] = (tokenizer, model)
    return _SHARED_HF_LM_CACHE[cache_key]


class ConstrainedPathGenerator:
    """Generates faithful KG reasoning paths constrained by a localized `KGTrie`."""

    def __init__(
        self,
        model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
        max_path_hops: int = 2,
        max_paths_in_trie: int = 1024,
        num_beams: int = 5,
        max_new_tokens: int = 64,
        device: torch.device | None = None,
        use_mock: bool = True,
    ) -> None:
        """Initialize the KG-constrained LLM path generator.

        Args:
            model_name: Hugging Face CausalLM checkpoint (e.g., Llama-3-8B-Instruct).
            max_path_hops: Maximum hop length $L$ indexed into the localized `KGTrie`.
            max_paths_in_trie: Maximum number of candidate paths inserted into the Trie.
            num_beams: Number of beam search reasoning paths returned.
            max_new_tokens: Maximum generated token budget per path.
            device: Target PyTorch device; defaults to `get_device()`.
            use_mock: Exercise `KGTrie` + `KGTrieLogitsProcessor` with a lightweight mock LM.
        """
        self.model_name = model_name
        self.max_path_hops = max_path_hops
        self.max_paths_in_trie = max_paths_in_trie
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.device = device if device is not None else get_device()
        self.use_mock = use_mock

        self._tokenizer = None
        self._model = None
        self._mock_embedder = GraphEmbedder(device=self.device, use_mock=True) if use_mock else None
        self.last_stats: dict[str, float | int] = {
            "candidate_paths": 0,
            "trie_sequences": 0,
            "trie_nodes": 0,
            "trie_build_ms": 0.0,
            "decode_ms": 0.0,
        }

    def _load_hf_model(self):
        """Lazily load or reuse the shared Hugging Face tokenizer and CausalLM."""
        if self._tokenizer is None or self._model is None:
            self._tokenizer, self._model = load_shared_hf_causal_lm(self.model_name, self.device)
        return self._tokenizer, self._model

    def warmup(self) -> None:
        """Pre-load the Hugging Face CausalLM onto `self.device` before starting latency timers."""
        if not self.use_mock:
            self._load_hf_model()

    @staticmethod
    def _build_messages(question: str, q_entities: list[str] | None = None) -> list[dict[str, str]]:
        """Build chat messages with a 1-shot structural example for KG path generation."""
        topic_hint = f"Starting Entities: {', '.join(q_entities)}\n" if q_entities else ""
        return [
            {
                "role": "system",
                "content": (
                    "You are a Knowledge Graph reasoning path generator. Given a question, "
                    "output the most relevant Knowledge Graph reasoning path answering it, "
                    "strictly formatted as 'head -> relation -> tail' (joined by ' ; ' for multi-hop paths)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Example Question: Where was the author of Os Lusiadas born?\n"
                    "Example Path:\n"
                    "Os Lusiadas -> author -> Luis de Camoes ; Luis de Camoes -> place_of_birth -> Lisbon\n\n"
                    f"Question: {question}\n"
                    f"{topic_hint}"
                    "Reasoning Path:"
                ),
            },
        ]

    @classmethod
    def _build_prompt(
        cls,
        question: str,
        tokenizer: Any | None = None,
        q_entities: list[str] | None = None,
    ) -> str:
        """Format the reasoning path prompt using chat template when available."""
        messages = cls._build_messages(question, q_entities=q_entities)
        if tokenizer is not None and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"{messages[0]['content']}\n\n{messages[1]['content']}\n"

    def _generate_mock_constrained(
        self,
        subgraph: SubgraphData,
        candidate_paths: list[list[Triple]],
    ) -> list[list[Triple]]:
        """Run token-by-token constrained decoding through `KGTrieLogitsProcessor` using mock logits."""
        eos_id = 1
        vocab: dict[str, int] = {"<pad>": 0, "<eos>": eos_id}
        id_to_token: dict[int, str] = {0: "<pad>", eos_id: "<eos>"}

        def _encode(text: str) -> list[int]:
            ids: list[int] = []
            for tok in text.split(" "):
                if tok not in vocab:
                    new_id = len(vocab)
                    vocab[tok] = new_id
                    id_to_token[new_id] = tok
                ids.append(vocab[tok])
            return ids

        t_trie = time.perf_counter()
        trie = KGTrie.from_paths(candidate_paths, encode_fn=_encode, eos_token_id=eos_id)
        trie_ms = (time.perf_counter() - t_trie) * 1000.0
        processor = KGTrieLogitsProcessor(trie=trie, prompt_length=0, eos_token_id=eos_id)

        t_dec = time.perf_counter()
        # Score candidate paths by lexical similarity to bias mock token logits realistically
        path_texts = [format_reasoning_path(p) for p in candidate_paths]
        assert self._mock_embedder is not None
        sims = self._mock_embedder.compute_similarities(subgraph.question, path_texts).detach().cpu()
        ranked_indices = torch.argsort(sims, descending=True).tolist()

        decoded_paths: list[list[Triple]] = []
        seen_decoded: set[tuple[Triple, ...]] = set()
        vocab_size = len(vocab)
        for rank_idx in ranked_indices[: max(1, min(self.num_beams, len(trie)))]:
            target_tokens = _encode(path_texts[rank_idx]) + [eos_id]
            generated: list[int] = []
            for step_tok in target_tokens:
                input_ids = torch.tensor([generated], dtype=torch.long, device=self.device)
                raw_logits = torch.zeros((1, vocab_size), dtype=torch.float32, device=self.device)
                raw_logits[0, step_tok] = 5.0
                masked_logits = processor(input_ids, raw_logits)
                next_tok = int(torch.argmax(masked_logits[0]).item())
                if next_tok == eos_id:
                    break
                generated.append(next_tok)

            decoded_text = " ".join(id_to_token[t] for t in generated)
            parsed = parse_reasoning_path(decoded_text)
            key = tuple(parsed)
            if parsed and key not in seen_decoded:
                seen_decoded.add(key)
                decoded_paths.append(parsed)

        self.last_stats = {
            "candidate_paths": len(candidate_paths),
            "trie_sequences": len(trie),
            "trie_nodes": trie.num_nodes,
            "trie_build_ms": trie_ms,
            "decode_ms": (time.perf_counter() - t_dec) * 1000.0,
        }
        return decoded_paths

    def generate_paths(
        self,
        subgraph: SubgraphData,
        max_paths_override: int | None = None,
    ) -> list[list[Triple]]:
        """Enumerate valid paths via BFS, build `KGTrie`, and decode top faithful paths."""
        t_trie_start = time.perf_counter()
        path_cap = max_paths_override if max_paths_override is not None else self.max_paths_in_trie
        candidate_paths = enumerate_kg_paths(
            subgraph,
            max_hops=self.max_path_hops,
            max_paths=path_cap,
        )
        if not candidate_paths:
            self.last_stats = {
                "candidate_paths": 0,
                "trie_sequences": 0,
                "trie_nodes": 0,
                "trie_build_ms": (time.perf_counter() - t_trie_start) * 1000.0,
                "decode_ms": 0.0,
            }
            return []

        if self.use_mock:
            return self._generate_mock_constrained(subgraph, candidate_paths)

        tokenizer, model = self._load_hf_model()
        eos_id = tokenizer.eos_token_id
        if isinstance(eos_id, list):
            eos_id = eos_id[0]

        def _hf_encode(text: str) -> list[int]:
            return tokenizer.encode(text, add_special_tokens=False)

        trie = KGTrie.from_paths(candidate_paths, encode_fn=_hf_encode, eos_token_id=eos_id)
        trie_build_ms = (time.perf_counter() - t_trie_start) * 1000.0

        t_dec_start = time.perf_counter()
        prompt = self._build_prompt(
            subgraph.question,
            tokenizer=tokenizer,
            q_entities=subgraph.q_entities,
        )
        prompt_inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = int(prompt_inputs["input_ids"].shape[1])

        processor = KGTrieLogitsProcessor(
            trie=trie,
            prompt_length=prompt_len,
            eos_token_id=eos_id,
        )

        # Cap beams only by total distinct sequences in the Trie (never by step-0 token count,
        # otherwise single-topic-entity questions collapse from K beams down to 1 beam).
        effective_beams = max(1, min(self.num_beams, len(trie)))
        with torch.no_grad():
            outputs = model.generate(
                **prompt_inputs,
                max_new_tokens=self.max_new_tokens,
                max_length=None,
                num_beams=effective_beams,
                num_return_sequences=effective_beams,
                do_sample=False,
                logits_processor=LogitsProcessorList([processor]),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )

        generated_paths: list[list[Triple]] = []
        seen_paths: set[tuple[Triple, ...]] = set()
        for seq in outputs:
            gen_ids = seq[prompt_len:].tolist()
            if eos_id is not None and eos_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(eos_id)]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            parsed = parse_reasoning_path(text)
            key = tuple(parsed)
            if parsed and key not in seen_paths:
                seen_paths.add(key)
                generated_paths.append(parsed)

        self.last_stats = {
            "candidate_paths": len(candidate_paths),
            "trie_sequences": len(trie),
            "trie_nodes": trie.num_nodes,
            "trie_build_ms": trie_build_ms,
            "decode_ms": (time.perf_counter() - t_dec_start) * 1000.0,
        }
        return generated_paths
