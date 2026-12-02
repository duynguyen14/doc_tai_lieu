"""Local CPU generation using the same prompt/tokenizer contract as production."""
from __future__ import annotations

import logging
import time
from typing import Any

from app.core.config import Settings
from app.schemas.student_extraction import build_student_user_prompt, validate_student_target
from app.services.exceptions import ProductionExtractionError
from app.services.student_model_runtime import (
    apply_student_chat_template,
    generation_stop_token_ids,
    parse_student_json_output,
)
from app.services.target_normalization import TargetNormalizer

LOGGER = logging.getLogger(__name__)


class CpuStudentRuntime(TargetNormalizer):
    def __init__(self, settings: Settings) -> None:
        from app.assets import validate_assets
        validate_assets(settings, group="student")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.settings = settings
        self.torch = torch
        self.device = "cpu"
        self.model_dir = settings.production_student_model_path
        self.max_input_tokens = settings.production_student_max_input_tokens
        self.max_new_tokens = settings.production_student_max_new_tokens
        torch.set_num_threads(settings.cpu_student_threads)
        torch.set_num_interop_threads(settings.cpu_student_interop_threads)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_dir, dtype=torch.float32, local_files_only=True,
            trust_remote_code=False, attn_implementation="sdpa",
        ).to("cpu").eval()
        self.stop_token_ids = generation_stop_token_ids(self.tokenizer, self.model)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.stop_token_ids[0]
        # Ignore sampling defaults inherited from the original Qwen checkpoint.
        self.generation_config = GenerationConfig(
            do_sample=False, use_cache=True,
            eos_token_id=self.stop_token_ids,
            pad_token_id=self.tokenizer.pad_token_id,
            bos_token_id=self.tokenizer.bos_token_id,
        )

    def warmup(self) -> None:
        self.generate("Warm-up only.", max_new_tokens=1, validate=False)

    def generate(
        self, text: str, *, max_new_tokens: int | None = None, validate: bool = True
    ) -> tuple[dict[str, Any], int, float]:
        started = time.perf_counter()
        prompt = apply_student_chat_template(
            self.tokenizer,
            [{"role": "user", "content": build_student_user_prompt(text)}],
            tokenize=False, add_generation_prompt=True,
        )
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        if prompt_tokens > self.max_input_tokens:
            raise ProductionExtractionError(
                f"Prompt has {prompt_tokens} tokens; maximum is {self.max_input_tokens}."
            )
        limit = max_new_tokens or self.max_new_tokens
        try:
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **encoded, generation_config=self.generation_config,
                    max_new_tokens=limit, cache_implementation="dynamic",
                )
        except Exception as exc:
            raise ProductionExtractionError(f"CPU student generation failed: {exc}") from exc
        output_ids = generated[0, prompt_tokens:]
        count = int(output_ids.shape[-1])
        elapsed = (time.perf_counter() - started) * 1000
        LOGGER.info(
            "CPU student prompt_tokens=%d generated_tokens=%d elapsed_ms=%.1f tokens_per_s=%.2f",
            prompt_tokens, count, elapsed, count / max(elapsed / 1000, 0.001),
        )
        if not validate:
            return {}, count, elapsed
        raw = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        if count >= limit and int(output_ids[-1]) not in self.stop_token_ids:
            raise ProductionExtractionError(
                f"CPU student hit max_new_tokens={limit}; output may be truncated."
            )
        try:
            parsed = parse_student_json_output(raw)
            # Check shape before normalization so missing fields are never hidden.
            validate_student_target(parsed)
            target = self._normalize_target(parsed)
            validate_student_target(target)
        except (TypeError, ValueError) as exc:
            raise ProductionExtractionError(f"CPU student returned invalid JSON/schema: {exc}") from exc
        return target, count, elapsed


class LlamaServerStudentRuntime(TargetNormalizer):
    """Local CPU llama-server (GGUF Q8_0) student runtime with exact tokenizer parity."""

    def __init__(self, settings: Settings) -> None:
        from app.assets import validate_assets
        import httpx
        from transformers import AutoTokenizer

        validate_assets(settings, group="student")
        if not settings.cpu_llama_server_url:
            raise RuntimeError("CPU_LLAMA_SERVER_URL is required for LlamaServerStudentRuntime.")
        self.settings = settings
        self.base_url = settings.cpu_llama_server_url.strip().rstrip("/")
        self.device = "cpu:llama-server"
        self.model_dir = (
            settings.resolve_optional_project_path(settings.cpu_llama_gguf_path)
            or settings.production_student_model_path
        )
        self.max_input_tokens = settings.production_student_max_input_tokens
        self.max_new_tokens = settings.production_student_max_new_tokens
        self.cache_prompt = settings.cpu_llama_cache_prompt
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.production_student_model_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, "get_vocab") else {}
        self.stop_strings = [
            tok for tok in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>") if tok in vocab
        ]
        self._client = httpx.Client(
            timeout=httpx.Timeout(settings.cpu_llama_timeout_seconds, connect=5.0)
        )
        self._prefix_ids = self._compute_static_prefix_ids()

    def _compute_static_prefix_ids(self) -> list[int]:
        marker = "DOCUMENT_TEXT_MARKER_987654321"
        sample_prompt = apply_student_chat_template(
            self.tokenizer,
            [{"role": "user", "content": build_student_user_prompt(marker)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix_text = sample_prompt.split(marker, maxsplit=1)[0]
        if not prefix_text:
            return []
        ids = self.tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        return list(ids[:-2]) if len(ids) > 16 else []

    def warmup(self) -> None:
        health = self._client.get(f"{self.base_url}/health", timeout=5.0)
        health.raise_for_status()
        if self.cache_prompt and self._prefix_ids:
            response = self._client.post(
                f"{self.base_url}/completion",
                json={
                    "prompt": self._prefix_ids,
                    "n_predict": 1,
                    "temperature": 0,
                    "cache_prompt": True,
                },
            )
            response.raise_for_status()
            LOGGER.info(
                "Warmed CPU llama-server static prefix cache; tokens=%d url=%s",
                len(self._prefix_ids),
                self.base_url,
            )

    def close(self) -> None:
        self._client.close()

    def generate(
        self, text: str, *, max_new_tokens: int | None = None, validate: bool = True
    ) -> tuple[dict[str, Any], int, float]:
        started = time.perf_counter()
        prompt = apply_student_chat_template(
            self.tokenizer,
            [{"role": "user", "content": build_student_user_prompt(text)}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        prompt_tokens = len(prompt_ids)
        if prompt_tokens > self.max_input_tokens:
            raise ProductionExtractionError(
                f"Prompt has {prompt_tokens} tokens; maximum is {self.max_input_tokens}."
            )
        limit = max_new_tokens or self.max_new_tokens
        payload = {
            "prompt": prompt_ids,
            "n_predict": limit,
            "temperature": 0,
            "samplers": ["temperature"],
            "repeat_penalty": 1,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "stop": self.stop_strings,
            "seed": 42,
            "cache_prompt": self.cache_prompt,
        }
        try:
            response = self._client.post(f"{self.base_url}/completion", json=payload)
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise ProductionExtractionError(f"CPU llama-server generation failed: {exc}") from exc
        elapsed = (time.perf_counter() - started) * 1000
        raw = str(data.get("content") or "").strip()
        count = int(data.get("tokens_predicted") or max(1, len(raw) // 4))
        stopped = data.get("stop_type") in ("eos", "word") and not data.get("truncated", False)
        timings = data.get("timings") or {}
        LOGGER.info(
            "CPU llama-server prompt_tokens=%d cached=%s generated_tokens=%d elapsed_ms=%.1f "
            "prompt_ms=%.1f gen_tps=%.2f",
            prompt_tokens,
            timings.get("cache_n", 0),
            count,
            elapsed,
            float(timings.get("prompt_ms") or 0.0),
            float(timings.get("predicted_per_second") or 0.0),
        )
        if not validate:
            return {}, count, elapsed
        if not stopped and count >= limit:
            raise ProductionExtractionError(
                f"CPU llama-server hit max_new_tokens={limit}; output may be truncated."
            )
        try:
            parsed = parse_student_json_output(raw)
            validate_student_target(parsed)
            target = self._normalize_target(parsed)
            validate_student_target(target)
        except (TypeError, ValueError) as exc:
            raise ProductionExtractionError(
                f"CPU llama-server returned invalid JSON/schema: {exc}"
            ) from exc
        return target, count, elapsed
