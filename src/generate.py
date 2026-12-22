"""Model loading and deterministic batched generation.

Sampling and repetition-penalty settings are overridden on every call. Qwen's bundled
generation_config enables sampling and a repetition penalty, which would make evaluation
non-deterministic and penalize the repeated tokens that SQL naturally contains.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.runtime import configure_process_env

configure_process_env()

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from src.config import ProjectConfig  # noqa: E402


def build_bnb_config() -> BitsAndBytesConfig:
    # The compute dtype is fp16 because the T4 has no bf16 support.
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_inference_model(
    cfg: ProjectConfig,
    *,
    model_path: str | Path | None = None,
    adapter_path: str | Path | None = None,
) -> tuple[Any, Any]:
    """Load the base model or a merged model, with an optional adapter on top."""
    source = str(model_path) if model_path else cfg.model.name
    revision = None if model_path else cfg.model.revision
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    tokenizer.padding_side = "left"

    use_gpu = torch.cuda.is_available()
    kwargs: dict[str, Any] = {"attn_implementation": "sdpa"}
    if use_gpu:
        kwargs["device_map"] = {"": 0}
    if cfg.model.load_in_4bit and model_path is None:
        kwargs["quantization_config"] = build_bnb_config()
        kwargs["dtype"] = torch.float16
    else:
        # Transformers 5 defaults to the checkpoint dtype (bf16 for Qwen), so set it.
        kwargs["dtype"] = torch.float16 if use_gpu else torch.float32

    model = AutoModelForCausalLM.from_pretrained(source, revision=revision, **kwargs)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, tokenizer


def generation_kwargs(tokenizer: Any, max_new_tokens: int) -> dict[str, Any]:
    return {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
        "repetition_penalty": 1.0,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": [
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
            tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        ],
    }


def _generate_once(
    model: Any, tokenizer: Any, batch: list[list[dict[str, str]]], max_new_tokens: int
) -> list[str]:
    texts = [
        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for messages in batch
    ]
    device = next(model.parameters()).device
    encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    use_gpu = torch.cuda.is_available()
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type="cuda" if use_gpu else "cpu", dtype=torch.float16, enabled=use_gpu
        ),
    ):
        output = model.generate(**encoded, **generation_kwargs(tokenizer, max_new_tokens))
    completions = output[:, encoded["input_ids"].shape[1] :]
    return tokenizer.batch_decode(completions, skip_special_tokens=True)


def generate_texts(
    model: Any, tokenizer: Any, batch: list[list[dict[str, str]]], max_new_tokens: int
) -> list[str]:
    """Generate one completion per prompt, halving the batch on a CUDA OOM."""
    try:
        return _generate_once(model, tokenizer, batch, max_new_tokens)
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
        torch.cuda.empty_cache()
        middle = len(batch) // 2
        return generate_texts(model, tokenizer, batch[:middle], max_new_tokens) + generate_texts(
            model, tokenizer, batch[middle:], max_new_tokens
        )
