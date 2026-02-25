"""
model.py — Load an open-weights LLM and expose token-by-token generation with logit access.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Device / dtype detection
# ---------------------------------------------------------------------------

def _get_device_and_dtype():
    """Auto-detect best available device and matching dtype."""
    if torch.cuda.is_available():
        return "cuda", torch.float16
    # MPS can hang on .to("mps") for large models; default to CPU for reliability
    return "cpu", torch.float32


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FALLBACK_MODELS = ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"]


def _load_single_model(model_name: str, device: str, dtype):
    """Attempt to load a single model. Raises on failure."""
    print(f"Loading {model_name} on {device} ({dtype}) ...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Try 4-bit quantization on CUDA
    if device == "cuda":
        try:
            from transformers import BitsAndBytesConfig

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=quant_config,
                device_map="auto",
            )
            print("Loaded with 4-bit quantization.")
            return model, tokenizer, device
        except Exception as e:
            print(f"4-bit quantization failed ({e}), falling back to float16.")

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model = model.to(device)

    print(f"Model loaded on {device}.")
    return model, tokenizer, device


def load_model(model_name: str | None = None):
    """Load model and tokenizer onto the best available device.

    Tries the default model first, then falls back through alternatives.

    Returns:
        (model, tokenizer, device)
    """
    device, dtype = _get_device_and_dtype()
    models_to_try = [model_name] if model_name else [DEFAULT_MODEL] + FALLBACK_MODELS

    for name in models_to_try:
        try:
            return _load_single_model(name, device, dtype)
        except Exception as e:
            print(f"Failed to load {name}: {e}")
            if name != models_to_try[-1]:
                print("Trying next model ...")

    raise RuntimeError(f"Could not load any model. Tried: {models_to_try}")


# ---------------------------------------------------------------------------
# Token-by-token generation with logit access
# ---------------------------------------------------------------------------

def _sample_token(logits: torch.Tensor, temperature: float = 1.0,
                  top_k: int = 50, top_p: float = 0.95) -> int:
    """Sample a single token from logits with temperature, top-k, and top-p."""
    logits = logits / max(temperature, 1e-8)

    # Top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, top_k).values[..., -1]
        logits = torch.where(logits < threshold, torch.tensor(float("-inf"), device=logits.device), logits)

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits[mask] = float("-inf")
        logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


def generate_with_logits(
    model,
    tokenizer,
    device: str,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.95,
    watermark_fn: Optional[Callable[[torch.Tensor, list[int], float, int, float], int]] = None,
) -> tuple[str, list[int], list[torch.Tensor]]:
    """Generate text token-by-token, returning text, token IDs, and raw logits.

    Args:
        model: The loaded causal LM.
        tokenizer: Matching tokenizer.
        device: Device string ("cuda", "mps", "cpu").
        prompt: Input text prompt.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
        top_k: Top-k filtering parameter.
        top_p: Top-p (nucleus) filtering parameter.
        watermark_fn: Optional callable(logits, previous_token_ids) → token_id.
                      When provided, this function selects the next token
                      (used by watermarking schemes). previous_token_ids
                      contains only the immediately preceding token (empty
                      list for the first generated token).

    Returns:
        (generated_text, generated_token_ids, logit_vectors)
    """
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    generated_ids: list[int] = []
    all_logits: list[torch.Tensor] = []

    past_key_values = None
    current_input = input_ids  # full prompt on first pass

    with torch.no_grad():
        for _ in range(max_new_tokens):
            outputs = model(current_input, past_key_values=past_key_values)
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :].squeeze(0).float()  # (vocab_size,)
            all_logits.append(logits.cpu())

            if watermark_fn is not None:
                next_token = watermark_fn(logits, generated_ids[-1:], temperature, top_k, top_p)
            else:
                next_token = _sample_token(logits, temperature, top_k, top_p)

            generated_ids.append(next_token)
            current_input = torch.tensor([[next_token]], device=device)

            # Stop on EOS
            if next_token == tokenizer.eos_token_id:
                break

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return generated_text, generated_ids, all_logits
