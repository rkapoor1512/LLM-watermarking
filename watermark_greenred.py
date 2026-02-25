"""
watermark_greenred.py — Kirchenbauer green-red list watermarking scheme.

Partitions the vocabulary into "green" and "red" lists based on the previous token,
then applies a bias to green-list logits to steer generation toward green tokens.
"""

import hashlib
import hmac

import numpy as np
import torch


def green_red_watermark_fn(logits: torch.Tensor, previous_token_ids: list[int],
                           temperature: float = 1.0, top_k: int = 50, top_p: float = 0.95,
                           key: bytes = b"") -> int:
    """Watermark function for the Kirchenbauer green-red scheme.

    Args:
        logits: Raw logits from the model for the current position (vocab_size,).
        previous_token_ids: List of previously generated token IDs (context).
        temperature: Sampling temperature (passed from generate_with_logits).
        top_k: Top-k filtering parameter (passed from generate_with_logits).
        top_p: Top-p nucleus filtering parameter (passed from generate_with_logits).
        key: Secret key bytes for the pseudorandom green/red list partition.

    Returns:
        Selected token ID with green-list bias applied.
    """
    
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



    # Pseudorandom u via HMAC-SHA256:
    # 1. Hash (key, previous_token) → 32-byte digest, take first 8 bytes as seed integer
    # 2. Seed a numpy Generator and draw vocab_size * 8 bytes at once (vectorized)
    # 3. Reinterpret each 8-byte chunk as uint64 and apply int / 2**64 → float in [0, 1)
    prev_bytes = previous_token_ids[0].to_bytes(4, 'big') if previous_token_ids else b'\x00\x00\x00\x00'
    h = hmac.new(key, prev_bytes, hashlib.sha256).digest()
    seed = int.from_bytes(h[:8], 'big')

    rng = np.random.default_rng(seed)
    byte_block = rng.bytes(logits.shape[0] * 8)

    u_np = np.frombuffer(byte_block, dtype=np.uint64).astype(np.float64) / 2**64
    u = torch.from_numpy(u_np).to(device=logits.device, dtype=torch.float32).clamp(min=1e-20)

    # Green-list bias: add delta to each logit independently with probability 1/2
    delta = 2.0
    green_mask = u < 0.5
    logits = logits + delta * green_mask.float()

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())
