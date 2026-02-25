"""
detect.py — Detection and scoring for both watermarking schemes.

Provides statistical tests to determine whether a given text was generated
with a watermark, and returns a score/p-value.
"""

import hashlib
import hmac
import math

import numpy as np
from scipy.stats import norm


def detect_gumbel(text: str, tokenizer, key: bytes, prompt: str = "", model=None, device: str = "cpu") -> dict:
    """Statistical Gumbel/Aaronson detector (no model or logit access needed).

    For each token w_t in the generated text, replays the watermark's HMAC-seeded
    PRNG to recover r_{w_t} — the pseudorandom score that was assigned to the chosen
    token during generation. Accumulates log(r_{w_t}) and computes a z-score.

    Theory
    ------
    Under H₀ (no watermark): w_t is independent of the pseudorandom stream, so
    r_{w_t} ~ Uniform(0, 1)  →  E[log r] = -1,  Var[log r] = 1.

    Under H₁ (watermarked): the Gumbel-max argmax biases the chosen token toward
    high u values, so log(r_{w_t}) has mean closer to 0.

    Test statistic:
        S  = (1/T) Σ_t log(r_{w_t})
        z  = √T · (S + 1)          ← N(0, 1) under H₀ by CLT

    Args:
        text: The generated text to analyze (just the generated part, not the prompt).
        tokenizer: The model's tokenizer.
        key: Secret key bytes used during watermarked generation.
        prompt: Unused (kept for API compatibility).
        model: Unused (kept for API compatibility).
        device: Unused (kept for API compatibility).

    Returns:
        Dict with keys: verdict, is_watermarked, z_score, p_value, mean_log_r, num_tokens.
    """
    vocab_size = len(tokenizer)
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    T = len(token_ids)

    if T == 0:
        return {
            "verdict": "Text is too short to analyze",
            "is_watermarked": False,
            "z_score": 0.0,
            "p_value": "1.00e+00",
            "mean_log_r": 0.0,
            "num_tokens": 0,
        }

    log_r_sum = 0.0

    for t, w_t in enumerate(token_ids):
        # Mirror the context logic in gumbel_watermark_fn:
        # context = the single immediately-preceding *generated* token.
        # The first generated token has no predecessor → b'\x00\x00\x00\x00'.
        if t == 0:
            prev_bytes = b'\x00\x00\x00\x00'
        else:
            prev_bytes = token_ids[t - 1].to_bytes(4, 'big')

        # Replay the PRNG seeding from watermark_gumbel.py
        h = hmac.new(key, prev_bytes, hashlib.sha256).digest()
        seed = int.from_bytes(h[:8], 'big')

        rng = np.random.default_rng(seed)
        byte_block = rng.bytes(vocab_size * 8)
        u_np = np.frombuffer(byte_block, dtype=np.uint64).astype(np.float64) / 2**64

        # r_{w_t} is the pseudorandom score assigned to the chosen token
        r_wt = max(float(u_np[w_t]), 1e-20)
        log_r_sum += math.log(r_wt)

    S = log_r_sum / T
    z_score = math.sqrt(T) * (S + 1.0)   # N(0,1) under H₀
    p_value = float(norm.sf(z_score))     # one-tailed: P(Z ≥ z | H₀)

    # Threshold: z > 4 corresponds to p < 3.2e-5 (very strong evidence)
    is_watermarked = z_score > 4.0

    return {
        "verdict": "Watermarked (Gumbel/Aaronson)" if is_watermarked else "Not watermarked",
        "is_watermarked": is_watermarked,
        "z_score": round(z_score, 3),
        "p_value": f"{p_value:.2e}",
        "mean_log_r": round(S, 4),
        "num_tokens": T,
    }


def detect_green_red(text: str, tokenizer, key: bytes, prompt: str = "") -> dict:
    """Score text for Kirchenbauer green-red watermark presence.

    For each token w_t in the generated text, replays the same HMAC-seeded PRNG
    used during generation to reconstruct the green/red partition, then checks
    whether w_t landed in the green list (u[w_t] < 0.5).

    Theory
    ------
    Under H₀ (no watermark): each token is green with probability 0.5
        → green_count ~ Binomial(T, 0.5)
        → z = (green_count - T/2) / sqrt(T/4)  ~  N(0, 1)

    Under H₁ (watermarked): green tokens are upweighted by delta, so
    green_count is biased high → z >> 0.

    Args:
        text: The generated text to analyze (just the generated part, not the prompt).
        tokenizer: The model's tokenizer.
        key: Secret key bytes used during watermarked generation.
        prompt: Unused (kept for API compatibility).

    Returns:
        Dict with keys: verdict, is_watermarked, z_score, p_value, num_green, num_total.
    """
    vocab_size = len(tokenizer)
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    T = len(token_ids)

    if T == 0:
        return {
            "verdict": "Text is too short to analyze",
            "is_watermarked": False,
            "z_score": 0.0,
            "p_value": "1.00e+00",
            "num_green": 0,
            "num_total": 0,
        }

    num_green = 0

    for t, w_t in enumerate(token_ids):
        # Mirror the context logic in green_red_watermark_fn:
        # context = the single immediately-preceding generated token.
        # The first generated token has no predecessor → b'\x00\x00\x00\x00'.
        if t == 0:
            prev_bytes = b'\x00\x00\x00\x00'
        else:
            prev_bytes = token_ids[t - 1].to_bytes(4, 'big')

        # Replay the PRNG seeding from watermark_greenred.py
        h = hmac.new(key, prev_bytes, hashlib.sha256).digest()
        seed = int.from_bytes(h[:8], 'big')

        rng = np.random.default_rng(seed)
        byte_block = rng.bytes(vocab_size * 8)
        u_np = np.frombuffer(byte_block, dtype=np.uint64).astype(np.float64) / 2**64

        # Token is green if its pseudorandom score is below 0.5
        if u_np[w_t] < 0.5:
            num_green += 1

    # One-proportion z-test: H₀ is p_green = 0.5
    z_score = (num_green - T * 0.5) / math.sqrt(T * 0.25)
    p_value = float(norm.sf(z_score))

    is_watermarked = z_score > 4.0

    return {
        "verdict": "Watermarked (Kirchenbauer green-red)" if is_watermarked else "Not watermarked",
        "is_watermarked": is_watermarked,
        "z_score": round(z_score, 3),
        "p_value": f"{p_value:.2e}",
        "num_green": num_green,
        "num_total": T,
    }
