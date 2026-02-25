"""
prng.py — HMAC-based keyed hash utilities for watermarking.

Provides:
- keyed_hash_to_float(): Maps (key, token_ids) → deterministic float in [0, 1)
- keyed_hash_to_permutation(): Maps (key, token_ids) → deterministic permutation of vocab
"""


def keyed_hash_to_float(key: bytes, token_ids: list[int]) -> float:
    """Map a key and token context to a deterministic float in [0, 1)."""
    raise NotImplementedError("Will be implemented in Phase 2")


def keyed_hash_to_permutation(key: bytes, token_ids: list[int], vocab_size: int) -> list[int]:
    """Map a key and token context to a deterministic permutation of range(vocab_size)."""
    raise NotImplementedError("Will be implemented in Phase 2")
