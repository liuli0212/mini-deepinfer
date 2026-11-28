"""Zero-dependency byte-level tokenizer for offline Mac/Linux experiments."""

from __future__ import annotations

from pathlib import Path


class ByteTokenizer:
    """UTF-8 byte tokenizer reserving IDs 0..15 for special tokens (BOS/EOS/PAD/NOISE).

    Maps raw bytes 0..255 to token IDs 16..271 so any UTF-8 text (English, Chinese,
    code, etc.) round-trips cleanly without external tokenizer downloads.
    """

    BYTE_OFFSET = 16

    def __init__(
        self,
        vocab_size: int = 512,
        *,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
    ) -> None:
        if vocab_size < self.BYTE_OFFSET + 256:
            raise ValueError(f"vocab_size ({vocab_size}) must be >= {self.BYTE_OFFSET + 256}")
        self.vocab_size = vocab_size
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

    def encode(self, text: str, *, add_bos: bool = True) -> list[int]:
        ids = [self.bos_token_id] if add_bos else []
        ids.extend(self.BYTE_OFFSET + b for b in text.encode("utf-8"))
        return ids

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for tid in token_ids:
            if self.BYTE_OFFSET <= tid < self.BYTE_OFFSET + 256:
                raw.append(tid - self.BYTE_OFFSET)
            elif not skip_special_tokens:
                raw.extend(f"<tok:{tid}>".encode("utf-8"))
        return raw.decode("utf-8", errors="replace")


def load_tokenizer(
    model_path: str | Path | None = None,
    *,
    vocab_size: int = 512,
    bos_token_id: int = 0,
    eos_token_id: int = 1,
    pad_token_id: int = 2,
) -> ByteTokenizer:
    """Return a ready-to-use tokenizer (defaults to `ByteTokenizer`)."""
    del model_path  # Reserved for optional HF tokenizer.json integration.
    return ByteTokenizer(
        vocab_size=vocab_size,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )
