"""零外部依赖的 UTF-8 字节级分词器 (ByteTokenizer)。

【教学导读】
为了保证教学与调试过程完全离线、无需从 HuggingFace 下载几百 MB 的词表文件，
本模块采用确定性的 UTF-8 字节映射方案：
- 预留 Token ID `0..15` 给特殊控制符（`0=BOS`, `1=EOS`, `2=PAD`, `3=DFlash NOISE` 等）。
- 将任意 UTF-8 文本的原始字节 `0..255` 平移映射到 Token ID `16..271`。
这样无论是英文、中文还是代码，都可以 100% 无损编解码 (Round-trip)。
"""

from __future__ import annotations

from pathlib import Path


class ByteTokenizer:
    """UTF-8 字节分词器：预留 0..15 为特殊 Token，16..271 对应 UTF-8 字节 0..255。"""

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
