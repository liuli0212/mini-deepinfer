"""混合分页 KV/状态缓存池 (`KVCachePool`)、单层缓存视图 (`LayerKVCache`) 与物理块分配器。

【教学导读】
DeepSeek-V4.1 的 KV Cache 并非单一的传统表格，而是由 **5 类异构缓存** 协同组成的混合存储体系：
1. **`swa_cache`（局部滑动窗口环形缓存）**：
   形状 `[max_num_seqs, swa_ring_size, head_dim]`，按序列槽位 `state_slot` 寻址，通过 `pos % swa_ring_size`
   循环覆写。为了支持投机解码被拒时的零拷贝回滚，环大小额外增加了 `max_backtracking_tokens` 余量。
2. **`ca_cache`（远距压缩 KV 分页块池，Paged Attention）**：
   形状 `[num_blocks, block_size // compress_ratio, head_dim]`，通过每个序列的页表 `block_table` 按需分配物理块。
   **跨层零拷贝**：仅在 KV 源层分配物理 Tensor，消费层的 `LayerKVCache.ca_cache` 直接指向源层同一个 Tensor！
3. **`ca_state`（C2 压缩器跨步状态环形缓存）**：
   形状 `[max_num_seqs, state_ring_size, 2, head_dim]`，保存最近若干位置的 `(score, latent)`，
   使得跨 Chunked Prefill 边界和逐 Token Decode 时的偶-奇配对压缩与全量 Prefill 严格一致。
4. **`ica_cache`（稀疏索引器 Key 分页块池）**：
   形状 `[num_blocks, block_size // compress_ratio, index_head_dim]`，仅在 index-K 源层分配，供 `MQAIndexer` 检索。
5. **`dflash_caches`（DFlash 投机层专属 SWA 环形缓存）**：
   保存主模型目标层投影出的历史 Key 以及当前步临时写入的草稿 Key。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mini_deepinfer.config import V41Config


class BlockAllocator:
    """基于空闲栈 (Free-List) 的 O(1) 物理缓存块 / 序列状态槽位分配器。"""

    def __init__(self, num_items: int) -> None:
        if num_items <= 0:
            raise ValueError(f"num_items must be positive, got {num_items}")
        self.capacity = num_items
        # Reserve slot 0 if desired? Here all slots [0..num_items-1] are managed cleanly.
        self._free: list[int] = list(range(num_items - 1, -1, -1))

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise RuntimeError(f"Out of free cache blocks/slots (capacity={self.capacity})")
        return self._free.pop()

    def allocate_many(self, count: int) -> list[int]:
        if count > len(self._free):
            raise RuntimeError(f"Requested {count} blocks, only {len(self._free)} free")
        return [self._free.pop() for _ in range(count)]

    def free(self, idx: int) -> None:
        self._free.append(idx)

    def free_many(self, indices: list[int]) -> None:
        self._free.extend(indices)


@dataclass
class LayerKVCache:
    """All cache tensors bound to one transformer layer (some may alias source layers)."""

    layer_id: int
    compress_ratio: int
    block_size: int  # Uncompressed tokens per physical block
    swa_ring_size: int
    swa_cache: torch.Tensor  # [num_state_slots, swa_ring_size, head_dim]
    ca_cache: torch.Tensor | None = None  # [num_blocks, block_size // ratio, head_dim]
    ca_state: torch.Tensor | None = None  # [num_state_slots, state_ring_size, 2, head_dim] (ratio == 2)
    ica_cache: torch.Tensor | None = None  # [num_blocks, block_size // ratio, index_head_dim]

    @property
    def compressed_block_size(self) -> int:
        assert self.compress_ratio > 0
        return self.block_size // self.compress_ratio

    def store_swa(self, state_slot: int, positions: torch.Tensor, kv_swa: torch.Tensor) -> None:
        """Write trailing `[min(L, swa_ring_size), head_dim]` SWA KV vectors into ring slots.

        Slicing the trailing `swa_ring_size` entries guarantees no duplicate ring indices
        in a single scatter write (which would race on GPU/MPS).
        """
        n = len(positions)
        if n == 0:
            return
        if n > self.swa_ring_size:
            positions = positions[-self.swa_ring_size :]
            kv_swa = kv_swa[-self.swa_ring_size :]
        ring_idx = (positions % self.swa_ring_size).to(dtype=torch.long)
        self.swa_cache[state_slot, ring_idx] = kv_swa.to(self.swa_cache.dtype)

    def load_swa_range(self, state_slot: int, start_pos: int, end_pos: int) -> torch.Tensor:
        """Load SWA keys for uncompressed positions `[start_pos, end_pos)` -> `[end_pos - start_pos, head_dim]`."""
        if end_pos <= start_pos:
            return self.swa_cache.new_empty((0, self.swa_cache.shape[-1]))
        pos = torch.arange(start_pos, end_pos, dtype=torch.long, device=self.swa_cache.device)
        return self.swa_cache[state_slot, pos % self.swa_ring_size]

    def store_ca(self, block_table: list[int], start_c_idx: int, kv_ca: torch.Tensor) -> None:
        """Write `[N_c, head_dim]` compressed KV tokens starting at compressed index `start_c_idx`."""
        assert self.ca_cache is not None
        n_c = len(kv_ca)
        if n_c == 0:
            return
        cbs = self.compressed_block_size
        vals = kv_ca.to(self.ca_cache.dtype)
        for offset in range(n_c):
            c_idx = start_c_idx + offset
            phys_blk = block_table[c_idx // cbs]
            slot = c_idx % cbs
            self.ca_cache[phys_blk, slot] = vals[offset]

    def load_ca(self, block_table: list[int], num_compressed: int) -> torch.Tensor:
        """Gather `[num_compressed, head_dim]` compressed KV tokens `[0..num_compressed)` via `block_table`."""
        assert self.ca_cache is not None
        if num_compressed <= 0:
            return self.ca_cache.new_empty((0, self.ca_cache.shape[-1]))
        cbs = self.compressed_block_size
        num_full_blocks = (num_compressed + cbs - 1) // cbs
        blk_ids = torch.tensor(block_table[:num_full_blocks], dtype=torch.long, device=self.ca_cache.device)
        gathered = self.ca_cache[blk_ids].reshape(-1, self.ca_cache.shape[-1])
        return gathered[:num_compressed]

    def store_ica(self, block_table: list[int], start_c_idx: int, index_k: torch.Tensor) -> None:
        """Write `[N_c, index_head_dim]` indexer keys starting at `start_c_idx`."""
        assert self.ica_cache is not None
        n_c = len(index_k)
        if n_c == 0:
            return
        cbs = self.compressed_block_size
        vals = index_k.to(self.ica_cache.dtype)
        for offset in range(n_c):
            c_idx = start_c_idx + offset
            phys_blk = block_table[c_idx // cbs]
            slot = c_idx % cbs
            self.ica_cache[phys_blk, slot] = vals[offset]

    def load_ica(self, block_table: list[int], num_compressed: int) -> torch.Tensor:
        """Gather `[num_compressed, index_head_dim]` indexer keys `[0..num_compressed)` via `block_table`."""
        assert self.ica_cache is not None
        if num_compressed <= 0:
            return self.ica_cache.new_empty((0, self.ica_cache.shape[-1]))
        cbs = self.compressed_block_size
        num_full_blocks = (num_compressed + cbs - 1) // cbs
        blk_ids = torch.tensor(block_table[:num_full_blocks], dtype=torch.long, device=self.ica_cache.device)
        gathered = self.ica_cache[blk_ids].reshape(-1, self.ica_cache.shape[-1])
        return gathered[:num_compressed]

    def load_ca_state(self, state_slot: int, pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Load cached C2 `(score, latent)` pair at absolute token position `pos`."""
        assert self.ca_state is not None
        ring_idx = pos % self.ca_state.shape[1]
        entry = self.ca_state[state_slot, ring_idx]
        return entry[0], entry[1]

    def store_ca_state(self, state_slot: int, start_pos: int, scores: torch.Tensor, latents: torch.Tensor) -> None:
        """Write trailing `[min(L, state_ring_size), head_dim]` C2 `(score, latent)` states into ring slots."""
        assert self.ca_state is not None
        n = len(scores)
        if n == 0:
            return
        ring_size = self.ca_state.shape[1]
        if n > ring_size:
            offset = n - ring_size
            start_pos += offset
            scores = scores[offset:]
            latents = latents[offset:]
        pos_arr = torch.arange(start_pos, start_pos + len(scores), dtype=torch.long, device=self.ca_state.device)
        ring_slots = pos_arr % ring_size
        self.ca_state[state_slot, ring_slots, 0] = scores.to(self.ca_state.dtype)
        self.ca_state[state_slot, ring_slots, 1] = latents.to(self.ca_state.dtype)


class KVCachePool:
    """Engine-level owner of all main-layer and DFlash-layer KV/state caches + allocators.

    Honors `SharedLayerTopology`: consumer layers share the exact same `ca_cache`,
    `ca_state`, and `ica_cache` tensor storage as their source layers (zero duplicate memory).
    """

    def __init__(
        self,
        cfg: V41Config,
        *,
        num_blocks: int = 256,
        max_num_seqs: int = 16,
        block_size: int = 16,
        max_backtracking_tokens: int = 8,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        if block_size % 2 != 0:
            raise ValueError(f"block_size ({block_size}) must be divisible by max compress_ratio (2)")
        self.cfg = cfg
        self.num_blocks = num_blocks
        self.max_num_seqs = max_num_seqs
        self.block_size = block_size
        self.max_backtracking_tokens = max_backtracking_tokens
        self.swa_ring_size = cfg.sliding_window + max_backtracking_tokens
        self.state_ring_size = 2 + max_backtracking_tokens  # Enough for C2 window + speculative rollback
        self.dtype = dtype
        self.device = torch.device(device)

        self.block_allocator = BlockAllocator(num_blocks)
        self.state_allocator = BlockAllocator(max_num_seqs)

        topo = cfg.shared_topology
        self.main_caches: list[LayerKVCache] = []

        # Allocate caches on source layers, alias on consumer layers.
        ca_by_source: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}
        ica_by_source: dict[int, torch.Tensor] = {}

        for spec in cfg.layer_specs:
            l = spec.layer_id
            swa = torch.zeros((max_num_seqs, self.swa_ring_size, cfg.head_dim), dtype=dtype, device=self.device)
            ca_cache: torch.Tensor | None = None
            ca_state: torch.Tensor | None = None
            ica_cache: torch.Tensor | None = None

            if spec.has_packed_kv:
                kv_src = topo.kv_source_of(l)
                if kv_src not in ca_by_source:
                    cbs = block_size // spec.compress_ratio
                    ca = torch.zeros((num_blocks, cbs, cfg.head_dim), dtype=dtype, device=self.device)
                    st = (
                        torch.zeros((max_num_seqs, self.state_ring_size, 2, cfg.head_dim), dtype=torch.float32, device=self.device)
                        if spec.compress_ratio == 2
                        else None
                    )
                    ca_by_source[kv_src] = (ca, st)
                ca_cache, ca_state = ca_by_source[kv_src]

                if spec.is_sparse:
                    ik_src = topo.index_k_source_of(l)
                    if ik_src not in ica_by_source:
                        cbs = block_size // spec.compress_ratio
                        ica_by_source[ik_src] = torch.zeros(
                            (num_blocks, cbs, cfg.index_head_dim), dtype=dtype, device=self.device
                        )
                    ica_cache = ica_by_source[ik_src]

            self.main_caches.append(
                LayerKVCache(
                    layer_id=l,
                    compress_ratio=spec.compress_ratio,
                    block_size=block_size,
                    swa_ring_size=self.swa_ring_size,
                    swa_cache=swa,
                    ca_cache=ca_cache,
                    ca_state=ca_state,
                    ica_cache=ica_cache,
                )
            )

        # DFlash / MTP layers use dedicated per-layer SWA ring caches (storing main-token keys + draft keys).
        self.dflash_caches: list[LayerKVCache] = []
        dflash_ring_size = cfg.sliding_window + max(cfg.dspark_block_size, max_backtracking_tokens) + max_backtracking_tokens
        for i in range(cfg.num_nextn_predict_layers):
            swa = torch.zeros((max_num_seqs, dflash_ring_size, cfg.head_dim), dtype=dtype, device=self.device)
            self.dflash_caches.append(
                LayerKVCache(
                    layer_id=cfg.num_hidden_layers + i,
                    compress_ratio=0,
                    block_size=block_size,
                    swa_ring_size=dflash_ring_size,
                    swa_cache=swa,
                )
            )

    def ensure_blocks(self, block_table: list[int], required_tokens: int) -> None:
        """Allocate additional physical blocks if `required_tokens` exceeds current `block_table` capacity."""
        needed_blocks = (required_tokens + self.block_size - 1) // self.block_size
        if needed_blocks > len(block_table):
            block_table.extend(self.block_allocator.allocate_many(needed_blocks - len(block_table)))

    def trim_blocks(self, block_table: list[int], active_tokens: int) -> None:
        """Release trailing blocks beyond `active_tokens` (e.g. after rollback or completion)."""
        needed_blocks = (active_tokens + self.block_size - 1) // self.block_size
        while len(block_table) > needed_blocks:
            self.block_allocator.free(block_table.pop())

    def memory_bytes(self) -> int:
        """Total bytes allocated across all unique cache tensors."""
        seen: set[int] = set()
        total = 0
        for cache in self.main_caches + self.dflash_caches:
            for t in (cache.swa_cache, cache.ca_cache, cache.ca_state, cache.ica_cache):
                if t is not None and t.data_ptr() not in seen:
                    seen.add(t.data_ptr())
                    total += t.numel() * t.element_size()
        return total
