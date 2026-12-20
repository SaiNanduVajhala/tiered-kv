"""Prefix-aware LRU cache simulation."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CacheResult:
    hit_blocks: int
    total_blocks: int

    @property
    def hit_rate(self) -> float:
        return self.hit_blocks / self.total_blocks if self.total_blocks else 0.0


def ideal_prefix_hits(requests: Iterable[Iterable[int]]) -> CacheResult:
    """Compute the infinite-capacity leading-prefix hit rate."""
    seen: set[int] = set()
    hit_blocks = total_blocks = 0
    for request in requests:
        blocks = tuple(request)
        total_blocks += len(blocks)
        for block in blocks:
            if block not in seen:
                break
            hit_blocks += 1
        seen.update(blocks)
    return CacheResult(hit_blocks, total_blocks)


class PrefixLRU:
    """An LRU cache whose requests can reuse only a leading cached prefix."""

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._cache: OrderedDict[int, None] = OrderedDict()

    def process(self, blocks: Iterable[int]) -> CacheResult:
        request = tuple(blocks)
        if len(request) > self.capacity:
            raise ValueError(
                f"capacity {self.capacity} is smaller than request length {len(request)}"
            )

        hit = 0
        for block in request:
            if block not in self._cache:
                break
            hit += 1

        # Reverse touch order keeps the root of a reused prefix newest.
        for block in reversed(request[:hit]):
            self._cache.move_to_end(block)

        for block in request[hit:]:
            self._cache[block] = None
            self._cache.move_to_end(block)

        while len(self._cache) > self.capacity:
            self._cache.popitem(last=False)
        return CacheResult(hit, len(request))

    def __contains__(self, block: int) -> bool:
        return block in self._cache

    def snapshot(self) -> tuple[int, ...]:
        return tuple(self._cache)
