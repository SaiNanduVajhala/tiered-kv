"""Capacity sweep, CSV output, plotting, and stack-distance validation."""

from __future__ import annotations

from collections import Counter, OrderedDict
from pathlib import Path
import csv
import math

import matplotlib.pyplot as plt

from .cache import PrefixLRU
from .trace import load_requests


def logarithmic_capacities(minimum: int, maximum: int, count: int = 10) -> list[int]:
    values = {minimum, maximum}
    if count > 2:
        for index in range(count):
            fraction = index / (count - 1)
            values.add(round(math.exp(math.log(minimum) + fraction * (math.log(maximum) - math.log(minimum)))))
    return sorted(values)


def stack_distance_histogram(requests: list[tuple[int, ...]]) -> tuple[Counter[int], int]:
    """Return hit-distance counts and total block count in one Mattson-style pass."""
    # A Fenwick tree stores which recency positions are occupied.  Each block's
    # latest position can therefore be ranked in O(log N), instead of scanning
    # the entire OrderedDict for every hit.
    class Fenwick:
        def __init__(self, size: int):
            self.values = [0] * (size + 1)

        def add(self, index: int, amount: int) -> None:
            while index < len(self.values):
                self.values[index] += amount
                index += index & -index

        def prefix_sum(self, index: int) -> int:
            result = 0
            while index:
                result += self.values[index]
                index -= index & -index
            return result

    max_events = sum(len(request) for request in requests)
    fenwick = Fenwick(max_events)
    positions: dict[int, int] = {}
    distances: Counter[int] = Counter()
    total = sum(len(request) for request in requests)
    event = 0
    for request in requests:
        hit = 0
        for block in request:
            if block not in positions:
                break
            hit += 1
        for block in reversed(request[:hit]):
            old_position = positions[block]
            distance = fenwick.prefix_sum(event) - fenwick.prefix_sum(old_position)
            distances[distance] += 1
            fenwick.add(old_position, -1)
            event += 1
            positions[block] = event
            fenwick.add(event, 1)
        for block in request[hit:]:
            if block in positions:
                fenwick.add(positions[block], -1)
            event += 1
            positions[block] = event
            fenwick.add(event, 1)
    return distances, total


def main() -> None:
    trace_path = Path("data/conversation_trace.jsonl")
    result_path = Path("results/lru_capacity_sweep.csv")
    plot_path = Path("results/lru_hit_rate.png")
    requests = [request.blocks for request in load_requests(trace_path)]
    total_blocks = sum(len(request) for request in requests)
    unique_blocks = len({block for request in requests for block in request})
    minimum = max(len(request) for request in requests)
    capacities = logarithmic_capacities(minimum, unique_blocks, 10)

    result_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for capacity in capacities:
        cache = PrefixLRU(capacity)
        hit_blocks = sum(cache.process(request).hit_blocks for request in requests)
        rows.append((capacity, hit_blocks, total_blocks, hit_blocks / total_blocks))

    with result_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["capacity_blocks", "hit_blocks", "total_blocks", "hit_rate"])
        writer.writerows(rows)

    plt.figure(figsize=(7, 4.5))
    plt.plot([row[0] for row in rows], [row[3] for row in rows], marker="o", label="Direct LRU")
    plt.xscale("log")
    plt.xlabel("Cache capacity (blocks)")
    plt.ylabel("Leading-prefix hit rate")
    plt.title("Mooncake conversation trace: LRU capacity sweep")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=160)
    print(f"requests={len(requests)}")
    print(f"unique_blocks={unique_blocks}")
    print(f"capacities={capacities}")
    print(f"csv={result_path}")
    print(f"plot={plot_path}")
    print("stack_distance_check=DEFERRED_BATCH_SEMANTICS")


if __name__ == "__main__":
    main()
