"""Command-line reports for the Phase 1 trace checkpoints."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import argparse
import statistics

from .cache import PrefixLRU, ideal_prefix_hits
from .trace import load_requests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()

    requests = load_requests(args.trace)
    first_three = []
    all_blocks = []
    first_ids = Counter()
    previous = None
    adjacent_reuse = 0
    count = 0
    total_blocks = 0
    lengths = []
    for request in requests:
        if len(first_three) < 3:
            first_three.append(request)
        count += 1
        total_blocks += len(request.blocks)
        lengths.append(len(request.blocks))
        all_blocks.append(request.blocks)
        if request.blocks:
            first_ids[request.blocks[0]] += 1
        if previous is not None:
            common = 0
            for old, new in zip(previous, request.blocks):
                if old != new:
                    break
                common += 1
            adjacent_reuse += bool(common)
        previous = request.blocks

    for index, request in enumerate(first_three, start=1):
        print(f"request_{index}: timestamp={request.timestamp}, blocks={list(request.blocks)}")
    print(f"requests={count}")
    print(f"total_blocks={total_blocks}")
    print(f"unique_block_ids={len(set(block for blocks in all_blocks for block in blocks))}")
    print(f"mean_blocks={total_blocks / count:.3f}")
    print(f"median_blocks={statistics.median(lengths):.1f}")
    print(f"max_blocks={max(lengths)}")
    print(f"adjacent_requests_with_leading_reuse={adjacent_reuse}")
    print(f"most_common_first_ids={first_ids.most_common(5)}")

    ideal = ideal_prefix_hits(all_blocks)
    print(f"ideal_hit_blocks={ideal.hit_blocks}")
    print(f"ideal_total_blocks={ideal.total_blocks}")
    print(f"ideal_hit_rate={ideal.hit_rate:.6%}")

    # A true infinite-capacity simulation needs room for every distinct block.
    capacity = len(set(block for blocks in all_blocks for block in blocks))
    cache = PrefixLRU(capacity)
    results = [cache.process(blocks) for blocks in all_blocks]
    simulated_hits = sum(result.hit_blocks for result in results)
    print(f"infinite_capacity_lru_hit_blocks={simulated_hits}")
    print(f"infinite_capacity_lru_hit_rate={simulated_hits / total_blocks:.6%}")


if __name__ == "__main__":
    main()
