from sim.cache import PrefixLRU, ideal_prefix_hits


def test_repeated_request_hits_all_blocks():
    cache = PrefixLRU(2)
    assert cache.process(["A", "B"]).hit_blocks == 0
    assert cache.process(["A", "B"]).hit_blocks == 2


def test_intervening_request_evicts_old_prefix_when_capacity_is_two():
    cache = PrefixLRU(2)
    cache.process(["A", "B"])
    cache.process(["C"])
    assert cache.snapshot() == ("B", "C")
    assert cache.process(["A", "B"]).hit_blocks == 0


def test_only_leading_shared_block_counts():
    cache = PrefixLRU(3)
    cache.process(["A", "B", "C"])
    assert cache.process(["A", "X", "C"]).hit_blocks == 1


def test_infinite_capacity_matches_ideal_result():
    requests = [["A", "B"], ["A", "C"], ["A", "B"], ["D"]]
    ideal = ideal_prefix_hits(requests)
    cache = PrefixLRU(3)
    simulated = [cache.process(request) for request in requests]
    assert sum(result.hit_blocks for result in simulated) == ideal.hit_blocks
    assert sum(result.total_blocks for result in simulated) == ideal.total_blocks
