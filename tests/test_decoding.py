"""Check Chu-Liu-Edmonds against brute-force enumeration of all trees."""

import itertools
import math
import random

from rustypipe.decoding import chu_liu_edmonds


def _is_tree(heads):
    for start in range(1, len(heads)):
        seen, node = set(), start
        while node != 0:
            if node in seen:
                return False
            seen.add(node)
            node = heads[node]
    return True


def _brute_force(scores):
    n = len(scores)
    best, best_heads = -math.inf, None
    for assignment in itertools.product(range(n), repeat=n - 1):
        heads = [-1, *assignment]
        if any(heads[d] == d or math.isnan(scores[d][heads[d]]) for d in range(1, n)) or not _is_tree(heads):
            continue
        total = sum(scores[d][heads[d]] for d in range(1, n))
        if total > best:
            best, best_heads = total, heads
    return best_heads


def test_against_brute_force(trials=3000, seed=42):
    generator = random.Random(seed)
    for trial in range(trials):
        n = generator.randint(2, 7)
        scores = [[generator.gauss(0, 3) for _ in range(n)] for _ in range(n)]
        if trial % 2:  # UDPipe 2 single-root constraint
            root = generator.randint(1, n - 1)
            for row in scores:
                row[0] = math.nan
            scores[root][0] = 0.0
        expected = _brute_force(scores)
        assert chu_liu_edmonds(scores) == expected, (scores, expected)


if __name__ == "__main__":
    test_against_brute_force()
    print("ok")
