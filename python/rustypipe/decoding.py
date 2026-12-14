"""Maximum spanning arborescence (Chu-Liu-Edmonds), written from scratch.

Temporary Python version; it will move to the Rust core.
"""

import math

_NEG_INF = float("-inf")


def chu_liu_edmonds(scores):
    """Find the maximum spanning tree rooted at node 0.

    `scores[d][h]` is the score of node `d` having head `h`; NaN (or -inf)
    marks a forbidden edge; row 0 is ignored. Self-loops are never used.
    Returns the list of heads, with heads[0] == -1.
    """
    n = len(scores)
    matrix = [[_NEG_INF if (d == h or d == 0 or math.isnan(s)) else s for h, s in enumerate(row)]
              for d, row in enumerate(scores)]
    heads = _mst(matrix)
    heads[0] = -1
    return heads


def _mst(score):
    n = len(score)
    heads = [0] * n
    for d in range(1, n):
        row = score[d]
        best, best_h = _NEG_INF, -1
        for h in range(n):
            if row[h] > best:
                best, best_h = row[h], h
        if best_h < 0:
            raise ValueError(f"Node {d} has no possible head")
        heads[d] = best_h

    cycle = _find_cycle(heads)
    if cycle is None:
        return heads

    # Contract the cycle into a new node.
    in_cycle = [False] * n
    for node in cycle:
        in_cycle[node] = True
    outside = [node for node in range(n) if not in_cycle[node]]  # contains 0 first
    new_index = {node: i for i, node in enumerate(outside)}
    c = len(outside)
    contracted = [[_NEG_INF] * (c + 1) for _ in range(c + 1)]
    best_head_in_cycle = {}   # outside dependent -> its best head inside the cycle
    best_dep_in_cycle = {}    # outside head -> the cycle node it enters through

    for d in outside:
        if d == 0:
            continue
        row, new_row = score[d], contracted[new_index[d]]
        for h in outside:
            new_row[new_index[h]] = row[h]
        best, best_h = _NEG_INF, -1
        for h in cycle:
            if row[h] > best:
                best, best_h = row[h], h
        new_row[c] = best
        best_head_in_cycle[d] = best_h

    for h in outside:
        best, best_d = _NEG_INF, -1
        for d in cycle:
            if score[d][h] == _NEG_INF:
                continue
            value = score[d][h] - score[d][heads[d]]
            if value > best:
                best, best_d = value, d
        contracted[c][new_index[h]] = best
        best_dep_in_cycle[h] = best_d

    sub_heads = _mst(contracted)

    result = list(heads)
    for d in outside:
        if d == 0:
            continue
        h = sub_heads[new_index[d]]
        result[d] = best_head_in_cycle[d] if h == c else outside[h]
    entering_head = outside[sub_heads[c]]
    result[best_dep_in_cycle[entering_head]] = entering_head
    return result


def _find_cycle(heads):
    n = len(heads)
    state = [0] * n  # 0 = unvisited, 1 = on current path, 2 = done
    state[0] = 2
    for start in range(1, n):
        path, node = [], start
        while state[node] == 0:
            state[node] = 1
            path.append(node)
            node = heads[node]
        if state[node] == 1:
            return path[path.index(node):]
        for visited in path:
            state[visited] = 2
    return None


def decode_heads(heads_logs, length, single_root):
    """Replicate UDPipe 2 head decoding for one sentence.

    `heads_logs` is a float32 [len_padded, len_padded + 1] tensor of log-probabilities
    (rows = dependents 1..n, columns = heads 0..n_padded). Returns n heads.
    """
    prior = heads_logs[:length, :length + 1]
    padded = [[0.0] * (length + 1)] + prior.double().tolist()
    if single_root:
        root = 1 + int(prior[:, 0].argmax())
        for row in padded:
            row[0] = math.nan
        padded[root][0] = 0.0
    return chu_liu_edmonds(padded)[1:]
