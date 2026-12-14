//! Maximum spanning arborescence (Chu-Liu-Edmonds), written from scratch, and
//! UDPipe 2's head decoding. Ties are broken as in the Python version that was
//! verified against brute force and the LINDAT outputs: the first maximum wins.

const NEG_INF: f64 = f64::NEG_INFINITY;

/// Square matrix, `score[d][h]` = score of node `d` having head `h`.
type Matrix = Vec<Vec<f64>>;

/// Find the maximum spanning tree rooted at node 0.
///
/// NaN (or -inf) marks a forbidden edge; row 0 is ignored; self-loops are never used.
/// Returns the heads, with `heads[0] == -1`; `Err(d)` if node `d` has no possible head.
pub fn chu_liu_edmonds(scores: &[Vec<f64>]) -> Result<Vec<i64>, usize> {
    let matrix: Matrix = scores
        .iter()
        .enumerate()
        .map(|(d, row)| {
            row.iter()
                .enumerate()
                .map(|(h, &s)| if d == h || d == 0 || s.is_nan() { NEG_INF } else { s })
                .collect()
        })
        .collect();
    let mut heads: Vec<i64> = mst(&matrix)?.into_iter().map(|h| h as i64).collect();
    heads[0] = -1;
    Ok(heads)
}

fn mst(score: &Matrix) -> Result<Vec<usize>, usize> {
    let n = score.len();
    let mut heads = vec![0usize; n];
    for d in 1..n {
        let (mut best, mut best_h) = (NEG_INF, None);
        for (h, &value) in score[d].iter().enumerate() {
            if value > best {
                (best, best_h) = (value, Some(h));
            }
        }
        heads[d] = best_h.ok_or(d)?;
    }

    let Some(cycle) = find_cycle(&heads) else {
        return Ok(heads);
    };

    // Contract the cycle into a new node.
    let mut in_cycle = vec![false; n];
    for &node in &cycle {
        in_cycle[node] = true;
    }
    let outside: Vec<usize> = (0..n).filter(|&node| !in_cycle[node]).collect(); // starts with 0
    let mut new_index = vec![usize::MAX; n];
    for (i, &node) in outside.iter().enumerate() {
        new_index[node] = i;
    }
    let c = outside.len();
    let mut contracted = vec![vec![NEG_INF; c + 1]; c + 1];
    let mut best_head_in_cycle = vec![usize::MAX; n]; // outside dependent -> its best head inside the cycle
    let mut best_dep_in_cycle = vec![usize::MAX; n]; // outside head -> the cycle node it enters through

    for &d in &outside[1..] {
        let row = &score[d];
        let new_row = &mut contracted[new_index[d]];
        for &h in &outside {
            new_row[new_index[h]] = row[h];
        }
        let (mut best, mut best_h) = (NEG_INF, usize::MAX);
        for &h in &cycle {
            if row[h] > best {
                (best, best_h) = (row[h], h);
            }
        }
        new_row[c] = best;
        best_head_in_cycle[d] = best_h;
    }

    for &h in &outside {
        let (mut best, mut best_d) = (NEG_INF, usize::MAX);
        for &d in &cycle {
            if score[d][h] == NEG_INF {
                continue;
            }
            let value = score[d][h] - score[d][heads[d]];
            if value > best {
                (best, best_d) = (value, d);
            }
        }
        contracted[c][new_index[h]] = best;
        best_dep_in_cycle[h] = best_d;
    }

    let sub_heads = mst(&contracted).map_err(|d| if d == c { cycle[0] } else { outside[d] })?;

    let mut result = heads.clone();
    for &d in &outside[1..] {
        let h = sub_heads[new_index[d]];
        result[d] = if h == c { best_head_in_cycle[d] } else { outside[h] };
    }
    let entering_head = outside[sub_heads[c]];
    result[best_dep_in_cycle[entering_head]] = entering_head;
    Ok(result)
}

fn find_cycle(heads: &[usize]) -> Option<Vec<usize>> {
    let n = heads.len();
    // 0 = unvisited, 1 = on the current path, 2 = done
    let mut state = vec![0u8; n];
    state[0] = 2;
    for start in 1..n {
        let mut path = Vec::new();
        let mut node = start;
        while state[node] == 0 {
            state[node] = 1;
            path.push(node);
            node = heads[node];
        }
        if state[node] == 1 {
            let position = path.iter().position(|&p| p == node).unwrap();
            return Some(path.split_off(position));
        }
        for visited in path {
            state[visited] = 2;
        }
    }
    None
}

/// numpy/torch `argmax`: the first maximum, or the first NaN if there is one.
fn argmax(values: impl Iterator<Item = f64>) -> usize {
    let (mut best, mut best_i) = (f64::NEG_INFINITY, 0);
    for (i, value) in values.enumerate() {
        if value.is_nan() {
            return i;
        }
        if i == 0 || value > best {
            (best, best_i) = (value, i);
        }
    }
    best_i
}

/// UDPipe 2 head decoding for one sentence.
///
/// `heads_logs` is a row-major `[rows, cols]` matrix of log-probabilities
/// (rows = dependents 1..n, columns = heads 0..), with `rows >= length`, `cols > length`.
/// Returns the `length` heads.
pub fn decode_heads(heads_logs: &[f64], cols: usize, length: usize, single_root: bool) -> Result<Vec<i64>, usize> {
    let mut padded: Matrix = Vec::with_capacity(length + 1);
    padded.push(vec![0.0; length + 1]);
    for d in 0..length {
        padded.push(heads_logs[d * cols..d * cols + length + 1].to_vec());
    }
    if single_root {
        let root = 1 + argmax((0..length).map(|d| heads_logs[d * cols]));
        for row in &mut padded {
            row[0] = f64::NAN;
        }
        padded[root][0] = 0.0;
    }
    let mut heads = chu_liu_edmonds(&padded)?;
    heads.remove(0);
    Ok(heads)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic generator (xorshift), so tests need no extra crates.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn uniform(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn is_tree(heads: &[i64]) -> bool {
        (1..heads.len()).all(|start| {
            let (mut node, mut steps) = (start, 0);
            while node != 0 {
                node = heads[node] as usize;
                steps += 1;
                if steps > heads.len() {
                    return false;
                }
            }
            true
        })
    }

    fn brute_force(scores: &[Vec<f64>]) -> Option<(f64, Vec<i64>)> {
        let n = scores.len();
        let mut best: Option<(f64, Vec<i64>)> = None;
        let mut assignment = vec![0usize; n - 1];
        loop {
            let heads: Vec<i64> = std::iter::once(-1).chain(assignment.iter().map(|&h| h as i64)).collect();
            let valid = (1..n).all(|d| heads[d] as usize != d && !scores[d][heads[d] as usize].is_nan());
            if valid && is_tree(&heads) {
                let total: f64 = (1..n).map(|d| scores[d][heads[d] as usize]).sum();
                if best.as_ref().is_none_or(|(b, _)| total > *b) {
                    best = Some((total, heads));
                }
            }
            let mut k = 0;
            loop {
                if k == n - 1 {
                    return best;
                }
                assignment[k] += 1;
                if assignment[k] < n {
                    break;
                }
                assignment[k] = 0;
                k += 1;
            }
        }
    }

    #[test]
    fn against_brute_force() {
        let mut rng = Rng(0x9E3779B97F4A7C15);
        for trial in 0..3000 {
            let n = 2 + (rng.next() % 6) as usize;
            let mut scores: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| rng.uniform() * 10.0 - 5.0).collect()).collect();
            if trial % 2 == 1 {
                let root = 1 + (rng.next() % (n as u64 - 1)) as usize;
                for (d, row) in scores.iter_mut().enumerate() {
                    if d != root {
                        row[0] = f64::NAN;
                    }
                }
            }
            let heads = chu_liu_edmonds(&scores).unwrap();
            let (best, _) = brute_force(&scores).unwrap();
            let total: f64 = (1..n).map(|d| scores[d][heads[d] as usize]).sum();
            assert!(is_tree(&heads), "trial {trial}: not a tree {heads:?}");
            assert!((total - best).abs() < 1e-9, "trial {trial}: {total} < {best}");
        }
    }

    #[test]
    fn decode_single_root() {
        // Two words both preferring the root; single_root keeps only the better one.
        let logs = [-0.1f64, -3.0, -2.0, 9.9, -0.2, -1.0, -3.0, 9.9];
        assert_eq!(decode_heads(&logs, 4, 2, true).unwrap(), vec![0, 1]);
        assert_eq!(decode_heads(&logs, 4, 2, false).unwrap(), vec![0, 0]);
    }
}
