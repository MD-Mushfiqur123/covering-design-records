"""Fast Simulated Annealing solver for Covering Designs C(v, k, t).
Finds b blocks of size k from {0..v-1} covering every t-subset.
"""
import itertools
import math
import random
import time


def solve_covering_sa(v: int, k: int, t: int, b: int, max_steps: int = 200000, seed: int = 42):
    rng = random.Random(seed)
    t_subsets = list(itertools.combinations(range(v), t))
    idx_of = {sub: idx for idx, sub in enumerate(t_subsets)}
    m = len(t_subsets)

    # Initialize b random k-blocks
    blocks = [sorted(rng.sample(range(v), k)) for _ in range(b)]
    cov = [0] * m
    for blk in blocks:
        for sub in itertools.combinations(blk, t):
            cov[idx_of[sub]] += 1

    uncovered = sum(1 for c in cov if c == 0)
    best_unc = uncovered
    best_blocks = [list(blk) for blk in blocks]
    if uncovered == 0:
        return True, best_blocks, 0

    t0 = time.time()
    temp_start, temp_end = 2.5, 0.05
    for step in range(1, max_steps + 1):
        temp = temp_start * ((temp_end / temp_start) ** (step / max_steps))
        bi = rng.randrange(b)
        blk = blocks[bi]
        pos = rng.randrange(k)
        old_el = blk[pos]
        in_blk = set(blk)
        new_el = rng.randrange(v)
        while new_el in in_blk:
            new_el = rng.randrange(v)

        # Compute delta uncovered
        rem_subs = [idx_of[tuple(sorted(sub + (old_el,)))] for sub in itertools.combinations([x for x in blk if x != old_el], t - 1)]
        add_subs = [idx_of[tuple(sorted(sub + (new_el,)))] for sub in itertools.combinations([x for x in blk if x != old_el], t - 1)]

        delta = 0
        for idx in rem_subs:
            if cov[idx] == 1:
                delta += 1
        for idx in add_subs:
            if cov[idx] == 0:
                delta -= 1

        if delta <= 0 or rng.random() < math.exp(-delta / temp):
            for idx in rem_subs:
                cov[idx] -= 1
            for idx in add_subs:
                cov[idx] += 1
            blk[pos] = new_el
            blk.sort()
            uncovered += delta
            if uncovered < best_unc:
                best_unc = uncovered
                best_blocks = [list(x) for x in blocks]
                if best_unc == 0:
                    return True, best_blocks, time.time() - t0
    return False, best_blocks, time.time() - t0


if __name__ == "__main__":
    # Quick calibration on C(13, 4, 2) = 13 (exact) and C(15, 5, 2) = 13
    for v, k, t, b in [(13, 4, 2, 13), (15, 5, 2, 13)]:
        ok, _, dt = solve_covering_sa(v, k, t, b, max_steps=100000, seed=42)
        print(f"C({v},{k},{t}) b={b}: ok={ok} ({dt:.2f}s)")
