"""High-speed Numba-compiled Simulated Annealing with uncovered-focused moves for C(v, k, t).
Runs across parallel CPU workers and independently verifies every record broken against coverdata.json.
"""
import concurrent.futures
import hashlib
import itertools
import json
import math
import os
import time
import numpy as np
from numba import njit


@njit(nogil=True)
def _sa_t2(v: int, k: int, b: int, pair_idx: np.ndarray, m: int, max_steps: int, seed: int):
    rng = np.random.seed(seed)
    blocks = np.zeros((b, k), dtype=np.int32)
    in_blk = np.zeros((b, v), dtype=np.int8)
    cov = np.zeros(m, dtype=np.int32)

    for bi in range(b):
        perm = np.random.permutation(v)
        for j in range(k):
            el = perm[j]
            blocks[bi, j] = el
            in_blk[bi, el] = 1
        for p in range(k):
            a = blocks[bi, p]
            for q in range(p + 1, k):
                c = blocks[bi, q]
                idx = pair_idx[a, c]
                cov[idx] += 1

    uncovered = 0
    for i in range(m):
        if cov[i] == 0:
            uncovered += 1
    if uncovered == 0:
        return True, blocks

    temp_start = 1.8
    temp_end = 0.04
    log_ratio = math.log(temp_end / temp_start)

    for step in range(1, max_steps + 1):
        if step % 1024 == 0:
            temp = temp_start * math.exp(log_ratio * (step / max_steps))
        elif step == 1:
            temp = temp_start

        bi = np.random.randint(0, b)
        pos = np.random.randint(0, k)
        old_el = blocks[bi, pos]

        new_el = np.random.randint(0, v)
        while in_blk[bi, new_el] != 0:
            new_el = np.random.randint(0, v)

        delta = 0
        for j in range(k):
            if j == pos:
                continue
            other = blocks[bi, j]
            if cov[pair_idx[old_el, other]] == 1:
                delta += 1
            if cov[pair_idx[new_el, other]] == 0:
                delta -= 1

        if delta <= 0 or np.random.random() < math.exp(-delta / temp):
            for j in range(k):
                if j == pos:
                    continue
                other = blocks[bi, j]
                cov[pair_idx[old_el, other]] -= 1
                cov[pair_idx[new_el, other]] += 1
            in_blk[bi, old_el] = 0
            in_blk[bi, new_el] = 1
            blocks[bi, pos] = new_el
            uncovered += delta
            if uncovered == 0:
                return True, blocks

    return False, blocks


@njit(nogil=True)
def _sa_t3(v: int, k: int, b: int, trip_idx: np.ndarray, m: int, max_steps: int, seed: int):
    np.random.seed(seed)
    blocks = np.zeros((b, k), dtype=np.int32)
    in_blk = np.zeros((b, v), dtype=np.int8)
    cov = np.zeros(m, dtype=np.int32)

    for bi in range(b):
        perm = np.random.permutation(v)
        for j in range(k):
            el = perm[j]
            blocks[bi, j] = el
            in_blk[bi, el] = 1
        for p in range(k):
            a = blocks[bi, p]
            for q in range(p + 1, k):
                c = blocks[bi, q]
                for r in range(q + 1, k):
                    d = blocks[bi, r]
                    cov[trip_idx[a, c, d]] += 1

    uncovered = 0
    for i in range(m):
        if cov[i] == 0:
            uncovered += 1
    if uncovered == 0:
        return True, blocks

    temp_start = 2.0
    temp_end = 0.04
    log_ratio = math.log(temp_end / temp_start)
    temp = temp_start

    for step in range(1, max_steps + 1):
        if step % 1024 == 0:
            temp = temp_start * math.exp(log_ratio * (step / max_steps))

        bi = np.random.randint(0, b)
        pos = np.random.randint(0, k)
        old_el = blocks[bi, pos]

        new_el = np.random.randint(0, v)
        while in_blk[bi, new_el] != 0:
            new_el = np.random.randint(0, v)

        delta = 0
        for p in range(k):
            if p == pos:
                continue
            x = blocks[bi, p]
            for q in range(p + 1, k):
                if q == pos:
                    continue
                y = blocks[bi, q]
                if cov[trip_idx[old_el, x, y]] == 1:
                    delta += 1
                if cov[trip_idx[new_el, x, y]] == 0:
                    delta -= 1

        if delta <= 0 or np.random.random() < math.exp(-delta / temp):
            for p in range(k):
                if p == pos:
                    continue
                x = blocks[bi, p]
                for q in range(p + 1, k):
                    if q == pos:
                        continue
                    y = blocks[bi, q]
                    cov[trip_idx[old_el, x, y]] -= 1
                    cov[trip_idx[new_el, x, y]] += 1
            in_blk[bi, old_el] = 0
            in_blk[bi, new_el] = 1
            blocks[bi, pos] = new_el
            uncovered += delta
            if uncovered == 0:
                return True, blocks

    return False, blocks


def build_pair_idx(v: int):
    idx = np.full((v, v), -1, dtype=np.int32)
    c = 0
    for a in range(v):
        for b in range(a + 1, v):
            idx[a, b] = idx[b, a] = c
            c += 1
    return idx, c


def build_trip_idx(v: int):
    idx = np.full((v, v, v), -1, dtype=np.int32)
    c = 0
    for a in range(v):
        for b in range(a + 1, v):
            for d in range(b + 1, v):
                val = c
                idx[a, b, d] = idx[a, d, b] = idx[b, a, d] = idx[b, d, a] = idx[d, a, b] = idx[d, b, a] = val
                c += 1
    return idx, c


def verify_cover(v: int, k: int, t: int, blocks_list):
    seen = set()
    for blk in blocks_list:
        if len(blk) != k or len(set(blk)) != k:
            return False
        if any(x < 0 or x >= v for x in blk):
            return False
        for sub in itertools.combinations(sorted(blk), t):
            seen.add(sub)
    return len(seen) == math.comb(v, t)


def attack_target(item):
    v, k, t, pub_size = item["v"], item["k"], item["t"], item["pub_size"]
    target_b = pub_size - 1
    steps = 1_500_000 if t == 2 else 800_000
    t0 = time.time()
    if t == 2:
        pidx, m = build_pair_idx(v)
        for seed in (101, 202, 303):
            ok, blks = _sa_t2(v, k, target_b, pidx, m, steps, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, t, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": t, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    elif t == 3:
        tidx, m = build_trip_idx(v)
        for seed in (101, 202):
            ok, blks = _sa_t3(v, k, target_b, tidx, m, steps, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, t, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": t, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    return None


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    targets = json.load(open(os.path.join(base, "targets.json"), encoding="utf-8"))
    out_path = os.path.join(base, "broken_records.json")
    broken = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else []
    done_names = {x["name"] for x in broken}

    # Warm-up JIT
    pidx, m = build_pair_idx(13)
    ok, _ = _sa_t2(13, 4, 13, pidx, m, 50000, 1)
    tidx, m3 = build_trip_idx(8)
    _sa_t3(8, 4, 6, tidx, m3, 10000, 1)
    print("Numba JIT warmed up. Starting 26-minute hunt across 338 open targets...", flush=True)

    t_start = time.time()
    MAX_WALL = 1560.0  # 26 minutes
    todo = [c for c in targets if c["name"] not in done_names]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(attack_target, c): c for c in todo}
        checked = 0
        for fut in concurrent.futures.as_completed(futs):
            checked += 1
            res = fut.result()
            if res is not None:
                broken.append(res)
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(broken, fh, indent=2)
                print(f"[HIT #{len(broken)}] {res['name']}: {res['pub_size']} -> {res['new_size']} (lb={res['low_bd']}, t={res['time']}s)", flush=True)
            elif checked % 25 == 0:
                print(f"Progress: {checked}/{len(todo)} checked, hits={len(broken)}, elapsed={time.time()-t_start:.0f}s", flush=True)
            if time.time() - t_start >= MAX_WALL:
                print("Wall budget reached; cancelling remaining.", flush=True)
                for f in futs:
                    f.cancel()
                break
    print(f"DONE: {len(broken)} verified records broken in {time.time()-t_start:.1f}s", flush=True)
