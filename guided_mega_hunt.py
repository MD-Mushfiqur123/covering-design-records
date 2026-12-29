"""Mega Uncovered-Guided Numba SA hunt across 1,061 open La Jolla Covering Designs (t=2, 3, 4).
Prioritizes high-yield small-b, large-k cells first, then sweeps remaining open cells.
"""
import concurrent.futures
import itertools
import json
import math
import os
import re
import time
import numpy as np
from numba import njit


@njit(nogil=True)
def _guided_sa_t2(v: int, k: int, b: int, pair_idx: np.ndarray, pair_a: np.ndarray, pair_b: np.ndarray, m: int, max_steps: int, seed: int):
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
                cov[pair_idx[a, c]] += 1

    unc_list = np.zeros(m, dtype=np.int32)
    unc_pos = np.full(m, -1, dtype=np.int32)
    unc_cnt = 0
    for i in range(m):
        if cov[i] == 0:
            unc_pos[i] = unc_cnt
            unc_list[unc_cnt] = i
            unc_cnt += 1
    if unc_cnt == 0:
        return True, blocks

    temp_start = 1.2
    temp_end = 0.03
    log_ratio = math.log(temp_end / temp_start)
    temp = temp_start

    for step in range(1, max_steps + 1):
        if step % 1024 == 0:
            temp = temp_start * math.exp(log_ratio * (step / max_steps))

        if np.random.random() < 0.85:
            ui = unc_list[np.random.randint(0, unc_cnt)]
            u = pair_a[ui]
            w = pair_b[ui]
            if np.random.random() < 0.5:
                u, w = w, u
            bi = np.random.randint(0, b)
            for _ in range(8):
                cand = np.random.randint(0, b)
                if in_blk[cand, u] != 0 and in_blk[cand, w] == 0:
                    bi = cand
                    break
            if in_blk[bi, w] != 0:
                continue
            pos = np.random.randint(0, k)
            old_el = blocks[bi, pos]
            if old_el == u and in_blk[bi, u] != 0:
                pos = (pos + 1) % k
                old_el = blocks[bi, pos]
            new_el = w
        else:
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
                idx_rem = pair_idx[old_el, other]
                cov[idx_rem] -= 1
                if cov[idx_rem] == 0:
                    unc_pos[idx_rem] = unc_cnt
                    unc_list[unc_cnt] = idx_rem
                    unc_cnt += 1

                idx_add = pair_idx[new_el, other]
                if cov[idx_add] == 0:
                    p_rem = unc_pos[idx_add]
                    last_el = unc_list[unc_cnt - 1]
                    unc_list[p_rem] = last_el
                    unc_pos[last_el] = p_rem
                    unc_cnt -= 1
                    unc_pos[idx_add] = -1
                cov[idx_add] += 1

            in_blk[bi, old_el] = 0
            in_blk[bi, new_el] = 1
            blocks[bi, pos] = new_el
            if unc_cnt == 0:
                return True, blocks

    return False, blocks


@njit(nogil=True)
def _guided_sa_t3(v: int, k: int, b: int, trip_idx: np.ndarray, ta: np.ndarray, tb: np.ndarray, tc: np.ndarray, m: int, max_steps: int, seed: int):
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

    unc_list = np.zeros(m, dtype=np.int32)
    unc_pos = np.full(m, -1, dtype=np.int32)
    unc_cnt = 0
    for i in range(m):
        if cov[i] == 0:
            unc_pos[i] = unc_cnt
            unc_list[unc_cnt] = i
            unc_cnt += 1
    if unc_cnt == 0:
        return True, blocks

    temp_start = 1.5
    temp_end = 0.03
    log_ratio = math.log(temp_end / temp_start)
    temp = temp_start

    for step in range(1, max_steps + 1):
        if step % 1024 == 0:
            temp = temp_start * math.exp(log_ratio * (step / max_steps))

        if np.random.random() < 0.85:
            ui = unc_list[np.random.randint(0, unc_cnt)]
            x0, x1, x2 = ta[ui], tb[ui], tc[ui]
            pick = np.random.randint(0, 3)
            if pick == 1:
                x0, x2 = x2, x0
            elif pick == 2:
                x1, x2 = x2, x1
            # find block containing x0 and x1 (or x0) without x2
            bi = np.random.randint(0, b)
            for _ in range(10):
                cand = np.random.randint(0, b)
                if in_blk[cand, x0] != 0 and in_blk[cand, x1] != 0 and in_blk[cand, x2] == 0:
                    bi = cand
                    break
            if in_blk[bi, x2] != 0:
                continue
            pos = np.random.randint(0, k)
            old_el = blocks[bi, pos]
            if old_el == x0 or old_el == x1:
                for _ in range(3):
                    pos = np.random.randint(0, k)
                    old_el = blocks[bi, pos]
                    if old_el != x0 and old_el != x1:
                        break
            new_el = x2
        else:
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
                    idx_rem = trip_idx[old_el, x, y]
                    cov[idx_rem] -= 1
                    if cov[idx_rem] == 0:
                        unc_pos[idx_rem] = unc_cnt
                        unc_list[unc_cnt] = idx_rem
                        unc_cnt += 1

                    idx_add = trip_idx[new_el, x, y]
                    if cov[idx_add] == 0:
                        p_rem = unc_pos[idx_add]
                        last_el = unc_list[unc_cnt - 1]
                        unc_list[p_rem] = last_el
                        unc_pos[last_el] = p_rem
                        unc_cnt -= 1
                        unc_pos[idx_add] = -1
                    cov[idx_add] += 1

            in_blk[bi, old_el] = 0
            in_blk[bi, new_el] = 1
            blocks[bi, pos] = new_el
            if unc_cnt == 0:
                return True, blocks

    return False, blocks


def build_pair_tables(v: int):
    idx = np.full((v, v), -1, dtype=np.int32)
    m = v * (v - 1) // 2
    pa = np.zeros(m, dtype=np.int32)
    pb = np.zeros(m, dtype=np.int32)
    c = 0
    for a in range(v):
        for b in range(a + 1, v):
            idx[a, b] = idx[b, a] = c
            pa[c] = a; pb[c] = b; c += 1
    return idx, pa, pb, m


def build_trip_tables(v: int):
    idx = np.full((v, v, v), -1, dtype=np.int32)
    m = v * (v - 1) * (v - 2) // 6
    ta = np.zeros(m, dtype=np.int32)
    tb = np.zeros(m, dtype=np.int32)
    tc = np.zeros(m, dtype=np.int32)
    c = 0
    for a in range(v):
        for b in range(a + 1, v):
            for d in range(b + 1, v):
                idx[a, b, d] = idx[a, d, b] = idx[b, a, d] = idx[b, d, a] = idx[d, a, b] = idx[d, b, a] = c
                ta[c] = a; tb[c] = b; tc[c] = d; c += 1
    return idx, ta, tb, tc, m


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


def attack(item):
    v, k, t, pub_size = item["v"], item["k"], item["t"], item["pub_size"]
    target_b = pub_size - 1
    t0 = time.time()
    if t == 2:
        pidx, pa, pb, m = build_pair_tables(v)
        for seed in (101, 202, 303, 404, 505, 606, 707, 808):
            ok, blks = _guided_sa_t2(v, k, target_b, pidx, pa, pb, m, 4_000_000, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, 2, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": 2, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    elif t == 3:
        tidx, ta, tb, tc, m = build_trip_tables(v)
        for seed in (101, 202, 303, 404):
            ok, blks = _guided_sa_t3(v, k, target_b, tidx, ta, tb, tc, m, 1_500_000, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, 3, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": 3, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    return None


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(base, "coverdata.json"), encoding="utf-8"))
    cands = []
    for name, info in d.items():
        m = re.match(r"^C\((\d+),(\d+),(\d+)\)$", name)
        if not m:
            continue
        v, k, t = map(int, m.groups())
        sz, lb = info.get("size", 0), info.get("low_bd", 0)
        if sz > lb and t in (2, 3) and v <= 100 and sz <= 60:
            if t == 2 or math.comb(v, 3) <= 25000:
                cands.append({"name": name, "v": v, "k": k, "t": t, "pub_size": sz, "low_bd": lb, "gap": sz - lb})

    # Prioritize small b, high k/v ratio, and large gap (where C(82,19,2) won!)
    cands.sort(key=lambda x: (x["t"], x["pub_size"], -x["gap"]))

    # Warm-up JIT
    pidx, pa, pb, m2 = build_pair_tables(13)
    _guided_sa_t2(13, 4, 13, pidx, pa, pb, m2, 50000, 1)
    tidx, ta, tb, tc, m3 = build_trip_tables(8)
    _guided_sa_t3(8, 4, 6, tidx, ta, tb, tc, m3, 10000, 1)

    out_path = os.path.join(base, "broken_records.json")
    broken = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else []
    done = {x["name"] for x in broken}
    todo = [x for x in cands if x["name"] not in done]
    print(f"Guided Mega Hunt ready: {len(todo)} targets (already broken: {len(broken)}).", flush=True)

    t0 = time.time()
    MAX_WALL = 1320.0  # 22 minutes
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(attack, c): c for c in todo}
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
                print(f"Progress: {checked}/{len(todo)} checked, hits={len(broken)}, elapsed={time.time()-t0:.0f}s", flush=True)
            if time.time() - t0 >= MAX_WALL:
                print("Wall budget reached.", flush=True)
                for f in futs:
                    f.cancel()
                break
    print(f"DONE: {len(broken)} total verified records broken in {time.time()-t0:.1f}s", flush=True)
