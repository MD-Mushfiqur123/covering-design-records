"""Nurmela-Ostergard Uncovered-Guided Simulated Annealing in Numba (nogil=True)
for La Jolla Covering Designs C(v, k, 2) and C(v, k, 3) with large published gaps.
"""
import concurrent.futures
import itertools
import json
import math
import os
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

        # Guided move: 85% pick random uncovered pair (u, w), find a block containing u (or random), swap one element with w
        if np.random.random() < 0.85:
            ui = unc_list[np.random.randint(0, unc_cnt)]
            u = pair_a[ui]
            w = pair_b[ui]
            if np.random.random() < 0.5:
                u, w = w, u
            # pick a block containing u if possible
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


def build_pair_tables(v: int):
    idx = np.full((v, v), -1, dtype=np.int32)
    m = v * (v - 1) // 2
    pa = np.zeros(m, dtype=np.int32)
    pb = np.zeros(m, dtype=np.int32)
    c = 0
    for a in range(v):
        for b in range(a + 1, v):
            idx[a, b] = idx[b, a] = c
            pa[c] = a
            pb[c] = b
            c += 1
    return idx, pa, pb, m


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


def attack_t2(item):
    v, k, pub_size = item["v"], item["k"], item["pub_size"]
    target_b = pub_size - 1
    pidx, pa, pb, m = build_pair_tables(v)
    t0 = time.time()
    for seed in (11, 22, 33, 44, 55, 66):
        ok, blks = _guided_sa_t2(v, k, target_b, pidx, pa, pb, m, 3_000_000, seed)
        if ok:
            bl = [sorted(int(x) for x in row) for row in blks]
            if verify_cover(v, k, 2, bl):
                return {"name": item["name"], "v": v, "k": k, "t": 2, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    return None


if __name__ == "__main__":
    import re
    base = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(base, "coverdata.json"), encoding="utf-8"))
    t2 = []
    for name, info in d.items():
        m = re.match(r"^C\((\d+),(\d+),2\)$", name)
        if not m:
            continue
        v, k = map(int, m.groups())
        sz, lb = info.get("size", 0), info.get("low_bd", 0)
        if sz - lb >= 3 and v <= 100:
            t2.append({"name": name, "v": v, "k": k, "pub_size": sz, "low_bd": lb, "gap": sz - lb})
    t2.sort(key=lambda x: (-x["gap"], x["v"] * x["pub_size"]))

    # Warm-up JIT
    pidx, pa, pb, m = build_pair_tables(13)
    _guided_sa_t2(13, 4, 13, pidx, pa, pb, m, 50000, 1)
    print(f"Guided Numba JIT ready. Attacking {len(t2)} open t=2 targets (gap>=3)...", flush=True)

    out_path = os.path.join(base, "broken_records.json")
    broken = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else []
    done = {x["name"] for x in broken}
    todo = [x for x in t2 if x["name"] not in done]

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(attack_t2, c): c for c in todo}
        checked = 0
        for fut in concurrent.futures.as_completed(futs):
            checked += 1
            res = fut.result()
            if res is not None:
                broken.append(res)
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(broken, fh, indent=2)
                print(f"[HIT #{len(broken)}] {res['name']}: {res['pub_size']} -> {res['new_size']} (lb={res['low_bd']}, t={res['time']}s)", flush=True)
            elif checked % 20 == 0:
                print(f"Progress: {checked}/{len(todo)} checked, hits={len(broken)}, elapsed={time.time()-t0:.0f}s", flush=True)
            if time.time() - t0 >= 1200.0:
                for f in futs:
                    f.cancel()
                break
    print(f"DONE: {len(broken)} verified hits in {time.time()-t0:.1f}s", flush=True)
