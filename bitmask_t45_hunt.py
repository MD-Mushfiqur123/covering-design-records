"""Ultra-fast uint64-bitmask Guided Simulated Annealing in Numba (nogil=True)
for ANY t (especially t = 4, 5, 6, 7, 8) La Jolla Covering Designs with v <= 64.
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
def _bitmask_sa(v: int, k: int, b: int, sub_masks: np.ndarray, m: int, max_steps: int, seed: int):
    np.random.seed(seed)
    blk_masks = np.zeros(b, dtype=np.uint64)
    blocks = np.zeros((b, k), dtype=np.int32)
    in_blk = np.zeros((b, v), dtype=np.int8)
    cov = np.zeros(m, dtype=np.int32)

    for bi in range(b):
        perm = np.random.permutation(v)
        msk = np.uint64(0)
        for j in range(k):
            el = perm[j]
            blocks[bi, j] = el
            in_blk[bi, el] = 1
            msk |= (np.uint64(1) << np.uint64(el))
        blk_masks[bi] = msk
        for s in range(m):
            sm = sub_masks[s]
            if (msk & sm) == sm:
                cov[s] += 1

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
        if step % 256 == 0:
            temp = temp_start * math.exp(log_ratio * (step / max_steps))

        # Guided move: pick random uncovered subset, find block with high overlap
        if np.random.random() < 0.85:
            ui = unc_list[np.random.randint(0, unc_cnt)]
            sm = sub_masks[ui]
            best_bi = np.random.randint(0, b)
            best_missing = 99
            for _ in range(min(b, 12)):
                cand = np.random.randint(0, b)
                diff = sm & (~blk_masks[cand])
                if diff != 0:
                    # count bits in diff (t <= 8)
                    cnt = 0
                    tmp = diff
                    while tmp != 0:
                        tmp &= (tmp - np.uint64(1))
                        cnt += 1
                    if cnt < best_missing:
                        best_missing = cnt
                        best_bi = cand
                        if cnt == 1:
                            break
            bi = best_bi
            diff = sm & (~blk_masks[bi])
            if diff == 0:
                continue
            # pick a missing bit from diff
            new_el = 0
            while ((diff >> np.uint64(new_el)) & np.uint64(1)) == 0:
                new_el += 1
            # pick an element in block bi that is NOT in sm
            pos = np.random.randint(0, k)
            old_el = blocks[bi, pos]
            if ((sm >> np.uint64(old_el)) & np.uint64(1)) != 0:
                for _ in range(6):
                    pos = np.random.randint(0, k)
                    old_el = blocks[bi, pos]
                    if ((sm >> np.uint64(old_el)) & np.uint64(1)) == 0:
                        break
        else:
            bi = np.random.randint(0, b)
            pos = np.random.randint(0, k)
            old_el = blocks[bi, pos]
            new_el = np.random.randint(0, v)
            while in_blk[bi, new_el] != 0:
                new_el = np.random.randint(0, v)

        bit_old = np.uint64(1) << np.uint64(old_el)
        bit_new = np.uint64(1) << np.uint64(new_el)
        old_msk = blk_masks[bi]
        new_msk = (old_msk & (~bit_old)) | bit_new

        # Compute delta over subsets touched by old_el or new_el
        delta = 0
        for s in range(m):
            sm = sub_masks[s]
            has_old = (sm & bit_old) != 0
            has_new = (sm & bit_new) != 0
            if has_old == has_new:
                continue
            if has_old and (old_msk & sm) == sm:
                if cov[s] == 1:
                    delta += 1
            elif has_new and (new_msk & sm) == sm:
                if cov[s] == 0:
                    delta -= 1

        if delta <= 0 or np.random.random() < math.exp(-delta / temp):
            for s in range(m):
                sm = sub_masks[s]
                has_old = (sm & bit_old) != 0
                has_new = (sm & bit_new) != 0
                if has_old == has_new:
                    continue
                if has_old and (old_msk & sm) == sm:
                    cov[s] -= 1
                    if cov[s] == 0:
                        unc_pos[s] = unc_cnt
                        unc_list[unc_cnt] = s
                        unc_cnt += 1
                elif has_new and (new_msk & sm) == sm:
                    if cov[s] == 0:
                        p_rem = unc_pos[s]
                        last_el = unc_list[unc_cnt - 1]
                        unc_list[p_rem] = last_el
                        unc_pos[last_el] = p_rem
                        unc_cnt -= 1
                        unc_pos[s] = -1
                    cov[s] += 1

            blk_masks[bi] = new_msk
            in_blk[bi, old_el] = 0
            in_blk[bi, new_el] = 1
            blocks[bi, pos] = new_el
            if unc_cnt == 0:
                return True, blocks

    return False, blocks


def make_sub_masks(v: int, t: int):
    subs = list(itertools.combinations(range(v), t))
    arr = np.zeros(len(subs), dtype=np.uint64)
    for i, sub in enumerate(subs):
        m = 0
        for x in sub:
            m |= (1 << x)
        arr[i] = m
    return arr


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
    sub_masks = make_sub_masks(v, t)
    m = len(sub_masks)
    steps = max(20_000, min(250_000, 150_000_000 // max(m, 1)))
    t0 = time.time()
    for seed in (101, 202, 303):
        ok, blks = _bitmask_sa(v, k, target_b, sub_masks, m, steps, seed)
        if ok:
            bl = [sorted(int(x) for x in row) for row in blks]
            if verify_cover(v, k, t, bl):
                return {"name": item["name"], "v": v, "k": k, "t": t, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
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
        if sz > lb and t >= 4 and v <= 50 and sz <= 80:
            n_sub = math.comb(v, t)
            if n_sub <= 35000:
                cands.append({"name": name, "v": v, "k": k, "t": t, "pub_size": sz, "low_bd": lb, "gap": sz - lb, "n_sub": n_sub})
    cands.sort(key=lambda x: (x["pub_size"], x["n_sub"]))

    # Warm-up JIT
    sm = make_sub_masks(8, 4)
    _bitmask_sa(8, 5, 6, sm, len(sm), 5000, 1)

    out_path = os.path.join(base, "broken_records.json")
    broken = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else []
    done = {x["name"] for x in broken}
    todo = [x for x in cands if x["name"] not in done]
    print(f"Bitmask t>=4 Hunt ready: {len(todo)} targets (already broken: {len(broken)}).", flush=True)

    t0 = time.time()
    MAX_WALL = 720.0  # 12 minutes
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
