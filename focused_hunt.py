"""Focused multi-seed hunt on the exact regime where C(82,19,2) and C(32,19,3) broke:
k >= 12, pub_size <= 40, t in (2, 3).
"""
import concurrent.futures
import json
import os
import time
from guided_mega_hunt import _guided_sa_t2, _guided_sa_t3, build_pair_tables, build_trip_tables, verify_cover


def attack_focused(item):
    v, k, t, pub_size = item["v"], item["k"], item["t"], item["pub_size"]
    target_b = pub_size - 1
    t0 = time.time()
    if t == 2:
        pidx, pa, pb, m = build_pair_tables(v)
        for seed in range(1001, 1017):
            ok, blks = _guided_sa_t2(v, k, target_b, pidx, pa, pb, m, 6_000_000, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, 2, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": 2, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    elif t == 3:
        tidx, ta, tb, tc, m = build_trip_tables(v)
        for seed in range(1001, 1009):
            ok, blks = _guided_sa_t3(v, k, target_b, tidx, ta, tb, tc, m, 3_000_000, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, 3, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": 3, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    return None


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    todo = json.load(open(os.path.join(base, "focused_targets.json"), encoding="utf-8"))
    out_path = os.path.join(base, "broken_records.json")
    broken = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else []

    pidx, pa, pb, m2 = build_pair_tables(13)
    _guided_sa_t2(13, 4, 13, pidx, pa, pb, m2, 10000, 1)
    tidx, ta, tb, tc, m3 = build_trip_tables(8)
    _guided_sa_t3(8, 4, 6, tidx, ta, tb, tc, m3, 10000, 1)
    print(f"Focused 16-seed Hunt ready: {len(todo)} targets (already broken: {len(broken)}).", flush=True)

    t0 = time.time()
    MAX_WALL = 480.0  # 8 minutes
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(attack_focused, c): c for c in todo}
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
