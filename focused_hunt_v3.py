"""Resumable focused hunt v3: sweeps remaining k >= 12, pub_size <= 60, t in (2, 3) La Jolla targets."""
import concurrent.futures
import json
import math
import os
import re
import time
from guided_mega_hunt import _guided_sa_t2, _guided_sa_t3, build_pair_tables, build_trip_tables, verify_cover


def attack_v3(item):
    v, k, t, pub_size = item["v"], item["k"], item["t"], item["pub_size"]
    target_b = pub_size - 1
    t0 = time.time()
    if t == 2:
        pidx, pa, pb, m = build_pair_tables(v)
        for seed in range(3001, 3017):
            ok, blks = _guided_sa_t2(v, k, target_b, pidx, pa, pb, m, 6_000_000, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, 2, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": 2, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    elif t == 3:
        tidx, ta, tb, tc, m = build_trip_tables(v)
        for seed in range(3001, 3009):
            ok, blks = _guided_sa_t3(v, k, target_b, tidx, ta, tb, tc, m, 3_000_000, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, 3, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": 3, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    return None


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    d = json.load(open(os.path.join(base, "coverdata.json"), encoding="utf-8"))
    out_path = os.path.join(base, "broken_records.json")
    chk_path = os.path.join(base, "checked_focused.json")
    broken = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else []
    checked_set = set(json.load(open(chk_path, encoding="utf-8"))) if os.path.exists(chk_path) else set()
    done_broken = {x["name"] for x in broken}

    todo = []
    for name, info in d.items():
        m = re.match(r"^C\((\d+),(\d+),(\d+)\)$", name)
        if not m or name in checked_set or name in done_broken:
            continue
        v, k, t = map(int, m.groups())
        sz, lb = info.get("size", 0), info.get("low_bd", 0)
        if sz > lb and t in (2, 3) and k >= 12 and sz <= 60 and math.comb(v, t) <= 45000:
            todo.append({"name": name, "v": v, "k": k, "t": t, "pub_size": sz, "low_bd": lb, "gap": sz - lb})
    todo.sort(key=lambda x: (x["t"], x["pub_size"], -x["gap"]))

    pidx, pa, pb, m2 = build_pair_tables(13)
    _guided_sa_t2(13, 4, 13, pidx, pa, pb, m2, 10000, 1)
    tidx, ta, tb, tc, m3 = build_trip_tables(8)
    _guided_sa_t3(8, 4, 6, tidx, ta, tb, tc, m3, 10000, 1)
    print(f"Focused Hunt v3 ready: {len(todo)} remaining targets (broken={len(broken)}).", flush=True)

    t0 = time.time()
    MAX_WALL = 1800.0  # 30 minutes
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(attack_v3, c): c for c in todo}
        cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            item = futs[fut]
            cnt += 1
            checked_set.add(item["name"])
            res = fut.result()
            if res is not None:
                broken.append(res)
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump(broken, fh, indent=2)
                print(f"[HIT #{len(broken)}] {res['name']}: {res['pub_size']} -> {res['new_size']} (lb={res['low_bd']}, t={res['time']}s)", flush=True)
            if cnt % 20 == 0:
                with open(chk_path, "w", encoding="utf-8") as fh:
                    json.dump(sorted(checked_set), fh)
                print(f"Progress: {cnt}/{len(todo)} checked, hits={len(broken)}, elapsed={time.time()-t0:.0f}s", flush=True)
            if time.time() - t0 >= MAX_WALL:
                with open(chk_path, "w", encoding="utf-8") as fh:
                    json.dump(sorted(checked_set), fh)
                print("Wall budget reached.", flush=True)
                for f in futs:
                    f.cancel()
                break
    with open(chk_path, "w", encoding="utf-8") as fh:
        json.dump(sorted(checked_set), fh)
    print(f"DONE: {len(broken)} total verified records broken in {time.time()-t0:.1f}s", flush=True)
