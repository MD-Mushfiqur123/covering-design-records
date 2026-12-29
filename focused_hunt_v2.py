"""Resumable focused hunt across remaining k >= 12, pub_size <= 40 La Jolla targets."""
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
        for seed in range(2001, 2017):
            ok, blks = _guided_sa_t2(v, k, target_b, pidx, pa, pb, m, 6_000_000, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, 2, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": 2, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    elif t == 3:
        tidx, ta, tb, tc, m = build_trip_tables(v)
        for seed in range(2001, 2009):
            ok, blks = _guided_sa_t3(v, k, target_b, tidx, ta, tb, tc, m, 3_000_000, seed)
            if ok:
                bl = [sorted(int(x) for x in row) for row in blks]
                if verify_cover(v, k, 3, bl):
                    return {"name": item["name"], "v": v, "k": k, "t": 3, "pub_size": pub_size, "new_size": target_b, "low_bd": item["low_bd"], "seed": seed, "time": round(time.time() - t0, 2), "blocks": bl}
    return None


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    all_targets = json.load(open(os.path.join(base, "focused_targets.json"), encoding="utf-8"))
    out_path = os.path.join(base, "broken_records.json")
    chk_path = os.path.join(base, "checked_focused.json")
    broken = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else []
    checked_set = set(json.load(open(chk_path, encoding="utf-8"))) if os.path.exists(chk_path) else set()
    # Skip the first 190 targets already checked in task-11075 if checked_focused.json is empty
    if not checked_set:
        checked_set = {x["name"] for x in all_targets[:190]}
    done_broken = {x["name"] for x in broken}
    todo = [x for x in all_targets if x["name"] not in checked_set and x["name"] not in done_broken]

    pidx, pa, pb, m2 = build_pair_tables(13)
    _guided_sa_t2(13, 4, 13, pidx, pa, pb, m2, 10000, 1)
    tidx, ta, tb, tc, m3 = build_trip_tables(8)
    _guided_sa_t3(8, 4, 6, tidx, ta, tb, tc, m3, 10000, 1)
    print(f"Resumable Focused Hunt v2 ready: {len(todo)} remaining targets (broken={len(broken)}).", flush=True)

    t0 = time.time()
    MAX_WALL = 900.0  # 15 minutes
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(attack_focused, c): c for c in todo}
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
