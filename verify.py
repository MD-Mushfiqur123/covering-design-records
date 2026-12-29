"""Independent verifier for all broken La Jolla Covering Design records in broken_records.json."""
import itertools
import json
import math
import os


def verify_cover(v: int, k: int, t: int, blocks_list) -> bool:
    seen = set()
    for blk in blocks_list:
        if len(blk) != k or len(set(blk)) != k:
            return False
        if any(x < 0 or x >= v for x in blk):
            return False
        for sub in itertools.combinations(sorted(blk), t):
            seen.add(sub)
    return len(seen) == math.comb(v, t)


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    broken = json.load(open(os.path.join(base, "broken_records.json"), encoding="utf-8"))
    for rec in broken:
        ok = verify_cover(rec["v"], rec["k"], rec["t"], rec["blocks"])
        assert ok, f"FAILED {rec['name']}"
        assert len(rec["blocks"]) == rec["new_size"] < rec["pub_size"]
        print(f"PASS {rec['name']}: {rec['pub_size']} -> {rec['new_size']} (low_bd={rec['low_bd']}, {len(rec['blocks'])} blocks)")
    print(f"ALL {len(broken)}/{len(broken)} COVERING DESIGN RECORDS VERIFIED.")
