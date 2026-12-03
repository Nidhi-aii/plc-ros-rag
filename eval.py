"""Retrieval evaluation: hit@k over your hand-written question set.
A HIT = within the top-k chunks, one comes from the expected source AND contains
at least one expected keyword. Keyword matching (not chunk IDs) lets you compare
different chunk sizes fairly.
Usage: python eval.py --chunk 500 --overlap 50"""
import argparse
import json
from common import search

KS = (1, 3, 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--set", default="eval_set.json")
    a = ap.parse_args()

    items = json.load(open(a.set))
    hits = {k: 0 for k in KS}
    misses = []
    for it in items:
        res = search(it["q"], k=max(KS), chunk=a.chunk, overlap=a.overlap)
        first_hit = None
        for rank, r in enumerate(res, start=1):
            if r["source"] == it["source"] and any(kw.lower() in r["text"].lower() for kw in it["keywords"]):
                first_hit = rank
                break
        for k in KS:
            if first_hit and first_hit <= k:
                hits[k] += 1
        if not first_hit:
            misses.append(it["q"])

    n = len(items)
    row = " | ".join(f"{hits[k]/n:.0%}" for k in KS)
    print(f"\n| chunk={a.chunk} overlap={a.overlap} | {row} |   (hit@1 | hit@3 | hit@5, n={n})")
    if misses:
        print("\nMissed questions (read these: why did retrieval fail?):")
        for m in misses:
            print(" -", m)


if __name__ == "__main__":
    main()
