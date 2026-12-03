import json
import sys
from common import get_collection, search

chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 500
overlap = int(sys.argv[2]) if len(sys.argv) > 2 else 50

col = get_collection(chunk, overlap)
data = col.get(include=["documents", "metadatas"])
items = json.load(open("eval_set.json"))

for it in items:
    res = search(it["q"], k=5, chunk=chunk, overlap=overlap)
    hit = any(
        r["source"] == it["source"] and any(k.lower() in r["text"].lower() for k in it["keywords"])
        for r in res
    )
    if hit:
        continue
    pages = sorted({
        m["page"]
        for d, m in zip(data["documents"], data["metadatas"])
        if m["source"] == it["source"] and any(k.lower() in d.lower() for k in it["keywords"])
    })
    print("\nMISS:", it["q"])
    print("  keywords:", it["keywords"])
    if pages:
        print("  keyword IS in the index on pages:", pages[:10], "-> retrieval ranked other chunks higher")
    else:
        print("  keyword is NOT in any indexed chunk of", it["source"],
              "-> extraction/chunking problem, not a ranking problem")
    print("  top-5 retrieved:")
    for r in res:
        print(f"    {r['source']} p.{r['page']} (dist {r['distance']:.3f})")