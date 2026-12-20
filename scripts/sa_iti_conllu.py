#!/usr/bin/env python
"""sa_iti.py applied to a CoNLL-U file, for the evaluators that read one.   sa_iti_conllu.py IN OUT
`Reported=Yes` marks the dependent of the verb of saying; where that was the first unit of the quotation it is now iti."""
import collections, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sa_iti  # noqa: E402

table, st = sa_iti.load_table(), collections.Counter()


def convert(block):
    sid = next((l.split("= ", 1)[1] for l in block if l.startswith("# sent_id")), "")
    at = [k for k, l in enumerate(block) if l[0] != "#" and l.split("\t")[0].isdigit()]
    f = [block[k].split("\t") for k in at]
    pos = {r[0]: i for i, r in enumerate(f)}
    H, L, done = sa_iti.raise_iti([r[2] for r in f], [i if r[6] == "0" else pos[r[6]] for i, r in enumerate(f)], [r[7] for r in f], table.get(sid))
    for i, top in done.items():
        m = f[top][9].split("|")
        if "Reported=Yes" in m:
            f[top][9] = "|".join(x for x in m if x != "Reported=Yes") or "_"
            if "Reported=Yes" not in f[i][9]:
                f[i][9] = "Reported=Yes" if f[i][9] == "_" else "|".join(sorted(f[i][9].split("|") + ["Reported=Yes"]))
            st["Reported moved to iti"] += 1
    for i, r in enumerate(f):
        r[6], r[7] = ("0" if H[i] == i else f[H[i]][0]), L[i]
        st["Reported"] += "Reported=Yes" in r[9]; st["  on iti"] += "Reported=Yes" in r[9] and r[2] == "iti"
    st["raised"] += len(done)
    for k, r in zip(at, f):
        block[k] = "\t".join(r)
    return block


out, cur = [], []
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.rstrip("\n")
    if line:
        cur.append(line)
    elif cur:
        out += convert(cur) + [""]; cur = []
if cur:
    out += convert(cur) + [""]
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out) + "\n")
print(sys.argv[2], dict(st))
