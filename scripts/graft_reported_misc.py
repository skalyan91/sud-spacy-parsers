#!/usr/bin/env python3
"""Copy the `Reported=` MISC key from the reported hybrid file onto a later corpus generation.

The vnrulings7 `.agreefix` files descend from the PLAIN `.udep_resolved` files, which carry Subject and Shared but not the bootstrapped
`Reported=Yes` gold; the hybrid (`assets/…reported.udep_resolved.conllu`) has it. The two agree on columns 1-2 per sentence, so the key is
grafted by (sent_id, token id) and the script REFUSES unless every sentence id and form matches.

    graft_reported_misc.py REPORTED.conllu TARGET.conllu OUT.conllu
"""
import re
import sys


def read(p):
    sents, cur = {}, []
    for line in open(p, encoding="utf8"):
        line = line.rstrip("\n")
        if not line:
            if cur:
                sents[next(l for l in cur if l.startswith("# sent_id")).split("=", 1)[1].strip()] = cur
            cur = []
        else:
            cur.append(line)
    if cur:
        sents[next(l for l in cur if l.startswith("# sent_id")).split("=", 1)[1].strip()] = cur
    return sents


rep, tgt = read(sys.argv[1]), read(sys.argv[2])
if list(rep) != list(tgt):
    sys.exit("sentence ids differ between the two files")
n = 0
with open(sys.argv[3], "w", encoding="utf8") as out:
    for sid, lines in tgt.items():
        rl = [l.split("\t") for l in rep[sid] if not l.startswith("#")]
        i = 0
        for line in lines:
            if line.startswith("#"):
                out.write(line + "\n")
                continue
            f, r = line.split("\t"), rl[i]
            i += 1
            if f[0] != r[0] or f[1] != r[1]:
                sys.exit(f"{sid}: token {f[0]} {f[1]!r} vs {r[0]} {r[1]!r}")
            m = re.search(r"Reported=[^|]+", r[9])
            if m and "Reported=" not in f[9]:
                f[9] = m.group(0) if f[9] == "_" else f[9] + "|" + m.group(0)
                n += 1
            out.write("\t".join(f) + "\n")
        out.write("\n")
print(f"{sys.argv[3]}: {n} Reported keys grafted")
