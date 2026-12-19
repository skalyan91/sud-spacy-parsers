#!/usr/bin/env python3
"""Analects (KR1h0004) translation-alignment pilot: extract juxtaposed clause-pair
candidates from the lzh gold SUD trees, align by Book.Chapter to Legge's PD English
translation, parse the English with en_sud_ewt, and emit a reviewable CSV for hand-check.
Research/candidate-generation only -- no gold labels are asserted.
"""
import re, json, pathlib, sys
sys.path.insert(0, ".")

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLD = ROOT / "gold"

SENT_ID_RE = re.compile(r"^KR1h0004_(\d+)_par(\d+)_(\d+)-(\d+)(?:#(\d+))?$")

def read_conllu_analects(path):
    """Yield (sent_id, book, chapter, range_start, sub_idx, rows) for KR1h0004 sentences,
    excluding _title. rows: list of [id, form, lemma, upos, xpos, feats, head, deprel, deps, misc]."""
    cur_id, cur_rows = None, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("# sent_id"):
                cur_id = line.split("=", 1)[1].strip()
            elif not line.strip():
                if cur_id and cur_id.startswith("KR1h0004") and "_title" not in cur_id:
                    m = SENT_ID_RE.match(cur_id)
                    if m:
                        book, chap, rstart, _rend, sub = m.groups()
                        yield (cur_id, int(book), int(chap), int(rstart), int(sub) if sub else 0, cur_rows)
                cur_id, cur_rows = None, []
            elif not line.startswith("#"):
                f_ = line.split("\t")
                if "-" in f_[0] or "." in f_[0]:
                    continue
                cur_rows.append(f_)
    if cur_id and cur_id.startswith("KR1h0004") and "_title" not in cur_id:
        m = SENT_ID_RE.match(cur_id)
        if m:
            book, chap, rstart, _rend, sub = m.groups()
            yield (cur_id, int(book), int(chap), int(rstart), int(sub) if sub else 0, cur_rows)

def clause_span(rows, root_id):
    """All token ids in the subtree rooted at root_id (contiguous verb-clause span heuristic:
    root token + its direct/indirect dependents), returned as surface text in original order."""
    by_id = {r[0]: r for r in rows}
    children = {}
    for r in rows:
        children.setdefault(r[6], []).append(r[0])
    span = set()
    stack = [root_id]
    while stack:
        t = stack.pop()
        if t in span:
            continue
        span.add(t)
        stack.extend(children.get(t, []))
    ids_sorted = sorted(span, key=lambda x: int(x))
    return "".join(by_id[i][1] for i in ids_sorted)

def find_parataxis_candidates(sent_id, rows):
    """Within one gold sentence, find dependent-clause roots attached to a head clause
    root via a deprel that SUD leaves underspecified for subordination (parataxis, mod).
    Returns list of dicts."""
    by_id = {r[0]: r for r in rows}
    out = []
    for r in rows:
        tid, form, up, head, deprel = r[0], r[1], r[3], r[6], r[7]
        if head == "0" or head not in by_id:
            continue
        head_up = by_id[head][3]
        if up in ("VERB", "ADJ") and head_up in ("VERB", "ADJ") and deprel in ("parataxis", "mod"):
            head_text = clause_span(rows, head)
            dep_text = clause_span(rows, tid)
            out.append({
                "sent_id": sent_id,
                "deprel": deprel,
                "head_form": by_id[head][1],
                "dep_form": form,
                "head_clause": head_text,
                "dep_clause": dep_text,
            })
    return out

def main():
    splits = ["train", "dev", "test"]
    suffix = "relabeled_ext.udep_ruled.punct.rulemerged.adjfix"
    all_sents = []  # (sent_id, book, chap, rstart, sub, rows)
    for split in splits:
        p = ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto" / f"lzh_kyoto-sud-{split}.{suffix}.conllu"
        if not p.exists():
            print(f"WARNING: missing {p}", file=sys.stderr)
            continue
        all_sents.extend(read_conllu_analects(p))
    print(f"Analects sentences (train+dev+test, non-title): {len(all_sents)}")

    # Group by (book, chapter) in original order
    groups = {}
    for sid, book, chap, rstart, sub, rows in all_sents:
        groups.setdefault((book, chap), []).append((rstart, sub, sid, rows))
    for k in groups:
        groups[k].sort(key=lambda x: (x[0], x[1]))

    print(f"distinct (book,chapter) groups: {len(groups)}")

    legge = json.loads((GOLD / "lzh_analects_legge_by_book_chapter.json").read_text(encoding="utf-8"))

    aligned = 0
    unaligned_groups = []
    candidates = []  # per (book,chap): list of candidate dicts + legge text
    for (book, chap), items in sorted(groups.items()):
        legge_text = legge.get(str(book), {}).get(str(chap))
        if legge_text is None:
            unaligned_groups.append((book, chap))
            continue
        aligned += 1
        group_candidates = []
        for rstart, sub, sid, rows in items:
            group_candidates.extend(find_parataxis_candidates(sid, rows))
        if group_candidates:
            candidates.append({
                "book": book, "chapter": chap,
                "legge_text": legge_text,
                "candidates": group_candidates,
            })

    print(f"(book,chapter) groups aligned to Legge: {aligned} / {len(groups)}")
    if unaligned_groups:
        print(f"unaligned groups (first 10): {unaligned_groups[:10]}")

    n_cand_total = sum(len(c["candidates"]) for c in candidates)
    from collections import Counter
    deprel_dist = Counter()
    for c in candidates:
        for cand in c["candidates"]:
            deprel_dist[cand["deprel"]] += 1
    print(f"total candidate juxtaposed/light-linked clause pairs (parataxis+mod, verb/adj-headed): {n_cand_total}")
    print(f"deprel distribution: {dict(deprel_dist)}")
    print(f"chapters with >=1 candidate: {len(candidates)}")

    (GOLD / "lzh_analects_candidates_raw.json").write_text(
        json.dumps(candidates, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote gold/lzh_analects_candidates_raw.json")

if __name__ == "__main__":
    main()
