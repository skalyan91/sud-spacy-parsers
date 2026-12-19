#!/usr/bin/env python3
"""Parse aligned Legge chapters with en_sud_ewt, extract clause-linking signals,
pair them (order-heuristic) against the lzh candidates, and emit the review CSV."""
import json, csv, pathlib
import spacy

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLD = ROOT / "gold"
candidates = json.loads((GOLD / "lzh_analects_candidates_raw.json").read_text(encoding="utf-8"))

nlp = spacy.load("en_sud_ewt")

CLAUSE_DEPRELS = {"parataxis", "mod", "conj:coord"}
CLAUSE_POS = {"VERB", "AUX", "SCONJ"}

def english_clause_signals(text):
    doc = nlp(text)
    sigs = []
    for sent in doc.sents:
        for tok in sent:
            if tok.head == tok:
                continue
            if tok.dep_ in CLAUSE_DEPRELS and (tok.pos_ in CLAUSE_POS or tok.head.pos_ in CLAUSE_POS):
                sigs.append({
                    "sent": sent.text.strip(),
                    "dep_form": tok.text, "dep_pos": tok.pos_,
                    "head_form": tok.head.text, "head_pos": tok.head.pos_,
                    "deprel": tok.dep_,
                })
    return sigs

rows = []
for group in candidates:
    book, chap = group["book"], group["chapter"]
    legge_text = group["legge_text"]
    lzh_cands = group["candidates"]
    eng_sigs = english_clause_signals(legge_text)
    n_lzh, n_eng = len(lzh_cands), len(eng_sigs)
    for i, cand in enumerate(lzh_cands):
        if n_lzh == 1 and n_eng >= 1:
            # single lzh candidate: show up to 3 English signals, 'mod' (subordination) first --
            # with few signals in a short chapter, the evidence is legible even without forcing 1:1.
            eng_sigs_sorted = sorted(eng_sigs, key=lambda s: 0 if s["deprel"] == "mod" else 1)
            paired = eng_sigs_sorted[:3]
            confidence_tier = f"1lzh_{n_eng}eng"
        elif n_lzh == n_eng and n_lzh > 1:
            paired = [eng_sigs[i]] if i < len(eng_sigs) else []
            confidence_tier = f"order_paired_{n_lzh}v{n_eng}"
        else:
            paired = eng_sigs[:2] if eng_sigs else []
            confidence_tier = f"coarse_{n_lzh}lzh_{n_eng}eng"
        proj = "; ".join(
            f"{p['dep_form']}({p['dep_pos']}) --{p['deprel']}--> {p['head_form']}({p['head_pos']}) [{p['sent']}]"
            for p in paired
        ) if paired else "(no English clause-linking signal found in chapter)"
        rows.append({
            "sent_id": cand["sent_id"],
            "book_chapter": f"{book}.{chap}",
            "lzh_deprel": cand["deprel"],
            "lzh_head_clause": cand["head_clause"],
            "lzh_dep_clause": cand["dep_clause"],
            "legge_chapter_english": legge_text,
            "projected_english_signal": proj,
            "alignment_confidence": confidence_tier,
            "n_lzh_candidates_in_chapter": n_lzh,
            "n_eng_signals_in_chapter": n_eng,
            "user_judgement": "",
        })

print(f"total rows: {len(rows)}")
from collections import Counter
deprel_dist = Counter(r["lzh_deprel"] for r in rows)
print("lzh deprel distribution:", dict(deprel_dist))
n_eng_tiers = Counter(r["n_eng_signals_in_chapter"] if r["n_lzh_candidates_in_chapter"] == 1 else None for r in rows)
print("n_eng_signals histogram (n_lzh==1 rows only):", dict(sorted((k,v) for k,v in n_eng_tiers.items() if k is not None)))

# Rank by tightness of alignment: single-lzh-candidate chapters first, ascending English-signal
# count (fewer signals = less noise in what "the" English clause-link even is), then fall back
# to order-paired multi-candidate chapters, then coarse many-vs-many chapters last.
def rank_key(r):
    n_lzh, n_eng = r["n_lzh_candidates_in_chapter"], r["n_eng_signals_in_chapter"]
    if n_lzh == 1:
        return (0, n_eng)
    if n_lzh == n_eng:
        return (1, n_lzh)
    return (2, abs(n_lzh - n_eng))

ranked = sorted(rows, key=rank_key)

TARGET = 70
parataxis_ranked = [r for r in ranked if r["lzh_deprel"] == "parataxis"]
mod_ranked = [r for r in ranked if r["lzh_deprel"] == "mod"]
sample = parataxis_ranked[:40] + mod_ranked[:30]
if len(sample) < TARGET:
    used_ids = {r["sent_id"] for r in sample}
    for r in ranked:
        if len(sample) >= TARGET:
            break
        if r["sent_id"] not in used_ids:
            sample.append(r)
            used_ids.add(r["sent_id"])
sample.sort(key=rank_key)
sample = sample[:80]

out_csv = GOLD / "lzh_analects_clause_pilot_review.csv"
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in sample:
        w.writerow(r)
print(f"wrote {out_csv}: {len(sample)} rows")

# also write the full unfiltered set for reference
out_full = GOLD / "lzh_analects_clause_pilot_full.csv"
with out_full.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(f"wrote {out_full}: {len(rows)} rows (full, unfiltered)")
