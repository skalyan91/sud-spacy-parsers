#!/usr/bin/env python3
"""Live CONTEXTUAL SikuBERT embeddings for the Analects clause-pair candidates -- distinct from
`build_lzh_sikubert_vectors.py`'s TYPE-level table (one row per character, averaged over all its
occurrences in a large corpus). Here each sentence is encoded on its own and the hidden state at
the actual head-token and dep-token position is kept, so the vector reflects THIS occurrence's
context (quote-internal, list-internal, etc.) rather than a corpus-wide average -- exactly the
kind of information the symbolic features (v1-v4) cannot see.

Merges into gold/lzh_analects_clause_features_v4_full.json's records (same candidates, same order
within each sentence) and adds `head_vec_768` / `dep_vec_768` (lists of floats, the raw last-layer
hidden state, undimensioned -- PCA must be fit PER FOLD downstream, never on the full data, to
avoid leaking test information into the reduction)."""
import json
import pathlib
import re

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
SENT_ID_RE = re.compile(r"^KR1h0004_")
SUFFIX = "relabeled_ext.udep_ruled.punct.rulemerged.adjfix"
FINAL_PART = {"也", "矣", "焉", "乎", "哉", "與", "邪"}
NEG = {"不", "弗", "未", "毋", "勿", "非", "無", "莫"}


def subtree_ids(rows, root_id):
    children = {}
    for r in rows:
        children.setdefault(r[6], []).append(r[0])
    span, stack = set(), [root_id]
    while stack:
        t = stack.pop()
        if t in span:
            continue
        span.add(t)
        stack.extend(children.get(t, []))
    return sorted(span, key=lambda x: int(x))


def read_sentences():
    sents = []
    for split in ("train", "dev", "test"):
        path = ROOT / "assets_lzh/SUD_Classical_Chinese-Kyoto" / f"lzh_kyoto-sud-{split}.{SUFFIX}.conllu"
        cur_id, rows = None, []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("# sent_id"):
                    cur_id = line.split("=", 1)[1].strip()
                elif not line.strip():
                    if cur_id and SENT_ID_RE.match(cur_id) and "_title" not in cur_id:
                        sents.append((cur_id, rows))
                    cur_id, rows = None, []
                elif not line.startswith("#"):
                    f_ = line.split("\t")
                    if "-" in f_[0] or "." in f_[0]:
                        continue
                    rows.append(f_)
        if cur_id and SENT_ID_RE.match(cur_id) and "_title" not in cur_id:
            sents.append((cur_id, rows))
    return sents


def find_candidates(rows):
    by_id = {r[0]: r for r in rows}
    out = []
    for r in rows:
        tid, up, head, deprel = r[0], r[3], r[6], r[7]
        if head == "0" or head not in by_id:
            continue
        head_up = by_id[head][3]
        if up in ("VERB", "ADJ") and head_up in ("VERB", "ADJ") and deprel in ("parataxis", "mod"):
            out.append((tid, head, deprel))
    return out


def main():
    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    sents = read_sentences()
    print(f"{len(sents)} Analects sentences")

    records = []
    batch_sids, batch_rows, batch_cands = [], [], []
    BATCH = 32

    def flush():
        if not batch_sids:
            return
        chunks = [[r[1] for r in rows] for rows in batch_rows]        # per-sentence char lists
        enc = tk(chunks, is_split_into_words=True, return_tensors="pt",
                 padding=True, truncation=True, max_length=256)
        wids = [enc.word_ids(j) for j in range(len(chunks))]
        enc_d = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc_d).last_hidden_state.float().cpu().numpy()
        for j, (sid, rows, cands) in enumerate(zip(batch_sids, batch_rows, batch_cands)):
            by_id = {r[0]: r for r in rows}
            ids_sorted = sorted(by_id, key=lambda x: int(x))
            # word index (0-based position in `rows`) -> subword position in this padded sequence
            word_to_subpos = {}
            for pos, w in enumerate(wids[j]):
                if w is not None and w not in word_to_subpos:
                    word_to_subpos[w] = pos
            id_to_wordidx = {tid: i for i, tid in enumerate(ids_sorted)}
            for tid, head, deprel in cands:
                dep_pos = word_to_subpos.get(id_to_wordidx[tid])
                head_pos = word_to_subpos.get(id_to_wordidx[head])
                if dep_pos is None or head_pos is None:
                    continue
                records.append({
                    "sent_id": sid, "dep_tid": tid, "head_tid": head, "deprel": deprel,
                    "dep_vec_768": h[j, dep_pos].tolist(),
                    "head_vec_768": h[j, head_pos].tolist(),
                })
        batch_sids.clear(); batch_rows.clear(); batch_cands.clear()

    for sid, rows in sents:
        cands = find_candidates(rows)
        if not cands:
            continue
        batch_sids.append(sid); batch_rows.append(rows); batch_cands.append(cands)
        if len(batch_sids) >= BATCH:
            flush()
    flush()

    print(f"{len(records)} candidate contextual-vector records")
    out = ROOT / "gold" / "lzh_analects_sikubert_contextual.json"
    out.write_text(json.dumps(records), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
