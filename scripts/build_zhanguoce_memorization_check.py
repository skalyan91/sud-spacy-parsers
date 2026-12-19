#!/usr/bin/env python3
"""Memorization check: does the v4-symbolic + SikuBERT-contextual result from the Analects
(KR1h0004) pilot hold up on 戰國策 (KR2e0003) -- a much less densely-memorized text than the
Analects (historical/rhetorical narrative, not one of the Four Books every literate reader in the
tradition has by heart)? If the SikuBERT gain shrinks substantially here, the Analects number was
likely inflated by SikuBERT having seen that exact canonical text during 四庫全書 pretraining.

Extracts the SAME candidate structure (VERB/ADJ head, VERB/ADJ dep, deprel in {parataxis,mod}) and
the SAME v4 symbolic features (dep_followed_by_ze, dep_ends_close_quote, dep_has_yi, plus the v1
set), gets live contextual SikuBERT embeddings the same way, and runs the identical RF + shuffled-
control comparison. Reuses no Analects-specific tuning (the per-dep_first_form rules are learned
fresh per CV fold, same as before, not copied from the Analects fit)."""
import json
import pathlib
import re
from collections import Counter, defaultdict

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK_ID = "KR2e0003"   # 戰國策
SENT_ID_RE = re.compile(rf"^{WORK_ID}")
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


def find_candidates_features(sid, rows):
    by_id = {r[0]: r for r in rows}
    ids_sorted = sorted(by_id, key=lambda x: int(x))
    pos_of = {tid: i for i, tid in enumerate(ids_sorted)}
    out = []
    for r in rows:
        tid, up, head, deprel = r[0], r[3], r[6], r[7]
        if head == "0" or head not in by_id:
            continue
        head_up = by_id[head][3]
        if up in ("VERB", "ADJ") and head_up in ("VERB", "ADJ") and deprel in ("parataxis", "mod"):
            span = subtree_ids(rows, tid)
            real = [i for i in span if by_id[i][3] != "PUNCT"]
            first = by_id[real[0]] if real else by_id[span[0]]
            last_id = span[-1]
            p = pos_of[last_id]
            nxt_id = ids_sorted[p + 1] if p + 1 < len(ids_sorted) else None
            nxt_form = by_id[nxt_id][1] if nxt_id else None
            direct_subj = any(by_id[i][6] == tid and by_id[i][7] in ("subj", "subj@pass") for i in span)
            has_neg = any(by_id[i][1] in NEG for i in span)
            has_coverb = any(by_id[i][3] == "ADP" for i in span)
            has_yi = "以" in "".join(by_id[i][1] for i in span) and first[1] != "以"
            head_span = subtree_ids(rows, head)
            head_direct_subj = any(by_id[i][6] == head and by_id[i][7] in ("subj", "subj@pass") for i in head_span)
            head_ends_final = by_id[head_span[-1]][1] in FINAL_PART if head_span else False
            out.append({
                "sent_id": sid, "dep_tid": tid, "head_tid": head, "deprel": deprel,
                "dep_first_upos": first[3], "dep_first_form": first[1],
                "dep_len": len(span), "dep_has_subj": direct_subj, "dep_has_neg": has_neg,
                "dep_has_coverb": has_coverb, "head_len": len(head_span),
                "head_has_subj": head_direct_subj, "head_ends_final_particle": head_ends_final,
                "head_dep_token_distance": abs(int(tid) - int(head)),
                "dep_followed_by_ze": nxt_form == "則",
                "dep_ends_close_quote": by_id[last_id][1] == "」",
                "dep_has_yi": has_yi,
            })
    return out


def main():
    sents = read_sentences()
    print(f"{len(sents)} {WORK_ID} sentences")

    features = []
    for sid, rows in sents:
        features.extend(find_candidates_features(sid, rows))
    print(f"{len(features)} candidates")
    print("deprel distribution:", Counter(c["deprel"] for c in features))

    tk = AutoTokenizer.from_pretrained("SIKU-BERT/sikubert")
    model = AutoModel.from_pretrained("SIKU-BERT/sikubert")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()

    by_sent = defaultdict(list)
    for f in features:
        by_sent[f["sent_id"]].append(f)
    rows_by_sent = {sid: rows for sid, rows in sents}

    ctx_vecs = {}   # (sent_id, dep_tid, head_tid) -> {"dep": vec, "head": vec}
    batch_sids, batch_rows = [], []
    BATCH = 32

    def flush():
        if not batch_sids:
            return
        chunks = [[r[1] for r in rows_by_sent[sid]] for sid in batch_sids]
        enc = tk(chunks, is_split_into_words=True, return_tensors="pt",
                 padding=True, truncation=True, max_length=256)
        wids = [enc.word_ids(j) for j in range(len(chunks))]
        enc_d = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc_d).last_hidden_state.float().cpu().numpy()
        for j, sid in enumerate(batch_sids):
            rows = rows_by_sent[sid]
            by_id = {r[0]: r for r in rows}
            ids_sorted = sorted(by_id, key=lambda x: int(x))
            word_to_subpos = {}
            for pos, w in enumerate(wids[j]):
                if w is not None and w not in word_to_subpos:
                    word_to_subpos[w] = pos
            id_to_wordidx = {tid: i for i, tid in enumerate(ids_sorted)}
            for cand in by_sent[sid]:
                dep_pos = word_to_subpos.get(id_to_wordidx[cand["dep_tid"]])
                head_pos = word_to_subpos.get(id_to_wordidx[cand["head_tid"]])
                if dep_pos is None or head_pos is None:
                    continue
                ctx_vecs[(sid, cand["dep_tid"], cand["head_tid"])] = {
                    "dep": h[j, dep_pos].tolist(), "head": h[j, head_pos].tolist()}
        batch_sids.clear(); batch_rows.clear()

    for sid in by_sent:
        batch_sids.append(sid); batch_rows.append(rows_by_sent[sid])
        if len(batch_sids) >= BATCH:
            flush()
    flush()
    print(f"{len(ctx_vecs)} contextual-vector records")

    for f in features:
        v = ctx_vecs.get((f["sent_id"], f["dep_tid"], f["head_tid"]))
        if v is not None:
            f["dep_vec_768"] = v["dep"]
            f["head_vec_768"] = v["head"]

    out = ROOT / "gold" / "lzh_zhanguoce_features_and_sikubert.json"
    out.write_text(json.dumps(features, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
