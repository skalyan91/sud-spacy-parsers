#!/usr/bin/env python
"""jev_parse_sa.py -- Jev (TypeSafe's System One model) as the Sanskrit SUD parser.

Design (plan: ~/.claude-sf/plans/declarative-coalescing-flamingo.md, Phase 3). TypeSafe's
Choice/Score/Noul primitives answer independent questions in parallel -- they don't chain, so no
single call can pick a globally consistent TREE the way a sequential decoder does. This resolves
that the same way this repo's own arc-factored decoder does (scripts/sud_arcfactored_parser.py):
treat Jev's answers as arc/label SCORES, and decode a well-formed tree from them in code with the
graph algorithm already in this repo.

  1. HEAD STAGE: one Choice per non-root token, in ONE parallel batch. Criteria = every other token
     in the sentence (position + form) plus ROOT. The returned probability distribution over
     candidates becomes that token's row of arc scores -- genuinely Jev's judgment, not a narrowed
     shortlist (Sanskrit slokas are short: 4-16 tokens, comfortably under Choice's 255-option cap).
  2. DECODE: assemble the per-token distributions into the (n+1)x(n+1) score-matrix shape
     sud_arcfactored_parser.py already builds, and decode with sud_cle.mst (Chu-Liu/Edmonds) --
     reused as a library call, not reimplemented. Guarantees a single well-formed tree even though
     each token's head was judged independently.
  3. RELATION STAGE: a second parallel batch, run only once each token's FINAL post-MST head is
     known (relation naturally depends on the resolved head -- the one place two round trips are
     needed). Criteria = the SUD relations this treebank attests for the resolved (head-UPOS,
     dependent-UPOS) pair, narrowed by CODE from the treebank's own statistics purely to avoid
     offering nonsensical options -- Jev still makes the actual choice, never pre-decided.

Jev makes every substantive linguistic judgment; code contributes only the mechanical guarantee
that the result is a tree, and the label vocabulary a given structural slot can draw from.

An optional "automatic parser proposal" (the arc-factored decoder's own head/label/confidence, from
scripts/annotate_dcs_epic.py's silver output) and an optional canto-level English translation can be
passed as extra STATE for Jev to use or override -- context, never a filter on what Jev may choose.
"""
import asyncio
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np
from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sud_cle import mst  # noqa: E402

from typesafe_sdk import AsyncTypeSafeClient, Choice  # noqa: E402

NEG = -1e4

GENERIC_RELATIONS = {  # fallback candidate set when a (head,dep) UPOS signature has no treebank
    # evidence at all (e.g. an unusual attachment) -- Jev still gets real, if generic, options.
    "subj": "clausal subject",
    "comp:obj": "direct object complement",
    "comp:obl": "oblique/prepositional-or-case-marked complement",
    "mod": "adnominal or adverbial modifier",
    "det": "determiner",
    "conj:coord": "coordinated conjunct",
    "udep": "grammatical relation that does not fit any of the above",
}


# ------------------------------------------------------------------------------------------------
# Relation candidate table, derived from the treebank's own committed decisions (same spirit as
# scripts/udep_residue_audit.py / relabel_ext.py's attested-relation lookups -- reused as a pattern,
# not imported, since those scripts are en/zh/ko-shaped and this one is Sanskrit-only).
# ------------------------------------------------------------------------------------------------
def load_relation_table(conllu_paths):
    """(head_upos, dep_upos) -> Counter(relation), over real gold SUD treebank data."""
    table = defaultdict(Counter)
    for p in conllu_paths:
        p = pathlib.Path(p)
        if not p.exists():
            continue
        for block in p.read_text(encoding="utf-8").split("\n\n"):
            rows = []
            for line in block.split("\n"):
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if "-" in cols[0] or "." in cols[0]:
                    continue
                rows.append(cols)
            by_id = {int(r[0]): r for r in rows}
            for r in rows:
                upos, head, deprel = r[3], int(r[6]), r[7]
                if head == 0 or head not in by_id:
                    continue
                head_upos = by_id[head][3]
                table[(head_upos, upos)][deprel] += 1
    return table


def relation_candidates(table, head_upos, dep_upos, top_n=8, min_count=2):
    c = table.get((head_upos, dep_upos))
    if not c:
        return None
    cands = [rel for rel, n in c.most_common(top_n) if n >= min_count]
    return cands or None


# ------------------------------------------------------------------------------------------------
# The parser itself.
# ------------------------------------------------------------------------------------------------
async def parse_sentence(client, tokens, rel_table, translation_context=None, bootstrap=None):
    """tokens: list of dicts with at least 'form' and 'upos'. Returns dict with heads (1-indexed,
    0=root, same convention as sud_cle.mst), labels, and the raw Jev responses for auditing."""
    n = len(tokens)
    if n == 0:
        return {"heads": [], "labels": [], "head_resp": None, "rel_resp": None}

    state = {
        "sentence": " ".join(t["form"] for t in tokens),
        "tokens": [
            {"index": i, "form": t["form"], "upos": t.get("upos", ""),
             **({"morph": t["morph"]} if t.get("morph") else {}),
             **({"lemma": t["lemma"]} if t.get("lemma") else {})}
            for i, t in enumerate(tokens)
        ],
    }
    if translation_context:
        state["english_translation_of_this_canto"] = translation_context
    if bootstrap:
        state["preliminary_automatic_parse"] = bootstrap

    # --- stage 1: head scores, one Choice per token, all in parallel ---
    head_qs = {}
    for i, t in enumerate(tokens):
        criteria = {"ROOT": f"word {i} ('{t['form']}') is the root of the sentence"}
        for j, u in enumerate(tokens):
            if j == i:
                continue
            criteria[f"tok{j}"] = f"depends on word {j} ('{u['form']}')"
        head_qs[f"head_{i}"] = Choice(
            instructions=(
                f"In this Sanskrit sentence, which word does word {i} ('{t['form']}') "
                "grammatically depend on -- or is it the sentence's own root?"
            ),
            criteria=criteria,
        )
    head_resp = await client.system_one(state=state, questions=head_qs)

    S = np.full((n + 1, n + 1), NEG)  # S[head, dep]; 0 = virtual root, matches sud_cle.mst
    for i in range(n):
        probs = head_resp.choices[f"head_{i}"].probabilities or {}
        for key, p in probs.items():
            p = max(float(p), 1e-6)
            if key == "ROOT":
                S[0, i + 1] = np.log(p)
            elif key.startswith("tok"):
                j = int(key[3:])
                S[j + 1, i + 1] = np.log(p)
    heads = mst(S)  # heads[0] == 0; heads[1:] are each token's 1-indexed head (0 = root)

    # --- stage 2: relation labels, one Choice per NON-root token, conditioned on the FINAL
    # resolved head. A token attaching to the virtual root gets SUD's mechanical "root" label --
    # not a judgment call, so it never goes to Jev (also saves a call per sentence root).
    rel_qs = {}
    for i, t in enumerate(tokens):
        h = int(heads[i + 1])
        if h == 0:
            continue
        head_upos = tokens[h - 1]["upos"]
        cands = relation_candidates(rel_table, head_upos, t["upos"])
        criteria = {r: GENERIC_RELATIONS.get(r, r) for r in cands} if cands else dict(GENERIC_RELATIONS)
        criteria["other"] = "none of the above fit; a different relation applies"
        rel_qs[f"rel_{i}"] = Choice(
            instructions=(
                f"Word {i} ('{t['form']}') depends on word {h - 1} ('{tokens[h - 1]['form']}'). "
                "What SUD dependency relation does it bear to that head?"
            ),
            criteria=criteria,
        )
    rel_resp = await client.system_one(state=state, questions=rel_qs) if rel_qs else None
    labels = []
    for i in range(n):
        if int(heads[i + 1]) == 0:
            labels.append("root")
        else:
            labels.append(rel_resp.choices[f"rel_{i}"].choice)

    return {"heads": [int(h) for h in heads[1:]], "labels": labels,
            "head_resp": head_resp, "rel_resp": rel_resp}


def tokens_from_conllu_block(block):
    """Minimal CoNLL-U block reader -- MWT lines skipped. Captures gold FORM/LEMMA/UPOS/FEATS as
    well as gold HEAD/DEPREL: DCS ships genuine gold UPOS+FEATS+LEMMA for the epics (just not
    syntax), so the real deployment input for Jev is gold tagging, not a predicted one."""
    toks = []
    for line in block.split("\n"):
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if "-" in cols[0] or "." in cols[0]:
            continue
        toks.append({
            "form": cols[1], "lemma": cols[2], "upos": cols[3],
            "morph": cols[5] if cols[5] != "_" else "",
            "gold_head": int(cols[6]), "gold_rel": cols[7],
        })
    return toks


async def _smoke_test():
    rel_table = load_relation_table([
        "assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-train.relabeled_ext.conllu",
    ])
    tokens = [{"form": f, "upos": u} for f, u in [
        ("rāmaḥ", "PROPN"), ("vanam", "NOUN"), ("gacchati", "VERB")]]
    async with AsyncTypeSafeClient() as client:
        result = await parse_sentence(client, tokens, rel_table)
    for i, t in enumerate(tokens):
        h = result["heads"][i]
        print(f"{i} {t['form']:12s} head={h if h else 'ROOT'} rel={result['labels'][i]}")


if __name__ == "__main__":
    asyncio.run(_smoke_test())
