#!/usr/bin/env python
"""Phase 4 of the epics plan: validate Jev-as-parser against real Vedic gold (heads/labels hidden),
scoring UAS/LAS, before any of its output is trusted on the Rāmāyaṇa/Mahābhārata silver data.

Both Jev and the existing neural arc-factored decoder are given the SAME upstream input: GOLD
FORM/LEMMA/UPOS/FEATS -- not predicted. This matches the real deployment scenario: DCS ships
genuine gold UPOS/FEATS/LEMMA for the Rāmāyaṇa/Mahābhārata (just no syntax), so the actual question
is how well each method parses GIVEN correct tagging, not how well either handles upstream tagging
error. (Two earlier runs gave Jev UPOS-only or the pipeline's own PREDICTED morph; neither is the
real deployment condition -- this is.)

    .venv/bin/python scripts/validate_jev_sa.py --n 40 --max-len 16 --seed 0
"""
import argparse
import asyncio
import importlib
import os
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from jev_parse_sa import load_relation_table, parse_sentence, tokens_from_conllu_block  # noqa: E402
from ollama_choice import OllamaChoiceClient  # noqa: E402
from reflex_choice import ReflexChoiceClient  # noqa: E402

DEV = "assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-dev.relabeled_ext.conllu"
TRAIN = "assets_sa/SUD_Sanskrit-Vedic/sa_vedic-sud-train.relabeled_ext.conllu"
PKGDIR = "build_sud/sa/sa_sud_vedic_ufal_dcs-0.4.2/sa_sud_vedic_ufal_dcs"
MODELDIR = PKGDIR + "/sa_sud_vedic_ufal_dcs-0.4.2"


def load_sentences(path, max_len):
    blocks = pathlib.Path(path).read_text(encoding="utf-8").split("\n\n")
    out = []
    for b in blocks:
        toks = tokens_from_conllu_block(b)
        if 1 <= len(toks) <= max_len:
            out.append(toks)
    return out


def load_sa_pipeline():
    sys.path.insert(0, PKGDIR)
    for f in pathlib.Path(PKGDIR).glob("*.py"):
        if f.stem == "__init__":
            continue
        importlib.import_module(f.stem)
    import spacy
    return spacy.load(MODELDIR)


def gold_tagged_doc(nlp, gold_toks):
    """Build a Doc from gold FORMS with GOLD upos/morph/lemma stamped on directly -- no tagger/
    morphologizer/lemmatizer involved. This is the real deployment condition: DCS ships genuine
    gold tagging for the epics, just no syntax."""
    from spacy.tokens import Doc
    doc = Doc(nlp.vocab, words=[t["form"] for t in gold_toks])
    for i, t in enumerate(gold_toks):
        doc[i].pos_ = t["upos"]
        if t["morph"]:
            doc[i].set_morph(t["morph"])
        doc[i].lemma_ = t["lemma"]
    return doc


def neural_parser_predict(nlp, doc):
    """Run the gold-tagged doc through the trained parser only, for a same-input comparison."""
    parser = nlp.get_pipe("parser")
    doc = parser(doc)
    heads, labels = [], []
    for t in doc:
        heads.append(0 if t.head.i == t.i else t.head.i + 1)
        labels.append("root" if t.dep_ == "ROOT" else t.dep_)
    return heads, labels


def score(sample, pred_heads_labels_list):
    n_tok = uas = las = 0
    for gold_toks, (heads, labels) in zip(sample, pred_heads_labels_list):
        for i, t in enumerate(gold_toks):
            n_tok += 1
            gh, gr = t["gold_head"], t["gold_rel"]
            ph, pr = heads[i], labels[i]
            if ph == gh:
                uas += 1
                if pr == gr:
                    las += 1
    return n_tok, uas / n_tok, las / n_tok


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-len", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=5)
    ap.add_argument("--backend", choices=["jev", "ollama", "reflex"], default="jev")
    ap.add_argument("--dev", default=DEV, help="gold CoNLL-U to validate against (default: Vedic dev)")
    a = ap.parse_args()

    if a.backend == "ollama":
        # Ollama saturates a single Metal GPU with no speedup from concurrency (CLAUDE.md,
        # measured: ~3 calls/s ceiling) -- force sequential regardless of --concurrency.
        a.concurrency = 1
        make_client = OllamaChoiceClient
    elif a.backend == "reflex":
        # reflex-serve (real System One mechanism on skmm, reached over an SSH tunnel -- see
        # scripts/reflex_choice.py) serialises requests behind one lock server-side either way,
        # so concurrent HTTP calls queue rather than race; --concurrency is left as given.
        make_client = ReflexChoiceClient
    else:
        from typesafe_sdk import AsyncTypeSafeClient
        make_client = AsyncTypeSafeClient

    rel_table = load_relation_table([TRAIN])
    sents = load_sentences(a.dev, a.max_len)
    random.Random(a.seed).shuffle(sents)
    sample = sents[: a.n]
    print(f"validating on {len(sample)} sentences from {a.dev} "
          f"(<= {a.max_len} tokens, seed {a.seed})")

    nlp = load_sa_pipeline()
    docs = [gold_tagged_doc(nlp, gold_toks) for gold_toks in sample]

    # neural parser, on gold-tagged docs
    neural_results = [neural_parser_predict(nlp, doc) for doc in docs]
    n_tok, neural_uas, neural_las = score(sample, neural_results)
    print(f"\nneural arc-factored decoder (GOLD UPOS/MORPH/LEMMA):  "
          f"n_tok={n_tok} UAS={neural_uas:.4f} LAS={neural_las:.4f}")

    # Jev, on the SAME gold upos/morph/lemma (tokens straight from tokens_from_conllu_block)
    sem = asyncio.Semaphore(a.concurrency)
    jev_results = [None] * len(sample)

    async def run_one(idx, jev_toks):
        async with sem:
            async with make_client() as client:
                r = await parse_sentence(client, jev_toks, rel_table)
        jev_results[idx] = (r["heads"], r["labels"])

    await asyncio.gather(*(run_one(i, gold_toks) for i, gold_toks in enumerate(sample)))
    n_tok, jev_uas, jev_las = score(sample, jev_results)
    if a.backend == "ollama":
        label = f"Ollama/{os.environ.get('OLLAMA_MODEL', 'qwen3:8b')}"
    elif a.backend == "reflex":
        label = f"reflex/{os.environ.get('REFLEX_MODEL', 'reflex-latest')}"
    else:
        label = "Jev"
    print(f"{label} (GOLD UPOS/MORPH/LEMMA as input):{'':>{max(1, 24 - len(label))}}"
          f"n_tok={n_tok} UAS={jev_uas:.4f} LAS={jev_las:.4f}")

    print("\nsample mismatches where Jev and gold disagree (form, gold_head, gold_rel, jev_head, jev_rel):")
    shown = 0
    for gold_toks, (heads, labels) in zip(sample, jev_results):
        for i, t in enumerate(gold_toks):
            if (heads[i], labels[i]) != (t["gold_head"], t["gold_rel"]) and shown < 20:
                print(" ", (t["form"], t["gold_head"], t["gold_rel"], heads[i], labels[i]))
                shown += 1


if __name__ == "__main__":
    asyncio.run(main())
