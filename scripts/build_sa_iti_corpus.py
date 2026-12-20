#!/usr/bin/env python
"""corpus_sa_mwt_rl3_norm -> corpus_sa_mwt_rl4_norm: `iti` governs the whole quotation (scripts/sa_iti.py).
Only HEAD and DEP change. Run after build_sa_udep_corpus.py."""
import collections, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import seg_code  # noqa: F401,E402
import build_sa_udep_corpus as B  # noqa: E402
import sa_iti  # noqa: E402
import spacy  # noqa: E402
from spacy.tokens import DocBin  # noqa: E402


def ids(path):
    return [l.split("= ", 1)[1].strip() for l in open(path, encoding="utf-8") if l.startswith("# sent_id")]


def main(show=False):
    nlp, table, used = spacy.blank("xx"), sa_iti.load_table(), set()
    for _, src, pairs in B.JOBS:
        out = src.replace("_rl3_", "_rl4_")
        docs = list(DocBin(store_user_data=True).from_disk(src).get_docs(nlp.vocab))
        sid = [x for p, _ in pairs for x in ids(p)]
        sents = [(d, s.start, s.end) for d in docs for s in d.sents]
        if len(sid) != len(sents):
            raise SystemExit(f"{src}: {len(sents)} sentences, {len(sid)} ids")
        st, new = collections.Counter(), {id(d): ([t.head.i for t in d], [t.dep_ for t in d]) for d in docs}
        for name, (d, a, b) in zip(sid, sents):
            T = d[a:b]
            H0, L0 = [t.head.i - a for t in T], [t.dep_ for t in T]
            lem = [t.lemma_ for t in T]
            H, L, done = sa_iti.raise_iti(lem, H0, L0, table.get(name))
            used |= {(name, i) for i in table.get(name, {})}
            st["iti"] += lem.count("iti"); st["raised"] += len(done)
            st["heads changed"] += sum(x != y for x, y in zip(H0, H)); st["labels changed"] += sum(x != y for x, y in zip(L0, L))
            assert sum(h == i for i, h in enumerate(H)) == 1, name
            for i in range(len(H)):             # a tree
                seen, x = set(), i
                while H[x] != x:
                    assert x not in seen, name
                    seen.add(x); x = H[x]
            if show and done and "ufal" in src + name.lower() or show and done and not name.split("_")[0].isdigit():
                print("  ", name, " ".join(t.text for t in T), {i: T[k].text for i, k in done.items()})
            new[id(d)][0][a:b] = [a + h for h in H]; new[id(d)][1][a:b] = L
        db = DocBin(store_user_data=True)
        for d in docs:
            H, L = new[id(d)]
            before, ext = [(t.text, t.norm_, t.pos_, t.tag_, t.lemma_, str(t.morph)) for t in d], len(list(d.sents))
            d2 = spacy.tokens.Doc(d.vocab).from_bytes(d.to_bytes())
            arr = d2.to_array(["HEAD", "DEP"])
            for i, (h, l) in enumerate(zip(H, L)):
                arr[i, 0] = (h - i) % 2 ** 64; arr[i, 1] = d.vocab.strings.add(l)
            d2.from_array(["HEAD", "DEP"], arr)
            assert before == [(t.text, t.norm_, t.pos_, t.tag_, t.lemma_, str(t.morph)) for t in d2] and ext == len(list(d2.sents))
            assert [t.head.i for t in d2] == H and [t.dep_ for t in d2] == L
            db.add(d2)
        pathlib.Path(out).parent.mkdir(exist_ok=True); db.to_disk(out); print(out, dict(st))
    left = {(s, i) for s, v in table.items() for i in v} - used
    if left:
        raise SystemExit(f"table rows matching no sentence: {left}")


if __name__ == "__main__":
    main("--show" in sys.argv)
