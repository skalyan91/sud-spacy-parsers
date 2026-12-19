"""Give a doc built from GOLD TOKENS what the Sanskrit tokeniser would have put on it: `Compound`, the
`compound_flags` that make `sa_compound` defer, and the transducer's padapatha in NORM.

Any evaluator that builds `Doc(vocab, words=...)` for sa deletes these inputs, and every number still
prints. `sud.NormCorpus.v1` does this for `.spacy` corpora; this is for evaluators that read CoNLL-U. NORM
is PREDICTED by the transducer inside the model's own tokeniser, never the gold `Unsandhied=`.
"""
from spacy.tokens import Doc


def supplies(nlp):
    return getattr(nlp.tokenizer, "desandhi_model", None) is not None


def stamp(nlp, doc, compound):
    """`compound`: one bool per token, from the treebank's `Compound=Yes` (tokeniser P/R 0.9998)."""
    probe = Doc(nlp.vocab, words=[t.text for t in doc])
    for d in (probe, doc):
        for t, c in zip(d, compound):
            if c:
                t.set_morph("Compound=Yes")
    nlp.tokenizer.desandhi_model(probe)
    for t, p in zip(doc, probe):
        t.norm_ = (p._.unsandhied or t.text).lower()
    doc._.compound_flags = [bool(c) for c in compound]
    return doc
