#!/usr/bin/env python3
"""Correct Person / Number in the FEATS of a finite verb that contradict its overt subject pronoun (user ruling of
2026-10-28: "`Person=3` is wrong for `was` when the subject is `I`; this is an annotation error that should be
corrected upstream").

Only FEATS is written, and only its Person and Number values; nothing else in the file changes.

A verb is CORRECTED when all of these hold:
  * it is a VERB or AUX with VerbForm=Fin and Mood=Ind, and it already carries Person (Person is never ADDED:
    past forms such as `had`, `went` legitimately have none in EWT/GUM; those with none are only counted);
  * it has exactly ONE dependent whose DEPREL is `subj` or `subj@pass` (two subjects mean a subject that is not the
    verb's own: `The key question is how they acquired ...` after subject hoisting), and that dependent is a personal
    pronoun (PRON, PronType=Prs, Person given, not Poss=Yes -- `mine was` agrees in the 3rd person -- not Reflex=Yes)
    with no dependent of its own other than punctuation (`she and her friends are`; `you guys do` is excluded:
    EWT agrees the verb with the whole phrase, and whether that is 2nd or 3rd person is a convention call);
  * neither token is marked Typo=Yes (garbled text);
  * the verb FORM is compatible with the pronoun's Person / Number (FORM_OK below): the error is in the annotation,
    not in the text. A form whose agreement is fixed by its shape (`is`, `has`, `does`, `deals` and any other -s form
    are 3rd singular; `am` is 1st singular) is never changed, so non-standard agreement (`I is`, `I mostly deals`,
    `They was`) is reported and kept.
A subject `you` whose only dependents are a plural-addressee completion (plural_addressee: `you guys`, `you all`,
`you two`, `you people`) counts as 2nd person PLURAL: the verb gets Person=2, and Number=Plur when it has a Number.
Then Person (and Number, when the pronoun has one -- `you` has none, so its verb's Number is left) is set to the
pronoun's.

    fix_verb_agreement.py IN.conllu OUT.conllu [--log OUT.tsv]
"""
import argparse
import collections
import re
import sys

BE_PAST_SG = {"was", "wasn't"}                      # 1st / 3rd singular
THIRD_SG = re.compile(r"^(is|isn't|'s|has|hasn't|does|doesn't|\w*[^s]s)$")   # -s, not -ss (`miss`)


def feats(s):
    return dict(kv.split("=", 1) for kv in s.split("|") if "=" in kv) if s != "_" else {}


def unfeats(d):
    return "|".join(f"{k}={d[k]}" for k in sorted(d, key=str.lower)) if d else "_"


def plural_addressee(k):
    """A completion that makes `you` a plural addressee: an unmarked nominal or quantifier in apposition to it
    (`you guys`, `you people`, `you lot`: NOUN mod@unmarked; `you two`: NUM mod@unmarked; `you all`, `you both`:
    DET det or mod@unmarked). A coordinated, relative or prepositional dependent is not one."""
    return (k[7] == "mod@unmarked" and k[3] in ("NOUN", "NUM", "DET")) or (k[7] == "det" and k[3] == "DET")


def form_ok(form, tense, person, number):
    """Is this verb form compatible with a subject of this Person / Number (Number None = unspecified)?"""
    f = form.lower()
    if f in ("am", "'m", "m"):
        return person == "1" and number in (None, "Sing")
    if f in BE_PAST_SG:
        return person in ("1", "3") and number in (None, "Sing")
    if f in ("are", "aren't", "'re", "re"):
        return person == "2" or number == "Plur"
    if f in ("were", "weren't"):
        return person == "2" or number == "Plur"
    if tense == "Pres" and THIRD_SG.match(f):
        return person == "3" and number in (None, "Sing")
    if tense == "Pres":                            # base form: anything but 3rd singular
        return not (person == "3" and number in (None, "Sing"))
    return True                                     # other past forms: any person and number


def fix_block(blk, stats, log, sid):
    lines = blk.split("\n")
    rows = {}
    for i, ln in enumerate(lines):
        if ln and not ln.startswith("#"):
            c = ln.split("\t")
            if len(c) == 10 and c[0].isdigit():
                rows[c[0]] = (i, c)
    kids = collections.defaultdict(list)
    for _, c in rows.values():
        kids[c[6]].append(c)
    for i, v in rows.values():
        fv = feats(v[5])
        if v[3] not in ("VERB", "AUX") or fv.get("VerbForm") != "Fin" or fv.get("Mood") != "Ind":
            continue
        subs = [k for k in kids[v[0]] if k[7] in ("subj", "subj@pass")]
        prons = [k for k in subs if k[3] == "PRON" and feats(k[5]).get("PronType") == "Prs" and "Person" in feats(k[5])]
        if not prons:
            continue
        s = prons[0]
        fs = feats(s[5])
        sp, sn = fs["Person"], fs.get("Number")
        deps = [k for k in kids[s[0]] if k[7] != "punct"]
        addressee = sp == "2" and deps and all(plural_addressee(k) for k in deps)
        if addressee:                               # `you guys`, `you all`, `you two`: 2nd person plural
            sn = "Plur"
        vp, vn = fv.get("Person"), fv.get("Number")
        mismatch = (vp is not None and vp != sp) or (vn is not None and sn is not None and vn != sn)
        if not mismatch:
            if vp is None and form_ok(v[1], fv.get("Tense"), sp, sn):
                stats["no-person (not added)"] += 1
            continue
        key = f"{v[1].lower()} / {s[1].lower()}" + "".join(f" {k[1].lower()}" for k in deps if addressee)
        why = None
        if len(subs) > 1:
            why = "two subjects (not the verb's own)"
        elif fs.get("Poss") == "Yes":
            why = "possessive pronoun subject"
        elif fs.get("Reflex") == "Yes":
            why = "reflexive pronoun subject"
        elif any(k[7].startswith("conj") for k in kids[s[0]]):
            why = "coordinated subject"
        elif deps and not addressee:
            why = "pronoun heads a larger subject (`you guys`)"
        elif "Typo=Yes" in v[5] or "Typo=Yes" in s[5]:
            why = "Typo=Yes"
        elif vp is None:
            why = "verb has no Person (not added)"
        elif not form_ok(v[1], fv.get("Tense"), sp, sn):
            why = "form fixes the agreement (non-standard text)"
        if why:
            stats[f"excluded: {why}"] += 1
            log.append((sid, v[0], key, v[5], "-", why))
            continue
        old = v[5]
        fv["Person"] = sp
        if sn is not None and vn is not None:
            fv["Number"] = sn
        v[5] = unfeats(fv)
        lines[i] = "\t".join(v)
        change = (f"Person {vp}->{sp}" if vp != sp else "") + (
            f"{' ' if vp != sp else ''}Number {vn}->{sn}" if sn is not None and vn is not None and vn != sn else "")
        stats[f"fixed: {key}: {change}"] += 1
        log.append((sid, v[0], key, old, v[5], "fixed"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--log")
    a = ap.parse_args()
    text = open(a.inp, encoding="utf-8").read()
    stats, log, out = collections.Counter(), [], []
    for blk in text.split("\n\n"):
        sid = next((ln.split("=", 1)[1].strip() for ln in blk.split("\n") if ln.startswith("# sent_id")), "")
        out.append(fix_block(blk, stats, log, sid))
    new = "\n\n".join(out)
    open(a.out, "w", encoding="utf-8").write(new)
    for k, n in sorted(stats.items()):
        print(f"{n}\t{k}")
    if a.log:
        with open(a.log, "w", encoding="utf-8") as fh:
            for r in log:
                fh.write("\t".join(r) + "\n")


if __name__ == "__main__":
    sys.exit(main())
