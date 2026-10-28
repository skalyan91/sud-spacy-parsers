#!/usr/bin/env python3
"""Decide English verb-level `comp:obl` vs `mod` (successor of relabel_vnobj.py, user rulings of 2026-10-26).

Same targets as relabel_vnobj.py (every ADP the SUD treebank marks `udep` under a VERB, currently mod or
comp:obl). Object classes as relabel_vnobj.py, with two repairs (`objclass`): WordNet and the vector table
are consulted only for a nominal object (NOUN / PROPN / NUM), and a WordNet first sense in noun.time counts
only if at least half of the noun senses of the lemma are noun.time (grave, history, cycle are not times).
Per token, first match of:

  1. (retired) ORIGIN `from` -> mod. Ruling 2 of 2026-10-26 (origin `from` with a place-class object is a
     modifier, all of it) was REVERTED by the user on 2026-10-28 as mistaken, together with the narrower
     fallback that made it `mod` when no VerbNet class of the verb licenses `from`: origin `from` now goes
     through the ordinary rules below (`come from India`, `escape from his cage`: comp:obl).
  2. NARROW DIRECTIONAL -> comp:obl (`narrowdir`; the old blanket directional rule is gone, `nodir`): a
     goal / source preposition (GOAL_SOURCE_P) or path preposition (PATH_P) under a verb that is a member of
     a motion, caused-motion, transfer / change-of-possession or removal class (MOTION_CLASSES). Comes before
     the circumstant rules; a time object stops it except under `through` (walk me through June;
     `throughtime`), and not even there for `run` with a date (the festival runs through March 11). The light verb `take place` has no class membership (`takeplace`): its PPs are
     circumstants or mod. Any other directional
     PP goes through 3-7 like any other PP.
  3. CIRCUMSTANT -> mod: fronted, discourse, FIXED PP (a Wiktionary prepositional-phrase entry that is the
     whole PP: `in the end`, `on a whim`), time, place, occasion, manner, reason (as relabel_vnobj.py).
     Exception, LOCATION SELECTION: a place PP (a place object under a locative preposition, or under a
     directional one, `dirlocsel`) is comp:obl when a frame of one of the verb's VerbNet classes takes it
     in a Location / Destination / Goal / Source / Path ... slot (frame matched to the token's shape, see
     6). Occurrence and existence classes do NOT select locations (ruling 1): OCC_EXIST_CLASSES below,
     so `happen in`, `exist in`, `reside in` fall back to the place rule. A time-class object is not
     overridden by a licence unless --with timesel / timesel-any is given (measured to over-fire).
  4. NOT IN VERBNET: a strict Wiktionary verb+preposition idiom -> comp:obl, else the current label is kept.
  5. Existential `be` -> mod.
  6. VERBNET LICENCE, MAJORITY: comp:obl iff at least half of the verb's VerbNet classes have a frame that
     matches the token's shape and gives the PP a licensing role (not Instrument / Beneficiary / Time /
     Manner / Extent / Context). FRAME SHAPE: the number of NP objects (a passive counts its subject),
     the verb's PP and locative-adverb dependents filled into the frame's PP slots one per slot, left to right.
  7. GAP FILLING for a PP the majority does not license: comp:obl if the pair is a strict Wiktionary idiom
     (verb+P, or verb + its object noun + P), or the verb key and P are associated in a corpus (G2 >= 10.83,
     count >= 5, PMI > 0); otherwise mod.

Later extensions (recipient, particlefb, gapadjunct, goalprep, srcselect, comitative, purposefor, mannermod) are
described beside RULINGS below and in docs/udep-relabel.md.

The lexicons for 3, 4 and 7 are in assets/en_vnrulings_lexicon.json, rebuilt by scripts/build_en_vnrulings_lexicon.py (provenance inside the file).

    relabel_vnrulings.py FILE...                 # dry run: counts only
    relabel_vnrulings.py --inplace FILE...       # rewrite DEPREL of the targets (never MISC)
    relabel_vnrulings.py --log OUT.tsv FILE...   # per-token decisions
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import relabel_verbnet as R                      # noqa: E402
import relabel_vnobj as V                        # noqa: E402
from restore_noun_of import DEFAULT_PRISTINE, load_pristine   # noqa: E402

LEXICON = HERE.parent / "assets/en_vnrulings_lexicon.json"
NONLIC = {"Instrument", "Beneficiary", "Time", "Manner", "Extent", "Context"}
LOCROLES = {"Location", "Destination", "Goal", "Initial_Location", "Source", "Trajectory", "Path"}
LOCADV = {"there", "here", "home", "away", "back", "abroad", "upstairs", "downstairs", "inside", "outside", "somewhere",
          "anywhere", "everywhere", "nowhere", "elsewhere", "where", "downtown", "overseas", "out", "in", "up", "down"}
G2_MIN = 10.83
# Ruling 1: occurrence / existence classes do not select locations. Levin 47 (existence) and 48 (appearance,
# disappearance, occurrence) with their subclasses, except posture (spatial_configuration-47.6), plus lodge-46
# (residence: reside, dwell, live, stay, settle). Placement, posture and motion classes keep selecting.
OCC_EXIST_CLASSES = ("lodge-46", "exist-47.1", "entity_specific_modes_being-47.2", "modes_of_being_with_motion-47.3",
                     "sound_existence-47.4", "swarm-47.5.1", "herd-47.5.2", "bulge-47.5.3", "meander-47.7",
                     "contiguous_location-47.8", "terminus-47.9", "appear-48.1.1", "reflexive_appearance-48.1.2", "disappearance-48.2",
                     "occur-48.3")


def occ_exist(cid):
    """True for an OCC_EXIST_CLASSES class or one of its subclasses (exist-47.1-1 ...)."""
    return any(cid == c or cid.startswith(c + "-") for c in OCC_EXIST_CLASSES)


def load_frames(vn_dir):
    """member -> [(class id, [frame dict(nobj, pps=[(preps, role)], advs=[role])])], in load_verbnet order."""
    mem = collections.defaultdict(list)

    def walk(node, inherited):
        frames = list(inherited)
        for fr in node.findall("./FRAMES/FRAME"):
            syn = list(fr.find("SYNTAX"))
            seen_v, nps, pps, advs, i, fromsel = False, 0, [], [], 0, False
            while i < len(syn):
                e = syn[i]
                if e.tag == "VERB":
                    seen_v = True
                elif seen_v and e.tag == "PREP":
                    role = syn[i + 1].get("value", "").lstrip("?") if i + 1 < len(syn) and syn[i + 1].tag == "NP" else ""
                    ps = frozenset(R._prep_set(e))
                    pps.append((ps, role))
                    # `from` SELECTED by the frame: listed by name, or in a Source / Initial_Location slot (not merely
                    # admitted by a generic [+spatial] preposition class)
                    fromsel = fromsel or "from" in R._prep_set(e) and (bool(e.get("value")) or
                                                                       role in ("Source", "Initial_Location"))
                    i += 1
                elif seen_v and e.tag == "NP":
                    role = e.get("value", "").lstrip("?")
                    if role in LOCROLES:
                        advs.append(role)
                    else:
                        nps += 1
                i += 1
            frames.append(dict(nobj=nps, pps=pps, advs=advs, fromsel=fromsel))
        for m in node.findall("./MEMBERS/MEMBER"):
            mem[m.get("name").lower()].append((node.get("ID"), frames))
        for sub in node.findall("./SUBCLASSES/VNSUBCLASS"):
            walk(sub, frames)

    for f in sorted(glob.glob(os.path.join(vn_dir, "*.xml"))):
        walk(ET.parse(f).getroot(), [])
    return mem


def match_frame(fr, ctx, tid):
    """Role the frame gives token `tid` once the verb's dependents fill its slots, or None."""
    if min(fr["nobj"], 2) != min(ctx["nobj"], 2):
        return None
    used, used_adv = [False] * len(fr["pps"]), [False] * len(fr["advs"])
    for pos, kind, prep in sorted(ctx["deps"]):
        slot = None
        if kind == "pp":
            for j, (ps, role) in enumerate(fr["pps"]):
                if not used[j] and prep in ps:
                    slot = ("pp", j, role)
                    break
        else:
            for j, role in enumerate(fr["advs"]):
                if not used_adv[j]:
                    slot = ("adv", j, role)
                    break
            if slot is None:
                for j, (ps, role) in enumerate(fr["pps"]):
                    if not used[j] and role in LOCROLES:
                        slot = ("pp", j, role)
                        break
        if slot is None:
            continue
        (used if slot[0] == "pp" else used_adv)[slot[1]] = True
        if pos == tid:
            return slot[2]
    return None


def class_roles(classes, ctx, tid):
    """Per class: the best role (a licensing role preferred), None if no frame matches."""
    out = []
    for cid, frames in classes:
        roles = [r for r in (match_frame(fr, ctx, tid) for fr in frames) if r is not None]
        lic = [r for r in roles if r not in NONLIC]
        out.append((cid, lic[0] if lic else (roles[0] if roles else None)))
    return out


def shape_context(lines, f):
    """Frame-matching context of the verb heading target row f: objects, passive, PP/adverb dependents."""
    rows = {}
    for ln in lines:
        if ln and not ln.startswith("#"):
            c = ln.split("\t")
            if len(c) == 10 and c[0].isdigit():
                rows[c[0]] = c
    kids = collections.defaultdict(list)
    for c in rows.values():
        kids[c[6]].append(c)
    v = rows[f[6]]
    nobj = sum(1 for k in kids[v[0]] if k[7].split("@")[0] == "comp:obj")
    passive = "Voice=Pass" in v[5] or v[7].endswith("@pass") or (
        v[4] == "VBN" and v[6] in rows and rows[v[6]][3] in ("NOUN", "PROPN", "PRON") and v[7].split("@")[0] in ("mod", "udep"))
    deps = []
    for k in kids[v[0]]:
        if k[3] == "ADP" and not k[7].startswith("compound") and "agent" not in k[7]:
            deps.append((int(k[0]), "pp", k[2].lower()))
        elif k[3] == "ADV" and k[2].lower() in LOCADV and not k[7].startswith("compound"):
            deps.append((int(k[0]), "adv", k[2].lower()))
    vobjs = [k[2].lower() for k in kids[v[0]] if k[7].split("@")[0] == "comp:obj"]
    if passive and v[7].split("@")[0] in ("mod", "udep") and v[6] in rows:
        vobjs.append(rows[v[6]][2].lower())
    if passive:
        vobjs += [k[2].lower() for k in rows.values() if k[7] == "subj@pass" and k[6] in (v[6], v[0])]
    takeplace = v[2].lower() == "take" and any(
        k[2].lower() == "place" and k[7].split("@")[0] in ("comp:obj", "compound") for k in kids[v[0]])
    return dict(nobj=nobj + int(passive), deps=deps, vobjs=vobjs, tid=int(f[0]), takeplace=takeplace)


class Lexicon:
    def __init__(self, path=LEXICON):
        d = json.load(open(path, encoding="utf-8"))
        self.vp = set(d["idioms_vp"])
        self.vnp = {tuple(s.split()) for s in d["idioms_vnp"]}
        self.g2 = set(d["g2_pairs"])
        self.fixed = set(d["fixed_pps"])


def ikey(t):
    return f"{t['lemma']} {t['prt']} {t['prep']}" if t["prt"] else f"{t['lemma']} {t['prep']}"


def circumstant(t, ocls, lex):
    prep, obj = t["prep"], t["obj"]
    olem = obj["lemma"] if obj else None
    bare = obj is not None and not any(d.startswith("det") or "poss" in d for _, d in obj["kids"])
    if t["left"] and obj is not None and olem not in V.REL and t["pp"].rstrip().endswith(","):
        return "fronted"
    if (prep, olem) in R.DISCOURSE_PPS and (olem not in ("fact", "case") or bare):
        return "discourse"
    if lex is not None and re.sub(r"\s+", " ", t["pp"].strip().lower()) in lex.fixed:
        return "fixedpp"
    if V._temporal_repaired(t["temporal"], obj, prep, ocls) or (ocls == "time" and prep in V.TEMPORAL_P):
        return "time"
    if ocls == "place" and prep in V.LOCATIVE:
        return "place"
    if ocls == "event" and prep in V.EVENT_P:
        return "occasion"
    if olem in V.MANNER_O and prep in ("in", "with"):
        return "manner"
    if (olem in V.REASON_O and prep in ("for", "on", "out")) or prep in V.REASON_P:
        return "reason"
    return None


RULINGS = ("occexist", "fixedpp", "objclass", "nodir", "dirlocsel", "narrowdir", "throughtime", "takeplace",
           "recipient", "particlefb", "gapadjunct", "goalprep", "srcselect", "comitative", "purposefor", "mannermod",
           "nonmannerobl", "nonmannerpred", "goaladv", "homenoun", "baresource", "vantage")
# Narrow directional rule (ruling of 2026-10-26): a goal / source / path preposition is comp:obl when the verb
# is a member of a motion, caused-motion, transfer / change-of-possession or removal class (or a subclass).
GOAL_SOURCE_P = {"to", "into", "onto", "out", "off", "from", "toward", "towards"}
PATH_P = {"through", "across", "along", "past", "via", "up", "down", "over"}   # not around/round: around noon
MOTION_CLASSES = ("put-9.1", "put_spatial-9.2", "funnel-9.3", "put_direction-9.4", "pour-9.5", "pocket-9.10",
                  "remove-10.1", "banish-10.2", "clear-10.3", "wipe_manner-10.4.1", "wipe_instr-10.4.2", "steal-10.5",
                  "cheat-10.6.1", "deprive-10.6.2", "free-10.6.3", "rob-10.6.4", "pit-10.7", "debone-10.8", "mine-10.9",
                  "fire-10.10", "resign-10.11",
                  "send-11.1", "slide-11.2", "bring-11.3", "carry-11.4", "drive-11.5", "push-12",
                  "give-13.1", "contribute-13.2", "future_having-13.3", "fulfilling-13.4.1", "equip-13.4.2",
                  "get-13.5.1", "obtain-13.5.2", "hire-13.5.3", "invest-13.5.4", "exchange-13.6.1", "substitute-13.6.2",
                  "berry-13.7", "throw-17.1",
                  "escape-51.1", "leave-51.2", "roll-51.3.1", "run-51.3.2", "vehicle-51.4.1", "nonvehicle-51.4.2",
                  "vehicle_path-51.4.3", "waltz-51.5", "chase-51.6", "accompany-51.7", "reach-51.8",
                  "body_internal_motion-49.1")


# Spot-check fixes of 2026-10-26 (hand check of 44 changed tokens, ~2/3 right):
#   recipient   -- `to` under a verb of communication is the addressee, a selected goal (say to, talk to, tell ...).
#                  `act-114` is `do`'s only class (do something to X).
#   particlefb  -- a particle verb absent from VerbNet (go_off) takes the motion test from its bare verb (go).
#   gapadjunct  -- the gap-filling steps (Wiktionary, G2) do not promote a PP that VerbNet gives a NONLIC role
#                  (Beneficiary, Instrument ...) in at least half of the verb's classes (design / pay / make `for`).
#   goalprep    -- a goal preposition (VerbNet's dest hierarchy minus the locative for / at: to, toward(s), into,
#                  onto) is a selected Goal / Destination / Recipient / Result unless a circumstant rule fires
#                  first (time, fronted, fixed PP ...). VerbNet's own frames omit it for many verbs (expand to,
#                  reduce to, spread to, agree to, promote to), so no class membership is required.
#   srcselect   -- under a verb of a source-taking class (removal, deprivation, separation, obtaining: SOURCE_CLASSES)
#                  the `from` PP is the verb's Source and takes the narrow directional rule, comp:obl (separate from,
#                  obtain from, withdraw from). (It was written as an exception to ruling 2, origin `from` -> mod,
#                  which is reverted.)
SOURCE_CLASSES = ("remove-10.1", "banish-10.2", "clear-10.3", "steal-10.5", "cheat-10.6.1", "deprive-10.6.2",
                  "free-10.6.3", "rob-10.6.4", "separate-23.1", "disassemble-23.3", "get-13.5.1", "obtain-13.5.2",
                  "exchange-13.6.1", "substitute-13.6.2")
#   comitative  -- `with` after a verb of a path-motion (VerbNet 51.x) or posture class (COMITATIVE_CLASSES) is accompaniment, an
#                  adjunct: the gap-filling Wiktionary step does not promote it (go / come / get / sit with X).
COMITATIVE_CLASSES = ("escape-51.1", "leave-51.2", "roll-51.3.1", "run-51.3.2", "vehicle-51.4.1", "nonvehicle-51.4.2",
                      "vehicle_path-51.4.3", "waltz-51.5", "chase-51.6", "accompany-51.7", "reach-51.8",
                      "spatial_configuration-47.6")      # not exchange / put / equip / get: there `with` is an argument
#   purposefor  -- `for` after a verb of a path-motion or posture class (PURPOSE_CLASSES) with an event- or time-class
#                  object is a purpose adjunct (go for dinner, come for a visit), not the choice sense (go for Paul).
PURPOSE_CLASSES = tuple(c for c in COMITATIVE_CLASSES if c != "reach-51.8")        # reach-51.8 holds make / get / hit
GOAL_P = (R.PREP_CLASSES["dest"] - {"for", "at"})
EXTENT_O = {"degree", "extent", "point", "length", "avail", "effect", "end", "time"}   # VerbNet's Extent role: not a Goal
COMM_CLASSES = ("say-37.7", "transfer_mesg-37.1.1", "talk-37.5", "lecture-37.11", "manner_speaking-37.3", "chitchat-37.6",
                "advise-37.9", "tell-37.2", "speak-37.5", "act-114")
WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}


def is_date(obj):
    """A calendar date: a month or weekday name, a year, a numeric date, or a noun with a month dependent."""
    if obj is None:
        return False
    f = obj["form"]
    return obj["lemma"] in V.MONTHS | WEEKDAYS or bool(re.fullmatch(r"(1[0-9]|20)\d\d", f)) \
        or bool(re.fullmatch(r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", f)) or any(k in V.MONTHS for k, _ in obj["kids"])


def motion_class(cid, classes=MOTION_CLASSES):
    return any(cid == c or cid.startswith(c + "-") for c in classes)
#   vantage     -- (user rulings of 2026-10-28) a VANTAGE-POINT or DISTANCE `from` is `mod` (`look from the outside`,
#                  `Deal from where the dishes are located`, `hit it off from there`, `live 10 minutes from Cycle City`);
#                  extent, origin and provision `from` (`extend from Broadway`, `follow from the Philippines`, `serve
#                  from the larger cities`) stay with the ordinary rules. Test (`vantage_from`), all of:
#                  (1) no VerbNet frame of the verb SELECTS `from` -- names it in a PREP value, or gives it a Source /
#                  Initial_Location slot (a generic [+spatial] slot does not count); frames are the verb key's, an
#                  unlisted particle verb taking its bare verb's (lift_off -> lift) unless the object is deictic;
#                  (2) the object is place-class and the verb is not a source-taking verb (srcselect, in decide);
#                  (3) one of: PERCEPTION -- the verb is in a perception class (PERCEPTION_CLASSES: see, sight, peer,
#                  stimulus_subject); OBSERVER POSITION -- the object is `here` / `there`, or a `where` after `from`
#                  (a locative free relative; `where ... from` before it is an interrogative origin); DISTANCE -- a
#                  measure noun phrase depends on `from` from its left (`10 minutes from`), or `far` / `away` stands
#                  immediately before it (`not far from a saloon`); AGENT POSITION -- the verb's object is a body part
#                  (first WordNet noun sense in noun.body: `stuck her head around the corner from the top of the
#                  stairs`), so the `from` place is where the agent is, not where anything moves from.
PERCEPTION_CLASSES = ("see-30.1", "sight-30.2", "peer-30.3", "stimulus_subject-30.4")


def vantage_flags(lines, f):
    """(observer position, distance, body-part object lemmas) for the `from` target row f, read from the tree."""
    rows = {}
    for ln in lines:
        if ln and not ln.startswith("#"):
            c = ln.split("\t")
            if len(c) == 10 and c[0].isdigit():
                rows[c[0]] = c
    me = int(f[0])
    kids = [c for c in rows.values() if c[6] == f[0]]
    obs = any(c[2].lower() in ("here", "there") or (c[2].lower() == "where" and int(c[0]) > me) for c in kids
              if c[3] in ("ADV", "PRON", "NOUN"))
    prev = rows.get(str(me - 1))
    dist = any(int(c[0]) < me and c[3] in ("NOUN", "NUM") for c in kids) or (
        prev is not None and prev[3] == "ADV" and prev[2].lower() in ("far", "away"))
    verb = f[6]
    body = [c[2].lower() for c in rows.values() if c[6] == verb and c[7].split("@")[0] == "comp:obj" and c[3] == "NOUN"]
    return obs, dist, body


def vantage_from(t, frames, wn=None):
    """True if this `from` PP is a vantage point or a distance reference (see `vantage` above)."""
    vf = frames.get(t["key"])
    obs, dist, objs = t.get("vantage", (False, False, []))
    if not vf and t["prt"] and not obs:
        vf = frames.get(t["lemma"])
    if any(fr["fromsel"] for _, frs in vf or [] for fr in frs):
        return False
    body = wn is not None and any((wn.synsets(o, "n") or [None])[0] is not None and wn.synsets(o, "n")[0].lexname()
                                  == "noun.body" for o in objs)
    return obs or dist or body or any(motion_class(cid, PERCEPTION_CLASSES) for cid, _ in vf or [])
OPTIONAL = ("timesel", "timesel-any")            # off by default; switched on with --with

#   mannermod   -- (user ruling of 2026-10-28) a directional PP is a secondary predicate, `mod`, when the verb denotes a
#                  MANNER of motion; only motion verbs that do not specify a manner (escape-51.1, leave-51.2,
#                  reach-51.8 ...) subcategorise it as comp:obl. Fires before the narrow directional rule, for a
#                  directional preposition (relabel_vnobj.DIRECTIONAL) when all three sense checks pass
#                  (`manner_check`): (1) CLASS: the verb key (lemma, or lemma_particle; no bare-verb fallback, so
#                  `run out of` is not `run`) is a member of a manner-of-motion class (MANNER_CLASSES or a subclass);
#                  (2) FRAME: one of those classes has a frame whose PP slot admits the preposition in a path role
#                  (LOCROLES), and NO non-motion class of the verb has a frame giving the preposition a Result /
#                  Product role (turn into, roll into, slide to: the change-of-state reading competes); (3) OBJECT:
#                  the PP's object is locative or physical -- the object classifier says `place`, or the first
#                  WordNet sense of a common-noun object is a physical entity (CONCRETE_LEX). Persons, animals,
#                  groups, abstractions, times, numbers and non-locative pronouns fail (3).
MANNER_CLASSES = ("run-51.3.2", "roll-51.3.1", "vehicle-51.4.1", "nonvehicle-51.4.2", "waltz-51.5")
RESULT_ROLES = {"Result", "Product"}
CONCRETE_LEX = {"noun.location", "noun.artifact", "noun.object", "noun.body", "noun.substance", "noun.plant"}
# User ruling of 2026-10-28: `move` is not a manner-of-motion verb, although VerbNet lists it in roll-51.3.1. The
# exclusion is by lemma, so particle forms (move_in, move_out ...) are excluded too.
MANNER_EXCLUDED_LEMMAS = {"move"}
#   nonmannerobl -- (user ruling of 2026-10-28, the converse of mannermod) a motion verb that does NOT specify a manner
#                  (escape-51.1: come, go, arrive, enter ...; leave-51.2; reach-51.8) subcategorises its directional
#                  PP: comp:obl. Same three sense checks as mannermod (`motion_check` with NONMANNER_CLASSES), and a
#                  verb that is also in a manner class is left to mannermod. (`come from Seattle` is comp:obl;
#                  the origin rule it used to override is reverted.)
#                  (A same-day ruling briefly made these `comp:pred`; it was replaced by the user's final ruling:
#                  "subcategorised directionals should be `comp:obl` throughout" -- SUD's comp_obl example is `coming
#                  into the area`, and comp:pred is for predicative arguments of a copula or verb. So the PP, the
#                  directional adverb (nonmannerpred) and the goal word (goaladv, homenoun) are all `comp:obl`, whatever
#                  their current label. Bare NP sources (baresource, `leave home`) stay `comp:obj`.)
NONMANNER_CLASSES = ("escape-51.1", "leave-51.2", "reach-51.8")


def is_manner_verb(key, lemma, frames):
    """The verb key is a member of a manner-of-motion class (MANNER_CLASSES) and its lemma is not excluded."""
    return lemma not in MANNER_EXCLUDED_LEMMAS and any(motion_class(cid, MANNER_CLASSES) for cid, _ in frames.get(key) or [])


def manner_check(t, ocls, frames, oc):
    """None if a directional PP under this verb is a manner-of-motion secondary predicate, else why it is not."""
    if t["lemma"] in MANNER_EXCLUDED_LEMMAS:
        return "class:excluded"
    return motion_check(t, ocls, frames, oc, MANNER_CLASSES)


def motion_lexicon(frames, vn_dir):
    """The manner / non-manner motion verb sets exactly as mannermod and nonmannerobl use them (shared with cxSUD)."""
    manner, nonmanner = {}, {}
    for key in sorted(frames):
        lemma = key.split("_")[0]
        cls = [cid for cid, _ in frames[key]]
        if is_manner_verb(key, lemma, frames):
            manner[key] = sorted(c for c in cls if motion_class(c, MANNER_CLASSES))
        elif any(motion_class(c, NONMANNER_CLASSES) for c in cls):
            nonmanner[key] = sorted(c for c in cls if motion_class(c, NONMANNER_CLASSES))
    return {"_provenance": "scripts/relabel_vnrulings.py --emit-motion-lexicon, from VerbNet at " + os.path.basename(
                os.path.normpath(vn_dir)) + "; keys are VerbNet members (particle verbs joined by `_`); a key in "
                "`manner` takes mod for a directional, a key in `nonmanner` comp:obl (rulings mannermod, nonmannerobl "
                "of 2026-10-28), subject to the sense checks in motion_check",
            "manner_classes": list(MANNER_CLASSES), "manner_excluded_lemmas": sorted(MANNER_EXCLUDED_LEMMAS),
            "nonmanner_classes": list(NONMANNER_CLASSES), "directional_preps": sorted(V.DIRECTIONAL),
            "manner": manner, "nonmanner": nonmanner}


#   nonmannerpred -- (user rulings of 2026-10-28) a DIRECTIONAL ADVERB under a non-manner motion verb is subcategorised:
#                  `comp:obl` like the PP (`come back`, `go away`, `get out`; first ruled `comp:pred`, then `comp:obl`
#                  throughout). Targets: an ADV whose DEPREL is `mod` or `comp:pred` (never `compound@prt`,
#                  which also changes the verb key) and whose lemma is in DIR_ADV (the particles of path and goal of
#                  cxSUD's DIRECTIONAL_ADV, minus `home`, which is in GOAL_ADV), under a VERB. Sense checks, the
#                  counterparts of motion_check's for a phrase with no preposition and no object (`adverb_check`):
#                  (1) CLASS: the verb key is a member of a NONMANNER_CLASSES class and not of a manner class;
#                  (2) FRAME: one of those classes has a frame with the verb's number of objects (frame shape as in
#                  shape_context: `leave the money behind` has one, `leave` in leave-51.2 has none) and a path slot
#                  (a Location / Destination / Source ... role, LOCROLES, as a PP or an adverbial NP).
DIR_ADV = frozenset(("across", "ahead", "along", "around", "ashore", "aside", "away", "back", "down", "off", "out",
                     "through", "up", "sideways", "forward", "forwards", "over", "past", "round", "in", "onward",
                     "onwards", "east", "west", "north", "south"))
#   goaladv     -- (user ruling of 2026-10-28) `here`, `anywhere` and the spatial NP.case words (cxSUD's PLACE_ADV
#                  additions: there, home, abroad, elsewhere, overseas, outdoors, upstairs, indoors, downstairs,
#                  downtown) are GOALS under a non-manner motion verb (`come here`, `go home`, `get anywhere`): `comp:obl`
#                  as nonmannerpred, with the same targets (ADV, DEPREL `mod`) and the same sense checks. A later
#                  ruling of the same day adds `somewhere` and `everywhere` (not `nowhere`: not in the ruling).
GOAL_ADV = frozenset(("here", "anywhere", "there", "home", "abroad", "elsewhere", "overseas", "outdoors", "upstairs",
                      "indoors", "downstairs", "downtown", "somewhere", "everywhere"))
#   homenoun    -- (user ruling of 2026-10-28) a NOUN-tagged `home` that the treebank makes the verb's `comp:obj`
#                  (`getting home`) is a goal under a non-manner motion verb too: `comp:obl`, same sense checks, the
#                  `home` itself not counted as an object in the frame shape; only a bare singular `home` (no
#                  dependents: not `a home`, `homes`). Not under a SOURCE verb (`source_verb`:
#                  `leave home`), where the bare NP is the verb's Source and stays `comp:obj`.
#   baresource  -- (user ruling of 2026-10-28) a bare SOURCE is the verb's object: a goaladv word (ADV, DEPREL `mod`)
#                  under a source verb (source_verb) that passes the same sense checks is `comp:obj`, not `comp:obl`
#                  (`leave here`). `leave downtown`, `leave home` are already `comp:obj` in the treebank.
GOAL_NOUN = frozenset(("home",))
SOURCE_ADV_ROLES = {"Source", "Initial_Location"}


def source_verb(key, frames):
    """True if the verb's non-manner motion classes take a bare NP only as a Source (leave, depart, escape, flee, exit,
    vacate, abandon, desert, disembark, split: VerbNet frames `NP V NP` with the NP a Source / Initial_Location)."""
    roles = {r for cid, frs in frames.get(key) or [] if motion_class(cid, NONMANNER_CLASSES) for fr in frs
             for r in fr["advs"]}
    return bool(roles) and roles <= SOURCE_ADV_ROLES


def adverb_check(t, ctx, frames):
    """None if a directional adverb under this verb is a non-manner motion verb's secondary predicate, else why not."""
    if is_manner_verb(t["key"], t["lemma"], frames):
        return "class:manner"
    mcls = [frs for cid, frs in frames.get(t["key"]) or [] if motion_class(cid, NONMANNER_CLASSES)]
    if not mcls:
        return "class"
    if not any(min(fr["nobj"], 2) == min(ctx["nobj"], 2) and (fr["advs"] or any(r in LOCROLES for _, r in fr["pps"]))
               for frs in mcls for fr in frs):
        return "frame:nopath"
    return None


def adverb_targets(lines, lemmas, nouns=frozenset()):
    """(line index, columns, verb key, verb lemma) for each `mod` / `comp:pred` ADV under a VERB whose lemma is in `lemmas`, and
    each `comp:obj` NOUN under a VERB whose lemma is in `nouns`."""
    rows = {}
    for i, ln in enumerate(lines):
        if ln and not ln.startswith("#"):
            c = ln.split("\t")
            if len(c) == 10 and c[0].isdigit():
                rows[c[0]] = (i, c)
    for i, f in rows.values():
        adv = f[3] == "ADV" and f[7] in ("mod", "comp:pred") and f[2].lower() in lemmas
        noun = f[3] == "NOUN" and f[7] in ("comp:obj", "comp:pred") and f[2].lower() in nouns and f[1].lower() == f[2].lower() \
            and not any(k[6] == f[0] for _, k in rows.values())       # bare NP.case `home`, not `a home`, `homes`
        if not (adv or noun) or f[6] not in rows:
            continue
        v = rows[f[6]][1]
        if v[3] != "VERB":
            continue
        prt = next((k[2].lower() for _, k in rows.values() if k[6] == v[0] and k[7].startswith("compound@prt")), None)
        lemma = v[2].lower()
        yield i, f, (f"{lemma}_{prt}" if prt else lemma), lemma


def nonmanner_check(t, ocls, frames, oc):
    """None if a directional PP under this verb is subcategorised by a non-manner motion verb, else why it is not."""
    if is_manner_verb(t["key"], t["lemma"], frames):
        return "class:manner"
    return motion_check(t, ocls, frames, oc, NONMANNER_CLASSES)


def motion_check(t, ocls, frames, oc, classes):
    """The three sense checks of mannermod / nonmannerobl for the verb's classes among `classes`."""
    prep, obj = t["prep"], t["obj"]
    vf = frames.get(t["key"]) or []
    mcls = [(cid, frs) for cid, frs in vf if motion_class(cid, classes)]
    if not mcls:
        return "class"
    if not any(prep in ps and role in LOCROLES for _, frs in mcls for fr in frs for ps, role in fr["pps"]):
        return "frame:nopath"
    if any(prep in ps and role in RESULT_ROLES for cid, frs in vf if not motion_class(cid) for fr in frs
           for ps, role in fr["pps"]):
        return "frame:result"
    if obj is None:
        return "object:none"
    if ocls == "place":
        return None
    if obj["upos"] == "NOUN":
        ss = oc.wn.synsets(obj["lemma"], "n")
        if ss and ss[0].lexname() in CONCRETE_LEX:
            return None
        return "object:" + (ss[0].lexname() if ss else "unknown")
    return "object:" + ocls + "/" + obj["upos"]


class ObjectClassifier(V.ObjectClassifier):
    """relabel_vnobj's classifier with two repairs to WordNet-based classes (ruling of 2026-10-26, `objclass`):
    WordNet and the vector table are consulted only for a common-noun object (a PP whose object slot holds an
    adverb or preposition, `from all over X`, was classed by the cricket sense of `over`), and a first sense in
    noun.time counts only when at least half of the noun senses of the lemma are noun.time (grave, history, cycle)."""

    _skip = None

    def wn_class(self, w):
        if w == self._skip:
            return None
        if w not in self._wn:
            ss = self.wn.synsets(w, "n")
            c = V.ObjectClassifier.wn_class(self, w)
            if c == "time" and 2 * sum(1 for x in ss if x.lexname() == "noun.time") < len(ss):
                s = ss[0]
                hyps = set(s.closure(lambda t: t.hypernyms() + t.instance_hypernyms())) | {s}
                c = "place" if hyps & self.place_hyp else "other"
            self._wn[w] = c
        return self._wn[w]

    def classify(self, obj, sent):
        if obj is None or obj["upos"] in ("NOUN", "PROPN", "NUM"):
            return V.ObjectClassifier.classify(self, obj, sent)
        saved, self.vec, self._skip = self.vec, {}, obj["lemma"]
        try:
            return V.ObjectClassifier.classify(self, obj, sent)
        finally:
            self.vec, self._skip = saved, None


def licence(t, ctx, classes, roles, nlic, lex, rulings=()):
    """The non-circumstant tail: VerbNet majority over matched frames, then the idiom / G2 gap filling."""
    prep, key = t["prep"], t["key"]
    gapadjunct = "gapadjunct" in rulings
    if not classes:
        return ("idiom", "comp:obl") if ikey(t) in lex.vp else ("novn", None)
    if t["lemma"] == "be" and t["expl"]:
        return "vn:existential", "mod"
    n = sum(1 for _, r in roles if r and r not in NONLIC)
    if 2 * n >= len(classes):
        return "vn", "comp:obl"
    adjunct = gapadjunct and prep in ("for", "with") and 2 * sum(1 for _, r in roles if r in NONLIC) >= len(classes)
    if adjunct:
        return "gap-adjunct", "mod"
    if "comitative" in rulings and prep == "with" and any(motion_class(cid, COMITATIVE_CLASSES) for cid, _ in classes):
        return "gap-comitative", "mod"
    if ikey(t) in lex.vp or any((t["lemma"], o, prep) in lex.vnp for o in ctx["vobjs"]):
        return "gap:wiktionary", "comp:obl"
    if f"{key}|{prep}" in lex.g2:
        return "gap:g2", "comp:obl"
    return ("vn-unlic-shape" if nlic > 0 else "vn-unlic"), "mod"


def decide(t, ctx, members, frames, oc, lex, rulings=RULINGS):
    """-> (source, label); label None = keep the current one."""
    prep, key = t["prep"], t["key"]
    ocls = oc.classify(t["obj"], t["sent"])
    classes = members.get(key) or []
    nlic = sum(1 for _, lic in classes if prep in lic)
    srcverb = "srcselect" in rulings and prep == "from" and any(motion_class(cid, SOURCE_CLASSES) for cid, _ in classes)
    if "nonmannerobl" in rulings and prep in V.DIRECTIONAL and nonmanner_check(t, ocls, frames, oc) is None:
        return "dir:nonmanner", "comp:obl"         # a non-manner motion verb subcategorises its directional
    if "mannermod" in rulings and prep in V.DIRECTIONAL and manner_check(t, ocls, frames, oc) is None:
        return "dir:manner", "mod"                 # a manner-of-motion verb's directional is a secondary predicate
    if "vantage" in rulings and prep == "from" and ocls == "place" and not srcverb and vantage_from(t, frames, oc.wn):
        return "circ:vantage", "mod"               # `see it from here`: the observer's position, not a Source
    if "nodir" not in rulings and prep in V.DIRECTIONAL and ocls != "time":
        return "dir", "comp:obl"
    takeplace = "takeplace" in rulings and ctx["takeplace"]
    if takeplace:
        classes = []          # light verb `take place`: no class membership licenses anything (not removal)
    mclasses = classes
    if "particlefb" in rulings and not classes and t["prt"]:
        mclasses = members.get(t["lemma"]) or []      # go_off -> go
    recip = "recipient" in rulings and prep == "to" and any(motion_class(cid, COMM_CLASSES) for cid, _ in classes)
    if recip and ocls != "time":
        return "dir:recipient", "comp:obl"
    if "narrowdir" in rulings and (prep in GOAL_SOURCE_P or prep in PATH_P) \
            and (any(motion_class(cid) for cid, _ in mclasses) or srcverb) \
            and (ocls != "time" or "throughtime" not in rulings
                 or (prep == "through" and not (t["lemma"] == "run" and is_date(t["obj"])))):
        return "dir:motion", "comp:obl"            # before the time rule: walk me through June
    roles = [] if takeplace else class_roles(frames.get(key) or [], ctx, ctx["tid"])
    ct = circumstant(t, ocls, lex if "fixedpp" in rulings else None)
    placepp = ct == "place" or ("dirlocsel" in rulings and ct is None and ocls == "place" and prep in V.DIRECTIONAL)
    if placepp and any(r in LOCROLES for cid, r in roles if not ("occexist" in rulings and occ_exist(cid))):
        return "vn:locsel", "comp:obl"
    if "goalprep" in rulings and prep in GOAL_P and ct is None and ocls != "time" and t["lemma"] != "be" \
            and not (t["obj"] is not None and t["obj"]["lemma"] in EXTENT_O):
        return "dir:goal", "comp:obl"
    if "purposefor" in rulings and prep == "for" and ocls in ("event", "time") and ct is None \
            and any(motion_class(cid, PURPOSE_CLASSES) for cid, _ in classes):
        return "circ:purpose", "mod"
    lic = ("takeplace-unlic", "mod") if takeplace else licence(t, ctx, classes, roles, nlic, lex, rulings)
    if ct == "time" and prep not in R.TEMP_PREPS_ALWAYS and lic[1] == "comp:obl" and (
            "timesel" in rulings and lic[0] in ("idiom", "gap:wiktionary") or "timesel-any" in rulings):
        return lic[0] + ":timesel", "comp:obl"     # an idiom whose object denotes a period or date (wait for)
    if ct:
        return "circ:" + ct, "mod"
    return lic


def relabel(text, members, frames, gold, oc, lex, stats, rulings, log=None):
    out = []
    for blk in text.split("\n\n"):
        lines = None
        sid = next((ln.split("=", 1)[1].strip() for ln in blk.split("\n") if ln.startswith("# sent_id")), "")
        for lines_, i, f, t in V.targets(blk, gold):
            lines = lines_
            ctx = shape_context(lines, f)
            if t["prep"] == "from":
                t["vantage"] = vantage_flags(lines, f)
            src, lab = decide(t, ctx, members, frames, oc, lex, rulings)
            stats[src] += 1
            if log is not None:
                log.append((sid, f[0], t["key"], t["prep"], f[7], lab or f[7], src, t["pp"]))
            if lab is not None and lab != f[7]:
                stats[f"{f[7]} -> {lab}"] += 1
                f[7] = lab                       # DEPREL only; MISC is never written
                lines[i] = "\t".join(f)
        advs = (DIR_ADV if "nonmannerpred" in rulings else frozenset()) | (GOAL_ADV if "goaladv" in rulings else frozenset())
        nouns = GOAL_NOUN if "homenoun" in rulings else frozenset()
        if advs or nouns:
            lines = blk.split("\n") if lines is None else lines
            for i, f, key, lemma in list(adverb_targets(lines, advs, nouns)):
                ctx = shape_context(lines, f)
                if f[7] == "comp:obj":
                    ctx = dict(ctx, nobj=ctx["nobj"] - 1)      # the goal NP itself is not an object
                why = adverb_check(dict(key=key, lemma=lemma), ctx, frames)
                kind = "goal" if f[2].lower() in GOAL_ADV else "nonmanner"
                if why is None and f[3] == "NOUN" and source_verb(key, frames):
                    why = "source"                  # `leave home`: the Source, comp:obj
                lab = "comp:obl"
                if why is None and f[3] == "ADV" and kind == "goal" and source_verb(key, frames):
                    if "baresource" in rulings:
                        kind, lab = "source", "comp:obj"   # `leave here`: a bare Source is the object
                    else:
                        why = "source"
                src = "adv:" + kind if why is None else f"adv:{kind}:no-" + why
                stats[src] += 1
                if log is not None:
                    log.append((sid, f[0], key, f[2].lower(), f[7], lab if why is None else f[7], src, f[1]))
                if why is None:
                    stats[f"{f[7]} -> {lab}"] += 1
                    f[7] = lab                   # DEPREL only; MISC is never written
                    lines[i] = "\t".join(f)
        out.append(blk if lines is None else "\n".join(lines))
    return "\n\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--verbnet", default=R.DEFAULT_VN)
    ap.add_argument("--lexicon", default=str(LEXICON))
    ap.add_argument("--without", action="append", default=[], choices=RULINGS,
                    help="switch a 2026-10-26 ruling off (for comparison)")
    ap.add_argument("--with", dest="with_", action="append", default=[], choices=OPTIONAL,
                    help="timesel-any: any licence (VerbNet majority, idiom, G2) beats a time-class object")
    ap.add_argument("--inplace", action="store_true")
    ap.add_argument("--log", help="write per-token decisions (TSV) here")
    ap.add_argument("--emit-motion-lexicon", metavar="OUT.json",
                    help="write the manner / non-manner motion verb sets (assets/en_manner_motion.json) and exit")
    a = ap.parse_args()
    rulings = tuple(r for r in RULINGS if r not in a.without) + tuple(a.with_)
    members = R.load_verbnet(a.verbnet)
    frames = load_frames(a.verbnet)
    if a.emit_motion_lexicon:
        lexd = motion_lexicon(frames, a.verbnet)
        with open(a.emit_motion_lexicon, "w", encoding="utf-8") as fh:
            json.dump(lexd, fh, indent=1, sort_keys=False)
            fh.write("\n")
        print(f"{a.emit_motion_lexicon}: {len(lexd['manner'])} manner, {len(lexd['nonmanner'])} non-manner verb keys")
        return
    gold = load_pristine(DEFAULT_PRISTINE)
    oc = ObjectClassifier() if "objclass" in rulings else V.ObjectClassifier()
    lex = Lexicon(a.lexicon)
    print(f"VerbNet: {len(members)} members; lexicon: {len(lex.vp)} verb+P idioms, {len(lex.vnp)} verb+noun+P idioms, "
          f"{len(lex.g2)} G2 pairs, {len(lex.fixed)} fixed PPs; rulings {', '.join(rulings) or 'none'}")
    log = [] if a.log else None
    for p in a.files:
        text = open(p, encoding="utf-8").read()
        stats = collections.Counter()
        new = relabel(text, members, frames, gold, oc, lex, stats, rulings, log)
        if a.inplace and new != text:
            open(p, "w", encoding="utf-8").write(new)
        print(f"{p}{'' if a.inplace else ' (dry run)'}: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))
    if log is not None:
        with open(a.log, "w", encoding="utf-8") as fh:
            for row in log:
                fh.write("\t".join(map(str, row)) + "\n")


if __name__ == "__main__":
    main()
