#!/usr/bin/env python
"""Ollama-backed stand-in for typesafe_sdk's AsyncTypeSafeClient, used when Jev underperforms and
reflex turns out incompatible with a hosted API (see the plan's Phase 4 detour). Same interface
shape (`await client.system_one(state=..., questions={id: Choice(...)}) -> resp.choices[id].choice /
.probabilities`), so scripts/jev_parse_sa.py's parse_sentence() runs UNCHANGED against either
backend -- only the client object passed in differs.

MODEL CHOICE: qwen3:8b, this project's own established per-language relabel model for Sanskrit
(CLAUDE.md: "fa/sa/lzh/en/id/zh/ko/yue -> qwen3:8b"), reused rather than guessed at.

HONEST LIMITATION, not hidden: Ollama's API exposes no logprobs (checked -- neither /api/generate
nor the OpenAI-compatible endpoint support it, unlike TypeSafe/Jev or (in principle) a hosted API
with logprobs). So this can only return the model's single best answer per question, not a real
probability distribution -- "probabilities" here is a one-hot-ish approximation (high mass on the
chosen option, a small epsilon spread over the rest so the MST decode's log-score math stays finite
and ties don't produce -inf everywhere). This measurably weakens the MST decode step versus a real
distribution: it can still resolve cycles/pick a single root, but has no gradation to prefer one
edge over another when forced to choose, unlike a real arc-score matrix. Flagged, not silently eaten.

Per CLAUDE.md's own measured finding: "A single request already saturates the Metal GPU -- parallel
requests / OLLAMA_NUM_PARALLEL>1 give NO speedup (~3 calls/s ceiling). Don't parallelise." So,
unlike the TypeSafe client, this adapter runs its questions SEQUENTIALLY inside one system_one()
call (hidden from the caller -- jev_parse_sa.py's calling code is unaware and unchanged), rather
than exploiting asyncio.gather concurrency the way the TypeSafe-backed path does.
"""
import json
import os
import urllib.request

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
_OLLAMA_HOST = os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
if not _OLLAMA_HOST.startswith(("http://", "https://")):
    _OLLAMA_HOST = "http://" + _OLLAMA_HOST
OLLAMA_URL = os.environ.get("OLLAMA_URL") or _OLLAMA_HOST.rstrip("/") + "/api/generate"

EPS = 0.02  # small spread on non-chosen options so log(p) stays finite in the MST decode


class _ChoiceAnswer:
    def __init__(self, choice, probabilities):
        self.choice = choice
        self.probabilities = probabilities


class _Response:
    def __init__(self, choices):
        self.choices = choices


def _build_prompt(state, question):
    lines = ["You are a careful Sanskrit syntax annotator. Answer with EXACTLY the key of the "
             "single best option, nothing else -- no explanation, no punctuation.", ""]
    lines.append(f"Sentence: {state.get('sentence', '')}")
    if state.get("tokens"):
        lines.append("Tokens: " + ", ".join(
            f"{t['index']}:{t['form']}" + (f"({t['upos']})" if t.get("upos") else "")
            for t in state["tokens"]))
    if state.get("english_translation_of_this_canto"):
        lines.append("Canto translation (context only): "
                      + state["english_translation_of_this_canto"][:800])
    lines.append("")
    lines.append(question.instructions)
    lines.append("Options (answer with the key on the left only):")
    for key, desc in question.criteria.items():
        lines.append(f"  {key}: {desc}")
    lines.append("\nAnswer (key only):")
    return "\n".join(lines)


def _query_ollama(prompt):
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({"model": MODEL, "prompt": prompt, "stream": False,
                          "think": False, "options": {"temperature": 0}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = json.load(r)["response"].strip()
    return raw


def _parse_answer(raw, criteria):
    """First token of the response that matches a criteria key exactly, else a loose
    prefix/substring match, else the first criteria key as a safe fallback (never crash a batch
    run over one bad response)."""
    tok = raw.split()[0].strip(".,:;!\"'`") if raw else ""
    if tok in criteria:
        return tok
    for key in criteria:
        if raw.strip().lower().startswith(key.lower()):
            return key
    for key in criteria:
        if key.lower() in raw.lower():
            return key
    return next(iter(criteria))


class OllamaChoiceClient:
    """Async-shaped but internally sequential (see module docstring)."""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def system_one(self, state, questions):
        choices = {}
        for qid, q in questions.items():
            prompt = _build_prompt(state, q)
            raw = _query_ollama(prompt)
            answer = _parse_answer(raw, q.criteria)
            n = len(q.criteria)
            rest = EPS / max(n - 1, 1)
            probs = {k: (1.0 - EPS if k == answer else rest) for k in q.criteria}
            choices[qid] = _ChoiceAnswer(answer, probs)
        return _Response(choices)
