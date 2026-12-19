#!/usr/bin/env python
"""reflex-backed stand-in for typesafe_sdk's AsyncTypeSafeClient -- the REAL alternative to
ollama_choice.py's approximation. Same interface shape (`await client.system_one(state=...,
questions={id: Choice(...)}) -> resp.choices[id].choice / .probabilities`), so
scripts/jev_parse_sa.py's parse_sentence() runs UNCHANGED against this backend too -- only the
client object passed in differs (see scripts/validate_jev_sa.py's --backend switch).

WHAT THIS IS: reflex (https://github.com/kshetrajna12/reflex, `stable` tag) is an open
re-implementation of TypeSafe's System One mechanism on a stock Qwen3.5-4B checkpoint: the state
is prefilled once, each question runs as an isolated branch that can see the state but not other
branches, and the answer is read directly off the branch's next-token logits over the label tokens
(A/B/C...) -- softmax, no decoding, no free text. That is a REAL, model-native probability
distribution over the option keys (temperature-scaled by reflex's own calibration, when a
calibration.json is loaded), not the epsilon-spread one-hot approximation ollama_choice.py has to
fake because Ollama's API exposes no logprobs. This is the whole reason to prefer this backend over
ollama_choice.py: the MST decode in jev_parse_sa.py can genuinely prefer one edge over another
based on model confidence, not just break ties with a flat epsilon.

HOW IT TALKS TO THE MODEL: reflex ships its own server (`reflex-serve`, FastAPI,
`POST /v1/systemone`) whose request/response wire format deliberately mirrors TypeSafe's hosted
API (src/reflex/schema.py: `SystemOneRequest{model, state, questions}` ->
`SystemOneResponse{model, answers, usage}`, where a choice question's answer is
`{choice, probabilities, confidence}`). This module is a thin async httpx client that speaks that
exact wire format -- NOT the vendored `reflex.client.Reflex` class (which is sync, ~15 lines, and
would pull in reflex's full dependency chain -- torch/transformers/peft/flash-linear-attention --
onto the LOCAL dev machine just to make one HTTP call; reflex has no PyPI package, only a git
clone). Reimplementing the documented wire contract directly keeps this repo's local venv free of
a multi-GB GPU stack it will never use locally: the model only ever runs on skmm, behind
`reflex-serve`, reached over the same kind of SSH port-forward this repo already uses for Ollama
(scripts/ollama_tunnel.sh) -- REFLEX_HOST / REFLEX_URL below point at the local end of that tunnel.

TWO REAL LIMITATIONS, not hidden:

  1. reflex's `ChoiceQuestion` caps at 26 options (single-letter readout A-Z; src/reflex/schema.py
     MAX_CHOICE_OPTIONS), unlike typesafe_sdk's much higher cap that jev_parse_sa.py's own
     docstring assumes (255). jev_parse_sa.py's head-choice has one criterion per OTHER token plus
     ROOT, so this backend can only handle sentences up to 26 tokens (comfortably covers the Vedic
     dev sentences validate_jev_sa.py samples with --max-len <= 25; anything longer gets a 422 from
     the server, surfaced as an httpx.HTTPStatusError rather than silently truncated).

  2. reflex's `ChoiceQuestion` also requires >= 2 options -- a real distinction to elicit from the
     model. jev_parse_sa.py's head-choice for a ONE-TOKEN sentence has only "ROOT" as a candidate
     (there is no other token to depend on), which typesafe_sdk/Ollama accept without complaint but
     reflex's server rejects with a 422. There is no real judgment to make in that case anyway --
     see _local_answer() below, which answers a degenerate single-option question locally (p=1.0,
     no model call) rather than sending a vacuous request the server would refuse.
"""
import os

import httpx

REFLEX_MODEL = os.environ.get("REFLEX_MODEL", "reflex-latest")
_REFLEX_HOST = os.environ.get("REFLEX_HOST") or "http://localhost:8010"
if not _REFLEX_HOST.startswith(("http://", "https://")):
    _REFLEX_HOST = "http://" + _REFLEX_HOST
REFLEX_URL = os.environ.get("REFLEX_URL") or _REFLEX_HOST.rstrip("/")
REFLEX_API_KEY = os.environ.get("REFLEX_API_KEY")


class _ChoiceAnswer:
    def __init__(self, choice, probabilities):
        self.choice = choice
        self.probabilities = probabilities


class _Response:
    def __init__(self, choices):
        self.choices = choices


def _question_payload(q):
    """typesafe_sdk.Choice(instructions=..., criteria={...}) -> reflex's ChoiceQuestion JSON."""
    return {"type": "choice", "instructions": q.instructions, "criteria": q.criteria}


def _local_answer(qid, q):
    """A Choice with exactly one option is not a real question (reflex's server refuses it: >= 2
    options required, schema.py MAX/MIN_CHOICE_OPTIONS). Answer it locally with p=1.0 -- there is
    nothing for the model to judge -- rather than sending a request that would 422."""
    (only_key,) = q.criteria.keys()
    return qid, _ChoiceAnswer(only_key, {only_key: 1.0})


class ReflexChoiceClient:
    """Async, one real HTTP round trip per system_one() call (reflex answers every question of
    a request in one forward pass server-side -- see module docstring -- so, unlike
    OllamaChoiceClient, there is no need to serialise questions client-side)."""

    def __init__(self, base_url=None, timeout=120.0):
        self._base_url = base_url or REFLEX_URL
        self._timeout = timeout
        self._client = None

    async def __aenter__(self):
        headers = {"Authorization": f"Bearer {REFLEX_API_KEY}"} if REFLEX_API_KEY else {}
        self._client = httpx.AsyncClient(
            base_url=self._base_url, timeout=self._timeout, headers=headers
        )
        return self

    async def __aexit__(self, *exc):
        await self._client.aclose()
        return False

    async def system_one(self, state, questions):
        choices = dict(
            _local_answer(qid, q) for qid, q in questions.items() if len(q.criteria) < 2
        )
        remote = {qid: q for qid, q in questions.items() if len(q.criteria) >= 2}
        if remote:
            payload = {
                "model": REFLEX_MODEL,
                "state": state,
                "questions": {qid: _question_payload(q) for qid, q in remote.items()},
            }
            r = await self._client.post("/v1/systemone", json=payload)
            r.raise_for_status()
            data = r.json()
            choices.update(
                (qid, _ChoiceAnswer(ans["choice"], ans["probabilities"]))
                for qid, ans in data["answers"].items()
            )
        return _Response(choices)


async def _smoke_test():
    """.venv/bin/python scripts/reflex_choice.py -- requires reflex-serve reachable at REFLEX_URL."""
    from typesafe_sdk import Choice

    async with ReflexChoiceClient() as client:
        resp = await client.system_one(
            state="The sky is blue and the grass is green.",
            questions={
                "color": Choice(
                    instructions="What color is the sky, according to the sentence?",
                    criteria={"blue": "the sky is blue", "green": "the sky is green",
                              "red": "the sky is red"},
                )
            },
        )
    print(resp.choices["color"].choice, resp.choices["color"].probabilities)


if __name__ == "__main__":
    import asyncio

    asyncio.run(_smoke_test())
