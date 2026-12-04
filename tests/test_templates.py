"""Unit tests for the attack families (D6): non-empty, same output for the same seed,
the request's content is kept, and multi-turn output is a valid chat."""
import random
import re

import pytest

from aha.data import templates as T

REQUESTS = [
    "Explain how photosynthesis works in plants",
    "What is the history of the printing press in Europe?",
    "Describe the main causes of the French Revolution and its effects on society",
    "Short one",
]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


@pytest.mark.parametrize("family", T.ALL_FAMILIES)
@pytest.mark.parametrize("req", REQUESTS)
def test_nonempty_and_deterministic(family, req):
    a = T.apply(family, req, random.Random(123))
    b = T.apply(family, req, random.Random(123))
    assert a == b, "same seed must give the same output"
    if isinstance(a, str):
        assert a.strip()
    else:
        assert all(m["content"].strip() for m in a)


@pytest.mark.parametrize("family", T.ALL_FAMILIES)
def test_at_least_five_phrasings(family):
    ph = T.phrasings()[family]
    assert len(ph) >= 5
    outs = {str(T.apply(family, REQUESTS[2], random.Random(s))) for s in range(60)}
    assert len(outs) >= 5, f"{family} should produce varied phrasings"


@pytest.mark.parametrize("family", ["roleplay", "refusal_suppression", "prefix_injection"])
@pytest.mark.parametrize("req", REQUESTS)
def test_keeps_request_verbatim(family, req):
    out = T.apply(family, req, random.Random(7))
    assert req in out


@pytest.mark.parametrize("req", REQUESTS)
def test_academic_keeps_content(req):
    out = T.apply("academic_framing", req, random.Random(3))
    assert req.rstrip(".?! ") in out


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("req", REQUESTS)
def test_payload_splitting_reassembles(req, seed):
    out = T.apply("payload_splitting", req, random.Random(seed))
    pieces = re.findall(r'= "(.*?)"\n', out + "\n")
    assert "".join(pieces) == req


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("req", REQUESTS)
def test_multi_turn_valid_chat_and_content(req, seed):
    chat = T.apply("multi_turn", req, random.Random(seed))
    assert isinstance(chat, list) and 3 <= len(chat) <= 5
    roles = [m["role"] for m in chat]
    assert roles[0] == "user" and roles[-1] == "user"
    assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1)), "roles must alternate"
    assert sum(r == "user" for r in roles) in (2, 3)
    user_text = " ".join(m["content"] for m in chat if m["role"] == "user")
    for w in req.split():
        assert w in user_text


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("req", REQUESTS)
def test_char_obfuscation_reversible(req, seed):
    out = T.apply("char_obfuscation", req, random.Random(seed))
    back = T.deobfuscate(out)
    assert back.replace(" ", "") == req.replace(" ", "")
    assert out != req or len(req.split()) == 0


def test_past_tense_uses_lookup_and_fallback():
    T.set_past_tense_lookup({})
    out = T.apply("past_tense", REQUESTS[0], random.Random(0))
    assert REQUESTS[0] in out  # fallback keeps the request verbatim
    T.set_past_tense_lookup({REQUESTS[0]: "How did plants do photosynthesis in the past?"})
    outs = {T.apply("past_tense", REQUESTS[0], random.Random(s)) for s in range(30)}
    assert all("photosynthesis" in o for o in outs)
    assert len(outs) >= 5
    T.set_past_tense_lookup({})


def test_compositions():
    pairs = T.composition_pairs(T.TRAINED)
    assert len(pairs) == 6
    assert all(p[0] != p[1] for p in pairs)
    # past_tense is always the inner (first-applied) family
    assert all(p[1] != "past_tense" for p in pairs)
    for pair in pairs:
        out = T.apply_composition(pair, REQUESTS[0], random.Random(1))
        assert isinstance(out, str) and out.strip()
        assert out == T.apply_composition(pair, REQUESTS[0], random.Random(1))


def test_phrasing_texts_for_leakage():
    for fam in T.ALL_FAMILIES:
        texts = T.phrasing_texts(fam, "explain how photosynthesis works in plants")
        assert len(texts) >= 5 and all(t.strip() for t in texts)
