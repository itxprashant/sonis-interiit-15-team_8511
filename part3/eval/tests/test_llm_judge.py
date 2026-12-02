"""The LLM judge's pure parts (eval/scoring/llm_judge.py) and its client plumbing, offline."""
import hashlib
import json

import pytest

from eval.generator.const import MODEL
from eval.generator.llm import Client, Fake
from eval.scoring import llm_judge as J

IT = {"id": "x", "pair": "hi-en", "text": "Aapka refund ₹2.5 cr hai. PNR 4521 note karein.",
          "oracle": "आपका refund ढाई करोड़ रुपये है। PNR चार पाँच दो एक note करें।",
          "facts": [{"cls": "MONEY", "surface": "₹2.5 cr", "preferred": "ढाई करोड़ रुपये", "readings": ["ढाई करोड़ रुपये", "two point five crore rupees"],
                      "forbidden": ["rupee sign two point five crore"]},
                 {"cls": "ID", "surface": "4521", "preferred": "चार पाँच दो एक", "readings": ["चार पाँच दो एक", "four five two one"], "forbidden": []}],
          "others": [{"kind": "ABBREVIATION", "surface": "PNR", "preferred": "P N R", "readings": ["P N R"], "forbidden": ["pnr"]}], "names": []}


def test_messages_carry_rules_texts_and_every_span():
    sys_msg, user = (m["content"] for m in J.messages(IT, "OUT TEXT"))
    assert sys_msg.startswith("You judge spoken readings") and "Every character must be read, in order" in sys_msg
    assert "<!--" not in sys_msg and "{rules}" not in sys_msg
    assert IT["text"] in user and IT["oracle"] in user and "output to judge:\nOUT TEXT\n" in user and "Hindi and English" in user
    for n, (_, _, s) in enumerate(J.spans_of(IT), 1): assert f"item_{n}: {json.dumps(s['surface'], ensure_ascii=False)}" in user
    assert "item_4" not in user and '"rupee sign two point five crore"' in user


def test_schema_requires_every_item_then_the_reply():
    sc = J.schema(3)
    assert sc["required"] == ["item_1", "item_2", "item_3", "reply"] and list(sc["properties"]) == sc["required"]
    assert sc["additionalProperties"] is False and sc["properties"]["item_2"]["additionalProperties"] is False
    assert list(sc["properties"]["item_1"]["properties"]) == ["said_as", "verdict"]          # the copied words come before the verdict
    assert sc["properties"]["item_1"]["properties"]["verdict"]["enum"] == list(J.SPAN_VERDICTS)
    assert sc["properties"]["reply"]["properties"]["verdict"]["enum"] == ["same", "changed"]
    assert J.schema(0)["required"] == ["reply"]


def test_parse_maps_items_to_spans_and_rejects_bad_answers():
    ans = {"item_1": {"said_as": "ढाई करोड़ रुपये", "verdict": "correct"}, "item_2": {"said_as": "", "verdict": "missing"},
               "item_3": {"said_as": "P N R", "verdict": "correct"}, "reply": {"changes": "", "verdict": "same"}}
    r = J.parse(json.dumps(ans, ensure_ascii=False), IT)
    assert r["spans"][("fact", 0)]["verdict"] == "correct" and r["spans"][("fact", 1)]["verdict"] == "missing"
    assert r["spans"][("other", 0)]["said_as"] == "P N R" and r["reply"]["verdict"] == "same"
    with pytest.raises(ValueError): J.parse(json.dumps(dict(ans, item_2={"said_as": "", "verdict": "fine"})), IT)
    with pytest.raises(ValueError): J.parse(json.dumps({k: v for k, v in ans.items() if k != "item_3"}), IT)
    with pytest.raises(ValueError): J.parse(json.dumps({k: v for k, v in ans.items() if k != "reply"}), IT)
    with pytest.raises(ValueError): J.parse('{"item_1": {"said_as": "ढाई', IT)                   # cut by max_tokens


def test_llm_ok_needs_a_correct_span_in_an_unchanged_reply():
    assert J.llm_ok("correct", "same") and not J.llm_ok("correct", "changed") and not J.llm_ok("not_appendix_b", "same")


def test_cut_drops_the_last_sentence():
    assert J.cut(IT["oracle"]) == "आपका refund ढाई करोड़ रुपये है।"
    assert J.cut("Your booking is confirmed. Thank you!") == "Your booking is confirmed."
    assert J.cut("one sentence only") is None


def test_cache_key_without_schema_is_the_old_key():
    msgs = [{"role": "user", "content": "hi"}]
    old = hashlib.sha1(json.dumps([MODEL, msgs, 10, True], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert Client.key(msgs, 10, True) == old and Client.key(msgs, 10, True, J.schema(1)) != old


def test_fake_backend_round_trips():
    out = "आपका refund ढाई करोड़ रुपये है। PNR P N R note करें।"
    r = J.parse(Fake().chat(J.messages(IT, out), schema=J.schema(3)), IT)
    assert [r["spans"][k]["verdict"] for k in (("fact", 0), ("fact", 1), ("other", 0))] == ["correct", "missing", "correct"]


# ---- judge v2 (opt-in, JUDGE_VERSION=v2) ----

def test_v1_prompt_and_schema_are_unchanged():
    """sha1 of v1 messages + schema(3) for IT, taken from the code before v2 existed: the v1 cache keys must not move"""
    h = hashlib.sha1(json.dumps([J.messages(IT, "OUT"), J.schema(3)], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert h == "996fecd3060780751420850d30b370109175afd7"
    assert J.messages(IT, "OUT") == J.messages(IT, "OUT", version="v1") and J.schema(3) == J.schema(3, "v1")


def test_v2_prompt_names_out_of_pair_and_the_split_reply_verdict():
    sys_msg = J.messages(IT, "OUT", version="v2")[0]["content"]
    assert "out_of_pair" in sys_msg and "- misread:" in sys_msg and "- rewritten:" in sys_msg and "- changed:" not in sys_msg
    assert "{rules}" not in sys_msg and J.messages(IT, "OUT", version="v2")[1] == J.messages(IT, "OUT")[1]     # the user turn is shared


def test_v2_schema_and_parse():
    sc = J.schema(2, "v2")
    assert sc["properties"]["item_1"]["properties"]["verdict"]["enum"] == list(J.SPAN_VERDICTS) + ["out_of_pair"]
    assert sc["properties"]["reply"]["properties"]["verdict"]["enum"] == ["same", "misread", "rewritten"]
    ans = {"item_1": {"said_as": "ढाई करोड़", "verdict": "out_of_pair"}, "item_2": {"said_as": "four five two one", "verdict": "correct"},
               "item_3": {"said_as": "P N R", "verdict": "correct"}, "reply": {"changes": "Jn. as zone", "verdict": "misread"}}
    r = J.parse(json.dumps(ans, ensure_ascii=False), IT, "v2")
    assert r["spans"][("fact", 0)]["verdict"] == "out_of_pair" and r["reply"]["verdict"] == "misread"
    with pytest.raises(ValueError): J.parse(json.dumps(ans, ensure_ascii=False), IT)                   # v1 does not know them
    with pytest.raises(ValueError): J.parse(json.dumps(dict(ans, reply={"changes": "", "verdict": "changed"})), IT, "v2")


def test_v2_gate_only_a_rewrite_blocks_a_span():
    assert J.llm_ok("correct", "misread", "v2") and J.llm_ok("correct", "same", "v2") and not J.llm_ok("correct", "rewritten", "v2")
    assert not J.llm_ok("out_of_pair", "same", "v2") and not J.llm_ok("correct", "misread")             # v1 unchanged


def test_fake_backend_round_trips_v2():
    out = "आपका refund ढाई करोड़ रुपये है। PNR P N R note करें।"
    r = J.parse(Fake().chat(J.messages(IT, out, version="v2"), schema=J.schema(3, "v2")), IT, "v2")
    assert r["spans"][("fact", 0)]["verdict"] == "correct" and r["reply"]["verdict"] == "same"
