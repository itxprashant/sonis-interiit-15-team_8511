"""Opt-in: propose numeric edits from raw reply chunks while preserving source offsets."""
from __future__ import annotations

from frontend.editor.facts import plans, realize
from tagger.rule_chunker import chunk_facts


def candidates(text,lang):
    """Require a complete detected chunk; do not rank or choose a reading."""
    groups=[]
    for ch in chunk_facts(text):
        a,b=ch["start"],ch["end"];segment=text[a:b]
        if ch["text"]!=segment:raise ValueError("chunker returned inconsistent text")
        try:menu=plans(segment,lang)
        except ValueError:continue
        legal=[p for p in menu if p["operation"]!="COPY" and (p["start"],p["end"])==(0,len(segment))]
        if legal:groups.append({"start": a,"end": b,"source": segment,"plans": legal})
    return groups


def execute(text,lang,group,plan,*,style="literal"):
    # Rebind the *whole* group to a source-only proposal before splicing.
    if group not in candidates(text,lang) or plan not in group["plans"]:raise ValueError("unbound edit")
    a,b=group["start"],group["end"];return text[:a]+realize(text[a:b],lang,plan,style=style)+text[b:]
