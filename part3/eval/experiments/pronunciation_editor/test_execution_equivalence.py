from copy import deepcopy

import pytest

from frontend.editor.facts import fact, plans, realize

from .execution_equivalence import analyze
from .report import prediction


@pytest.mark.parametrize("lang,scale,unit", (("en",1000000,"million"),("hi",1000,"हजार"),("ta",1000,"ஆயிரம்")))
def test_unchanged_native_scale_can_make_an_incomplete_plan_speak_the_accepted_text(lang, scale, unit):
    rows, partial, correct, unresolved = [], [], [], []
    for n in (2,3):
        text=f"Count {n}.5 {unit}."; start=text.index(str(n)); end=text.index(unit)+len(unit)
        row={"id": str(n),"text": text,"lang": lang,"target_fact": fact("quantity",(n*10+5)*scale//10),
                 "target_operation": "QUANTITY","target_span": [start,end]}
        choices=plans(text,lang)
        full=next(p for p in choices if p["operation"]=="QUANTITY" and p["scale"]==scale)
        short=next(p for p in choices if p["operation"]=="QUANTITY" and p["scale"]==1)
        rows.append(row);partial.append(prediction(row,short));unresolved.append(prediction(row,choices[0]))
        pred=prediction(row,full);pred["spoken"]=realize(text,lang,full,style="expanded");correct.append(pred)
    pairs=[{"original": rows[0],"mutation": rows[1]}]
    result,evidence=analyze(pairs,{"partial": partial,"expanded_correct": correct,"unresolved": unresolved})
    assert result["partial"]["complete_program"]==0
    assert result["partial"]["additional_equal_outputs"]==result["partial"]["verified_execution_union"]==2
    assert result["expanded_correct"]["complete_program"]==2
    assert result["expanded_correct"]["additional_equal_outputs"]==0
    assert result["unresolved"]["not_verified_here"]==2
    assert all(e["program_metric_unchanged"] and not e["prediction"]["complete_edit"] for e in evidence)
    with pytest.raises(ValueError,match="complete unique"):
        analyze(pairs,{"missing": partial[:1]})
    poisoned=deepcopy(partial);poisoned[0]["complete_edit"]=True
    with pytest.raises(ValueError,match="flags or plan"):
        analyze(pairs,{"poisoned": poisoned})
