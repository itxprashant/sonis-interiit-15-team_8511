"""Negative controls for the factual verifier on the frozen 1,000-sentence values."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.common.reading.verbalisers import english as en
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .tamil_reader_report import integer_forms, money_forms, surface
from .tamil_role_1000_packet import GOLD, MONEY_NATIVE_SCALE


def run(data):
    gold=data/"sentences.jsonl"
    if sha(gold)!=GOLD:raise ValueError("fresh gold changed")
    good=Counter();checked=Counter()
    def check(kind,result):
        checked[kind]+=1;good[kind]+=bool(result)
    for r in read(gold):
        for t in r["targets"]:
            role=t["role"]
            if role=="KEEP":continue
            if role=="MONEY":
                s=t["mantissa"];v=Decimal(s);scale=t["scale"]
                def amt(n,sc):
                    factor=10_000_000 if sc=="crore" else 100_000
                    inr=n*factor
                    assert inr==inr.to_integral_value()
                    return money_forms(str(n),MONEY_NATIVE_SCALE[sc],int(inr),1)
                real=amt(v,scale)
                check("money_changed_final_decimal_rejected", real.isdisjoint(amt(v+Decimal(1).scaleb(v.as_tuple().exponent),scale)))
                check("money_changed_scale_rejected",real.isdisjoint(amt(v,"crore" if scale=="lakh" else "lakh")))
                continue
            d=t["digits"];m=d[:-1]+str((int(d[-1])+1)%10)
            if role=="YEAR":
                year=lambda x:integer_forms(x)["Q"]|{surface(y) for y in en.year(int(x))}
                check("year_changed_digit_rejected",year(d).isdisjoint(year(m)));continue
            valid=integer_forms(d)[role]
            check("integer_changed_digit_rejected",valid.isdisjoint(integer_forms(m)[role]))
            check("explicit_roles_distinguishable",integer_forms(d)["ID"].isdisjoint(integer_forms(d)["Q"]))
            if role=="ID":check("id_additional_zero_rejected",valid.isdisjoint(integer_forms("0"+d)["ID"]))
            if role=="Q":check("count_zero_padding_equivalent",valid==integer_forms("0"+d)["Q"])
    if checked!=good:raise ValueError(f"do not publish: verifier control failed: {checked-good}")
    result={"gold_sha":GOLD,"checks":dict(checked),"passed":dict(good),
            "meaning":"Control of accepted factual forms; not a score of a model or of the location of words in a reply."}
    write_json(data/"verifier_controls.json",result);return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",required=True,type=Path)
    print(run(p.parse_args().data)["passed"])
