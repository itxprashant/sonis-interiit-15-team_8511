import pytest

from frontend.editor.facts import plans

from .program_report import check_history, source_fixes


def test_same_source_fixes_prefer_complete_groups_without_target_features():
    row = {"id": "money","text": "Pay ₹2.5 cr today.","lang": "en"}
    lattice = plans(row["text"],row["lang"])
    fallback = next(p for p in lattice if p["operation"] == "COPY")
    fixed = source_fixes(row,fallback)
    assert fixed['operation'] == 'MONEY'
    assert row['text'][fixed['start']:fixed['end']] == '₹2.5 cr'
    assert fixed == source_fixes(dict(row,target_operation='DIGITS',target_fact=None,target_span=[0,0]),fallback)
    with pytest.raises(ValueError,match='cannot hide invalid'):
        source_fixes(row,dict(fallback,end=999))
    context = {"id": 'context',"text": 'The reference code is unknown; the item count is 0804.',"lang": 'en'}
    choice = next(p for p in plans(context['text'],context['lang']) if p['operation'] == 'QUANTITY')
    assert source_fixes(context,choice) == choice


@pytest.mark.parametrize('corruption', ['later_tie', 'missing_zero', 'changed_zero', 'unequal_tasks', 'missing_updates'])
def test_selection_audit_rejects_favorable_incomplete_or_misselected_history(corruption):
    from copy import deepcopy

    def scores(numeric, context):
        return {task:{"slices": {"all": {"n": 4, "complete_edit": n, "accuracy": n/4}}}
                for task,n in (('numeric',numeric),('context',context))}

    baseline, selected = scores(2,2), scores(4,3)
    config = {"steps": 100, "eval_every": 50, "consistency_weight": 0.}
    history = [{"step": step, "macro_accuracy": macro, "validation": deepcopy(values)}
               for step,macro,values in ((0,.5,baseline),(50,.875,selected),(100,.875,selected))]
    history += [{"step": step, "loss_names": ['total','edit_CE','fact_JS','operation_JS'],
                     "mean_losses": [.2,.2,0.,0.]} for step in (50,100)]
    best = {"step": 50, "macro_accuracy": .875, "reports": selected}
    check_history(history,best,config,baseline,selected)
    if corruption == 'later_tie':
        best['step'] = 100
    elif corruption == 'missing_zero':
        history.pop(0)
    elif corruption == 'changed_zero':
        history[0]['validation'] = scores(1,3)
    elif corruption == 'unequal_tasks':
        history[1]['macro_accuracy'] = .9
    else:
        history.pop()
    with pytest.raises(ValueError):
        check_history(history,best,config,baseline,selected)
