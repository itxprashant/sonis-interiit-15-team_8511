from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontend.experiments.retrieval_research.llm import sha

from .program_confirm import ARMS, admission, run, verify_files


def development():
    def scored(value):
        return {'slices': {'all': {'accuracy': value}}}
    tasks = {}
    for task in ('numeric','context'):
        reports = {name:scored(v) for name,v in [('frozen_prefix_fixes',.8),('incumbent_fixes',.85)]}
        reports.update({arm+'_fixes':scored(.95) for arm in ARMS})
        if task == 'context':
            reports['frozen_json_program'] = scored(.9)
        tasks[task] = {'reports': reports}
    tasks['context']['by_order'] = {arm+'_fixes':{side:scored(.95) for side in ('as_written','reordered')} for arm in ARMS}
    return {'tasks': tasks}


@pytest.mark.parametrize('failure', ['stronger_json', 'numeric_regression', 'one_order', 'missing_order'])
def test_admission_cannot_ignore_strong_controls_or_orientation_failure(failure):
    result = development()
    assert admission(result)['passed']
    changed = deepcopy(result)
    if failure == 'stronger_json':
        changed['tasks']['context']['reports']['frozen_json_program']['slices']['all']['accuracy'] = .95
    elif failure == 'numeric_regression':
        changed['tasks']['numeric']['reports']['consistency_fixes']['slices']['all']['accuracy'] = .84
    elif failure == 'one_order':
        changed['tasks']['context']['by_order']['consistency_fixes']['reordered']['slices']['all']['accuracy'] = .5
    else:
        del changed['tasks']['context']['by_order']['consistency_fixes']['reordered']
    with pytest.raises(ValueError):
        admission(changed)


def test_freeze_verification_rejects_changed_and_unbound_files(tmp_path):
    frozen = tmp_path/'frozen'; frozen.mkdir()
    artifact = frozen/'head'; artifact.write_text('fixed')
    files = {'head':sha(artifact)}
    verify_files(frozen,files)
    artifact.write_text('changed')
    with pytest.raises(ValueError,match='changed'):
        verify_files(frozen,files)
    outside = tmp_path/'outside'; outside.write_text('fixed')
    with pytest.raises(ValueError,match='changed'):
        verify_files(frozen,{'../outside':sha(outside)})


@pytest.mark.parametrize('validation_only,confirmation_pairs', [(True,Path('sealed')), (False,None)])
def test_wrong_confirmation_mode_stops_before_any_input_access(validation_only,confirmation_pairs):
    with pytest.raises(ValueError,match='validation-only'):
        run(SimpleNamespace(validation_only=validation_only, confirmation_pairs=confirmation_pairs))
