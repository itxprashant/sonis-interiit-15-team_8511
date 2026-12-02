import pytest

from dataset_generation.data.pronunciation_editor.context_order import pair_views
from dataset_generation.data.pronunciation_editor.context_scope import KINDS, pair
from dataset_generation.data.retrieval_research.supervision import read, write

from .program_choice import request
from .program_order import prepare


def test_balanced_instruction_inputs_preserve_prompt_and_sample_whole_parents(tmp_path):
    parents = [pair(401+i, ('en', 'hi', 'ta')[i//120], KINDS[(i//24)%5], 'validation', i%24)
               for i in range(360)]
    pairs = [v for p in parents for v in pair_views(p)]
    pp, vp, out = tmp_path/'parents.jsonl', tmp_path/'views.jsonl', tmp_path/'requests'
    write(pp, parents); write(vp, pairs)
    cfg = prepare(vp, pp, out, 1)
    assert cfg['pairs'] == 30 and cfg['rows'] == 60 and not cfg['fresh_confirmation']
    selected = read(out/'source.pairs.jsonl')
    prepared = read(out/'requests.jsonl')
    assert prepared == [request(r) for p in selected for r in (p['original'], p['mutation'])]
    assert len({p['cluster_id'] for p in selected}) == 15
    with pytest.raises(ValueError, match='immutable'):
        prepare(vp, pp, out, 1)
