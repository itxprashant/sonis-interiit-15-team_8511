import json

from .prefix_features import prepare as original_prepare
from .program_choice import request
from .program_permutation import ordered_request, prepare, semantic_key
from .test_prefix_features import CharacterTokenizer


def test_rotation_moves_all_choices_but_keeps_the_complete_source_edit_set():
    row={'id': 'source','text': 'Pay ₹2.5 cr today.','lang': 'en'}
    original=request(row);rotated=ordered_request(row,1)
    assert ordered_request(row,0)==original
    assert rotated['legal_plans'][1:]+rotated['legal_plans'][:1]==original['legal_plans']
    a,b=[json.loads(r['messages'][1]['content']) for r in (original,rotated)]
    assert a['source']==b['source']==row['text'] and a['reading_language']==b['reading_language']
    for index,edit in enumerate(b['edits']):
        plan=rotated['legal_plans'][index]
        assert edit['index']==index and edit['operation']==plan['operation']
        assert edit['source']==row['text'][plan['start']:plan['end']]
    assert ordered_request(dict(row,target_operation='COPY',target_fact=None),1)==rotated


def test_identity_prefix_matches_existing_protocol_and_semantics_ignore_style():
    row={'id': 'source','text': 'The count is 0804.','lang': 'en'};tok=CharacterTokenizer()
    assert prepare(tok,row,0,max_tokens=10000)==original_prepare(tok,row,max_tokens=10000)
    rotated=prepare(tok,row,1,max_tokens=10000)
    assert rotated['plans']==ordered_request(row,1)['legal_plans']
    plan=next(p for p in request(row)['legal_plans'] if p['operation']=='QUANTITY')
    assert semantic_key(plan)==semantic_key(dict(plan,style='another-valid-style'))
    assert semantic_key(plan)!=semantic_key(dict(plan,operation='DIGITS'))
