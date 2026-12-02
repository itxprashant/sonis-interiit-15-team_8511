import pytest

from .prefix_features import prepare


class CharacterTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(m['content'] for m in messages)+"\nAssistant: "

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text]}


def test_prefix_uses_only_source_and_can_handle_space_token_boundaries():
    row = {"id": 'r', "text": 'The count is 0804.', "lang": 'en'}
    a = prepare(CharacterTokenizer(), row, max_tokens=10000)
    b = prepare(CharacterTokenizer(), dict(row, target_fact=None, target_operation='COPY',
                target_span=[0, 0], context_template='poisoned', parent_id='poisoned'), max_tokens=10000)
    assert a == b
    assert a['label_token_ids'] == list(map(ord, '0123456789'))
    assert ''.join(map(chr, a['input_ids'])).endswith('{"plan": ')
    with pytest.raises(ValueError, match='truncated'):
        prepare(CharacterTokenizer(), row, max_tokens=10)


def test_ambiguous_label_tokenization_is_rejected():
    class Ambiguous(CharacterTokenizer):
        def __call__(self, text, **kwargs):
            return {"input_ids": [1]*len(text)}
    with pytest.raises(ValueError, match='distinct single-token'):
        prepare(Ambiguous(), {"id": 'r', "text": 'Code 0804.', "lang": 'en'}, max_tokens=10000)
