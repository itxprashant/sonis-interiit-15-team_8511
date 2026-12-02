"""An attached mark may select a different Tamil spelling without changing the candidate inventory."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from frontend.common.mlm_scorer import MaskedLMScorer
from frontend.common.xlit_rerank import Transliterator


def test_question_is_visible_only_for_the_opted_in_tamil_word():
    # This tiny MLM prefers the open form except when a literal question mark is in its input.
    # Running the real mask builder catches both discarded marks and accidental changes to Hindi.
    forms=("போலாம","போலாமா"); vocab={forms[0]:4,forms[1]:5,"?":6,".":7}
    tok=SimpleNamespace(pad_token_id=0,cls_token_id=1,mask_token_id=2,sep_token_id=3,unk_token_id=8,
                        tokenize=lambda w:[w],convert_tokens_to_ids=lambda a:[vocab.get(w,8) for w in a])
    def bert(input_ids,attention_mask):
        h=(input_ids==6).any(1).float()[:,None,None].expand(-1,input_ids.shape[1],1)
        return SimpleNamespace(last_hidden_state=h)
    def cls(h):
        logits=torch.zeros((len(h),9)); logits[:,4]=1-h[:,0];logits[:,5]=2*h[:,0]
        return logits
    tl=Transliterator.__new__(Transliterator)
    tl.device="cpu";tl.scorer=MaskedLMScorer(tok,SimpleNamespace(bert=bert,cls=cls),device="cpu")
    tl.use_lut=False;tl.k=8;tl.lam=.2
    tl._cands={("polaama",lang):[(s,0.) for s in forms] for lang in ("hi","ta")}
    tl.tamil_spelling_punctuation=False
    assert tl.reply(["polaama?"],["ta"])==[forms[0]]
    tl.tamil_spelling_punctuation=True
    assert tl.reply(["polaama?"],["ta"])==[forms[1]]
    assert tl.reply(["polaama."],["ta"])==[forms[0]]
    assert tl.reply(["polaama?"],["hi"])==[forms[0]]
    assert tl.reply(["polaama?"],[None])==[None]
