import json
import unittest

import numpy as np

from dataset_generation.data.pronunciation_editor.role_frames import ROLES

from .role_mention_pilot import binding_record, prototypes
from .role_mentions import locate, token_binding


class TestRoleMentions(unittest.TestCase):
    def test_serialized_spans_bind_the_role_in_the_source(self):
        for lang,(a,b) in ROLES.items():
            source='00804 is "source"\n\\ «'+b+'»; «'+a+'».'
            origin=79;escaped=json.dumps(source,ensure_ascii=False)[1:-1]
            offsets=[[origin+i,origin+i+1] for i in range(len(escaped))]
            prepared={'source_char_span': [origin,origin+len(escaped)],'source_token_offsets': offsets}
            ids=token_binding(source,lang,prepared)
            self.assertEqual([''.join(escaped[i] for i in v) for v in ids],[a,b])
            self.assertGreater(ids[0][0],ids[1][0])
            fields=dict(prepared,plans=[],encoding_sha256="x",source_encoding_sha256="y")
            rec=binding_record("broad","c",{'id': "r",'text': source,'lang': lang},fields)
            self.assertEqual(rec,json.loads(json.dumps(rec,ensure_ascii=False)))
            with self.assertRaises(ValueError):
                token_binding(source,lang,dict(prepared,source_token_offsets=offsets[:ids[0][0]]))

    def test_abstain_on_ambiguous_absent_or_partial_role(self):
        self.assertIsNone(locate('00804: reference code or item counter','en'))
        self.assertIsNone(locate('00804: reference code, item count, reference code','en'))
        self.assertIsNone(locate('00804: reference code','en'))
        self.assertIsNone(locate('reference code or item count','en'))

    def test_prototypes_exclude_development_vectors(self):
        rr=[{'split': 'broad','lang': l,'positions': [p,1-p]} for l in ROLES for p in (0,1) for _ in range(24)]
        rr+= [dict(x,split='dev') for x in rr[:2]]
        m=np.arange(len(rr)*4,dtype=np.float32).reshape(-1,2,2)
        got=prototypes(rr,m)
        m[-2:]=1e8
        np.testing.assert_array_equal(prototypes(rr,m),got)
        np.testing.assert_array_equal(got[-1,0],m[:24,0].mean(0))
