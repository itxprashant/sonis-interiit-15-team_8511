"""All OmniVoice training targets of a system: the shared hi / ta / en targets (with their Latin-English alt text) +
the system's Bhojpuri targets (alt text = the all-Devanagari form)."""
import pandas as pd

from src.training import settings as S
from src.training.common import gender3


def combine(hta, bho, alt):
    """hi/ta/en manifest + Bhojpuri manifest + alt-text table -> one target table with text_alt ('' = none) and g."""
    hta = hta.merge(alt[['clip_id', 'text_alt']], on='clip_id', how='left')
    t = pd.concat([hta, bho[bho.lang == 'bho']], ignore_index=True)
    t['text_alt'] = t.text_alt.fillna('').astype(str)
    t['g'] = t.gender.map(gender3)
    return t


def targets(system, hta_manifest='omni.parquet', bho_manifest='omni.parquet'):
    return combine(pd.read_parquet(S.SHARED / 'manifests' / hta_manifest),
                   pd.read_parquet(S.system_root(system) / 'manifests' / bho_manifest),
                   pd.read_parquet(S.SHARED / 'alt_text' / 'alt_hi_ta.parquet'))
