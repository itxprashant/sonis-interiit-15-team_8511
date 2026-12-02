"""Minimal pairs of names for the sound-control probe (§4.3, S1), written as sound strings of ``inventory``.

Each class flips one phonetic property in one position. Real names where they exist (Bharat, Dhaval, Gopal, Deepa,
Tamizh, Pazhani), nonce twins otherwise: the probe asks whether the *written form* makes the voice produce the
property, so a twin that is not a real name is the point, not a flaw. LIQ items are triples (l / ɭ / ɻ) and give three
pairs each. Fixed 26 Nov 2026, before any audio.
"""
from __future__ import annotations

# Hindi-type classes: properties Devanagari writes and Tamil script cannot (voicing, aspiration) or writes partly
HINDI_TYPE = ("ASP", "ASPV", "VOI", "RET", "VLEN", "NUK")
# Tamil-type classes: properties Tamil script writes and Devanagari writes only with rare letters
TAMIL_TYPE = ("EO", "LIQ", "RHO")

ITEMS = {
    "ASP": [  # voiceless unaspirated vs aspirated
        ("p a l", "ph a l"), ("k a n a k", "kh a n a k"), ("t aa r aa", "th aa r aa"),
        ("c a n d a n", "ch a n d a n"), ("tx i k aa", "txh i k aa"), ("s u k ee sh", "s u kh ee sh")],
    "ASPV": [  # voiced unaspirated vs aspirated
        ("b a r a t", "bh a r a t"), ("d a v a l", "dh a v a l"), ("g oo sh", "gh oo sh"),
        ("j aa n s ii", "jh aa n s ii"), ("dx oo l aa", "dxh oo l aa"), ("a b i n a v", "a bh i n a v")],
    "VOI": [  # voiceless vs voiced
        ("k oo p aa l", "g oo p aa l"), ("t ii p aa", "d ii p aa"), ("p aa l aa", "b aa l aa"),
        ("c a n d u", "j a n d u"), ("tx i n k uu", "dx i n k uu"), ("m u k ee sh", "m u g ee sh")],
    "RET": [  # dental vs retroflex
        ("t aa r aa", "tx aa r aa"), ("d a m a n", "dx a m a n"), ("k a n i k aa", "k a nx i k aa"),
        ("th aa k u r", "txh aa k u r"), ("m oo t ii", "m oo tx ii"), ("p a n d i t", "p a n dx i t")],
    "VLEN": [  # short vs long vowel
        ("k a m a l", "k aa m a l"), ("d i n ee sh", "d ii n ee sh"), ("s u m i t", "s uu m i t"),
        ("m i n a l", "m ii n a l"), ("p u n a m", "p uu n a m"), ("r a v i", "r aa v i")],
    "NUK": [  # Perso-Arabic fricative (nukta) vs the native stop
        ("z a r aa", "j a r aa"), ("f a r ii d", "ph a r ii d"), ("x aa n", "kh aa n"),
        ("z ii n a t", "j ii n a t"), ("s a f ii", "s a ph ii"), ("q aa d i r", "k aa d i r")],
    "EO": [  # Dravidian short vs long e / o
        ("s e l v a m", "s ee l v a m"), ("k o m a l", "k oo m a l"), ("p e r u m aa lx", "p ee r u m aa lx"),
        ("v e nx u", "v ee nx u"), ("g o p u", "g oo p u"), ("k o dx i", "k oo dx i")],
    "LIQ": [  # l vs ɭ vs ɻ (ல / ள / ழ)
        ("v aa l i", "v aa lx i", "v aa zh i"), ("k a l a i", "k a lx a i", "k a zh a i"),
        ("m a l a r", "m a lx a r", "m a zh a r"), ("a l a k u", "a lx a k u", "a zh a k u"),
        ("t a m i l", "t a m i lx", "t a m i zh"), ("p a l a n i", "p a lx a n i", "p a zh a n i")],
    "RHO": [  # tap ர vs ற
        ("k a r i", "k a rx i"), ("a r i v u", "a rx i v u"), ("m aa r a nn", "m aa rx a nn"),
        ("k u r i nj c i", "k u rx i nj c i"), ("p a r a nn", "p a rx a nn"), ("c ee r a nn", "c ee rx a nn")],
}


def contrasts():
    """-> [dict(cls, item, sub, a, b)]: every pair the probe judges (LIQ triples give l-lx, l-zh, lx-zh)."""
    out = []
    for cls, items in ITEMS.items():
        for k, it in enumerate(items):
            if len(it) == 2:
                out.append({"cls": cls, "item": f"{cls}{k + 1}", "sub": cls, "a": it[0], "b": it[1]})
            else:
                l, lx, zh = it
                for sub, a, b in (("l-lx", l, lx), ("l-zh", l, zh), ("lx-zh", lx, zh)):
                    out.append({"cls": cls, "item": f"{cls}{k + 1}", "sub": f"LIQ:{sub}", "a": a, "b": b})
    return out


def names():
    """Every sound string of the probe, once."""
    seen = []
    for it in (x for items in ITEMS.values() for x in items):
        for s in it:
            if s not in seen:
                seen.append(s)
    return seen
