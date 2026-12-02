"""Minimal stand-in for the `munch` package (Seed-VC v1 imports it).

Seed-VC v1 only uses `from munch import Munch` (modules/commons.py): a dict whose keys are also attributes.
"""


class Munch(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __setattr__(self, k, v):
        self[k] = v

    def __delattr__(self, k):
        try:
            del self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __getstate__(self):
        return dict(self)

    def __setstate__(self, state):
        self.update(state)


def munchify(x):
    if isinstance(x, dict):
        return Munch((k, munchify(v)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return type(x)(munchify(v) for v in x)
    return x
