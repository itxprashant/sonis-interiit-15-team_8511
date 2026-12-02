"""Stand-in for descript-audio-codec (not needed by the model used here).

Seed-VC v1 imports VectorQuantize at module load but only builds it for vector-quantized configs;
the whisper-small model used here does not, so any construction is a configuration error.
"""


class VectorQuantize:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("dac stub: this Seed-VC config needs descript-audio-codec")
