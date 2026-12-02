"""Rime Track 1 Part 1: turning the Vaani pool of one language into clean, aligned text-audio pairs.

Stages (one module each, run in this order): audio -> asr -> lid -> post_asr -> manifest; report measures the
thresholds. Every setting lives in config.py.
"""
