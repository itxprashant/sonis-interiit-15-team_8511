#!/usr/bin/env python3
"""Launch vLLM without the env's broken flash_attn (ABI mismatch vs torch)."""
from __future__ import annotations

import importlib.util
import sys
import types
from importlib.machinery import ModuleSpec

_orig_find_spec = importlib.util.find_spec


def _find_spec(name, package=None):
    if name == "flash_attn" or (isinstance(name, str) and name.startswith("flash_attn.")):
        return None
    return _orig_find_spec(name, package)


importlib.util.find_spec = _find_spec


class _DummyFlashAttn:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "flash_attn" or fullname.startswith("flash_attn."):
            return ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__ = []
        m.__package__ = spec.name
        return m

    def exec_module(self, module):
        return


sys.meta_path.insert(0, _DummyFlashAttn())

from vllm.entrypoints.cli.main import main

if __name__ == "__main__":
    sys.argv[0] = "vllm"
    sys.exit(main())
