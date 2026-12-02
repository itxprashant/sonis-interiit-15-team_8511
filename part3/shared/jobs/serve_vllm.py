"""Start the vLLM CLI with flash_attn hidden: the teammate env's flash_attn build does not match its torch.
The one launcher for every vLLM job (it also served Gemma 4 31B for the gemma_v1 tagging run). Usage: python serve_vllm.py serve <snapshot> [vllm args]"""
import importlib.util
import sys
import types
from importlib.machinery import ModuleSpec

_orig = importlib.util.find_spec
importlib.util.find_spec = lambda name, package=None: None if str(name).split(".")[0] == "flash_attn" else _orig(name, package)


class _Hide:
    def find_spec(self, fullname, path=None, target=None):
        return ModuleSpec(fullname, self, is_package=True) if fullname.split(".")[0] == "flash_attn" else None

    def create_module(self, spec):
        m = types.ModuleType(spec.name); m.__path__ = []; return m

    def exec_module(self, module): pass


sys.meta_path.insert(0, _Hide())
from vllm.entrypoints.cli.main import main

if __name__ == "__main__":
    sys.argv[0] = "vllm"; sys.exit(main())
