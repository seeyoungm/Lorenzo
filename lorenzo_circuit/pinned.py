"""Load exactly the reviewed MathDiscoveryAI parser bytes."""
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

MDAI_SHA256 = '7e869748a1b04d2f45a681286263d9cdf2a9c20d66ba7a403797fb1836fa65a1'


def load_mdai(path):
    path = Path(path)
    source = path.read_bytes()
    if sha256(source).hexdigest() != MDAI_SHA256:
        raise ValueError('MathDiscoveryAI parser SHA-256 mismatch; refusing to execute it')
    name = '_lorenzo_pinned_mdai_aig'
    module = ModuleType(name)
    module.__file__ = str(path)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        # Compile the already checked bytes, not a second read or cached bytecode.
        exec(compile(source, str(path), 'exec'), module.__dict__)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module
