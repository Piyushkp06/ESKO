"""Built-in deterministic and judgement checks."""

from importlib import import_module
from pkgutil import iter_modules

_check_modules = sorted(
    module.name for module in iter_modules(__path__) if module.name != "_common"
)
for _module_name in _check_modules:
    import_module(f"{__name__}.{_module_name}")

__all__ = _check_modules
