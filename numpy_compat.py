from __future__ import annotations


def ensure_numpy_legacy_aliases() -> None:
    """
    Restore NumPy aliases removed in 1.24 for older Isaac Gym code.
    """
    import numpy as np

    legacy_aliases = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "str": str,
        "unicode": str,
        "long": int,
    }

    for alias_name, alias_target in legacy_aliases.items():
        if alias_name not in np.__dict__:
            setattr(np, alias_name, alias_target)
