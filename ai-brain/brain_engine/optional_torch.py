"""Optional PyTorch import shared by pure-Python and vectorized brain modules.

The portable memory UI and keyword indexes must remain importable without
site-packages. Neural/vector features call :func:`require_torch` at their use
site, while lexical and persistence paths remain available in stdlib-only
installations.
"""
from __future__ import annotations

try:
    import torch as torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None  # type: ignore[assignment]


def require_torch():
    """Return PyTorch or fail with an actionable optional-feature message."""
    if torch is None:
        raise RuntimeError(
            "This vector operation requires PyTorch; install the project's "
            "runtime dependencies to enable semantic vector search."
        )
    return torch
