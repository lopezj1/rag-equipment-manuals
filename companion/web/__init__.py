"""Web layer: FastAPI app factory, one router per feature, Jinja2 + HTMX templates.

``uvicorn companion.web:app`` serves the app built from the environment. The module-level
``app`` is created on first access, so importing this package (e.g. in tests) has no side
effects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from companion.web.factory import create_app

if TYPE_CHECKING:
    from fastapi import FastAPI

    app: FastAPI

__all__ = ["app", "create_app"]

_app: Any = None


def __getattr__(name: str) -> Any:
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(name)
