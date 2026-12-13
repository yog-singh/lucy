"""The error every LLM adapter raises, shared so the app can catch one type.

It lives among the adapters, not in `lucy.core`: the core treats a failed
stream as any other exception and never needs to name it.
"""

from __future__ import annotations


class LLMError(RuntimeError):
    """The model server could not be reached, refused the request or sent a broken stream."""
