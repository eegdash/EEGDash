"""Limit temporary MNE function replacements to EEGDash reader threads."""

import threading
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch


def _dispatch(local, original, replacement):
    @wraps(original)
    def call(*args, **kwargs):
        fn = replacement if getattr(local, "depth", 0) else original
        return fn(*args, **kwargs)

    return call


def reader_fixes(*replacements):
    """Share one set of patches across nested and overlapping calls."""
    lock = threading.Lock()
    local = threading.local()
    stack = None
    readers = 0

    @contextmanager
    def fixes():
        nonlocal readers, stack
        with lock:
            if not readers:
                with ExitStack() as pending:
                    for module, name, replacement in replacements:
                        handler = _dispatch(local, getattr(module, name), replacement)
                        pending.enter_context(patch.object(module, name, handler))
                    stack = pending.pop_all()
            readers += 1
        local.depth = getattr(local, "depth", 0) + 1
        try:
            yield
        finally:
            local.depth -= 1
            with lock:
                readers -= 1
                if not readers:
                    stack.close()
                    stack = None

    return fixes
