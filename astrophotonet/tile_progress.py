"""Per-invocation observer for tiled inference and reconstruction."""
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar


tile_callback: ContextVar[Callable[[int, int], None] | None] = ContextVar('tile_callback', default=None)


@contextmanager
def report_tiles(callback):
    token = tile_callback.set(callback)
    try:
        yield
    finally:
        tile_callback.reset(token)
