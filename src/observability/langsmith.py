from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional

from ..config import settings
from ..logging.logger import get_logger


logger = get_logger(__name__)


@dataclass
class _Trace:
    name: str
    start: float = field(default_factory=time.time)
    tags: Dict[str, object] = field(default_factory=dict)
    error: bool = False


class _Tracer:
    def __init__(self) -> None:
        self.enabled = settings.langsmith_tracing and bool(settings.langsmith_api_key)
        self._current_trace: Optional[_Trace] = None

    @contextlib.contextmanager
    def trace(self, name: str, tags: Optional[Dict[str, object]] = None) -> Iterator[_Trace]:
        if not self.enabled:
            yield _Trace(name=name)
            return
        tr = _Trace(name=name, tags=tags or {})
        self._current_trace = tr
        try:
            # Placeholder for LangSmith client start
            logger.debug("Trace start: %s tags=%s", name, tr.tags)
            yield tr
        finally:
            dur = time.time() - tr.start
            logger.debug("Trace end: %s dur=%.3fs error=%s", name, dur, tr.error)
            self._current_trace = None

    @contextlib.contextmanager
    def span(self, name: str):
        if not self.enabled:
            yield
            return
        start = time.time()
        try:
            logger.debug("Span start: %s", name)
            yield
        finally:
            dur = time.time() - start
            logger.debug("Span end: %s dur=%.3fs", name, dur)

    def tag(self, key: str, value: object):
        if self._current_trace:
            self._current_trace.tags[key] = value
            logger.debug("Trace tag: %s=%s", key, value)


tracer = _Tracer()

