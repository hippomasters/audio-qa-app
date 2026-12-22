"""Events from the engine threads to the browser connections."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator


class EventBus:
    def __init__(self):
        self._lock = threading.Lock()
        self._listeners: dict[asyncio.Queue, asyncio.AbstractEventLoop] = {}

    @property
    def listeners(self) -> int:
        with self._lock:
            return len(self._listeners)

    def publish(self, event: dict) -> None:
        with self._lock:
            listeners = list(self._listeners.items())
        for queue, loop in listeners:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:
                continue  # the event loop is closed: the server is stopping

    def close(self) -> None:
        """End all streams."""
        self.publish({"type": "closed"})

    async def stream(self) -> AsyncIterator[dict]:
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._listeners[queue] = asyncio.get_running_loop()
        try:
            while True:
                event = await queue.get()
                yield event
                if event["type"] == "closed":
                    return
        finally:
            with self._lock:
                self._listeners.pop(queue, None)
