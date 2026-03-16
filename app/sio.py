from typing import Optional
import asyncio

import socketio

# Set by init_sio() at startup
sio: Optional[socketio.AsyncServer] = None

# Set by set_loop() inside the async lifespan so threads can schedule coroutines
_loop: Optional[asyncio.AbstractEventLoop] = None


def init_sio(server: socketio.AsyncServer) -> None:
    global sio
    sio = server


def set_loop(loop: asyncio.AbstractEventLoop) -> None:
    global _loop
    _loop = loop


async def _emit(session_id: str, role: str, content: str, extra: dict | None = None):
    if not sio:
        return
    payload = {
        "session_id": session_id,
        "role": role,
        "content": content,
        "extra": extra or {},
    }
    await sio.emit("chat_message", payload)


def emit_chat_message_bg(session_id: str, role: str, content: str, extra: dict | None = None) -> None:
    """Fire-and-forget emit safe to call from sync/thread-pool code."""
    if not sio or not _loop:
        return
    # run_coroutine_threadsafe is the correct way to schedule a coroutine onto
    # the event loop from a different thread (FastAPI runs sync endpoints in a
    # thread-pool executor, not on the event loop thread).
    asyncio.run_coroutine_threadsafe(_emit(session_id, role, content, extra), _loop)
