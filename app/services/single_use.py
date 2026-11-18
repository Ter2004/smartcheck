"""Single-use claims for challenge nonces kept in the Flask session.

The BLE and head-turn challenges live in the user's session and are popped on use.
Two requests from the same cookie that arrive together both load the session before
either saves it, so both could pop the same challenge. claim() is the tie-breaker:
the first caller for a nonce gets True, every later one False, until the entry expires.

Process-local: correct while the server is one process (run.py, or gunicorn with
--workers 1; the scheduler makes the same assumption). Several processes would need
a shared store (a database row or Redis).
"""
import threading
import time

_lock = threading.Lock()
_used = {}          # (kind, value) -> expiry (monotonic seconds)


def claim(kind, value, ttl_seconds, now=None):
    """True the first time (kind, value) is claimed within ttl_seconds, else False."""
    now = time.monotonic() if now is None else now
    key = (kind, value)
    with _lock:
        for k in [k for k, expiry in _used.items() if expiry <= now]:
            del _used[k]
        if key in _used:
            return False
        _used[key] = now + ttl_seconds
        return True
