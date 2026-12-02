"""Keep Windows from sleeping while a long extraction runs (process-scoped; no power settings change).

Long CPU jobs stalled several times because the laptop went to sleep mid-run. SetThreadExecutionState
with ES_CONTINUOUS | ES_SYSTEM_REQUIRED tells Windows the system is in use until this process exits.
No-op on other platforms. Closing the lid can still force sleep.
"""

from __future__ import annotations

import sys


def keep_awake() -> bool:
    if sys.platform != "win32":
        return False
    import ctypes

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
