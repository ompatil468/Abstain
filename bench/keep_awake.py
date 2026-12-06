"""Keep this laptop from idle-sleeping while the test server is up, and let go when it stops.

    python bench/keep_awake.py --port 8791

Uses the request Windows provides for this (SetThreadExecutionState): no setting is changed, and it
ends with this process. A closed lid or choosing Sleep still sleeps.
"""

from __future__ import annotations

import argparse
import ctypes
import time
import urllib.request

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args()
    kernel = ctypes.windll.kernel32
    misses = 0
    while misses < 5:
        kernel.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=120).close()
            misses = 0
        except OSError:
            misses += 1
        time.sleep(60)
    kernel.SetThreadExecutionState(ES_CONTINUOUS)
    print("server gone; letting the laptop sleep again", flush=True)


if __name__ == "__main__":
    main()
