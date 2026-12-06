"""Run one of the bench scripts on a single CPU thread at low priority, off the GPU.

    python bench/quietly.py bench/analyze_round4.py --device cpu --only mixed

For work that has to overlap a GPU job on a laptop: one thread adds little heat, and
low priority means the GPU job's own CPU work is never kept waiting. The environment
is set before anything numerical is imported, which is the only time it takes effect.
"""

import os
import runpy
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if os.name == "nt":
    import ctypes

    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)  # below normal

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
