"""Find the smallest TFLite-Micro tensor arena (bytes) that lets a model allocate.
Usage (in .venv-arena): measure_arena.py model.tflite
Binary-searches arena_size in tflite_micro's Python interpreter; prints the minimum that works."""
import sys
from tflite_micro.python.tflite_micro import runtime

path = sys.argv[1]
data = open(path, "rb").read()

def ok(n):
    try:
        runtime.Interpreter.from_bytes(data, [], arena_size=n)
        return True
    except Exception:
        return False

lo, hi = 1024, 1 << 20
assert ok(hi), "model does not allocate even with 1 MiB"
while hi - lo > 16:
    mid = (lo + hi) // 2
    lo, hi = (lo, mid) if ok(mid) else (mid, hi)
print(hi)
