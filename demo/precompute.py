"""Fill cache/results.json with greedy answers for every gallery problem, for both columns, so a CPU-only
deployment shows the gallery instantly. Uses the same backend and checkpoint settings as app.py.

    python precompute.py                       # all examples
    python precompute.py --only popcount8 prio8
Re-run it whenever you change RL_MODEL / RL_ADAPTER / BASE_MODEL: entries are keyed by weights, so old ones
are simply not used.
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if (p / "vrl").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vrl_demo.cache import ResultCache  # noqa: E402
from vrl_demo.examples import EXAMPLES, mock_answers  # noqa: E402
from vrl_demo.models import GenParams, make_backend, slot_configs  # noqa: E402
from vrl_demo.pipeline import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--slots", nargs="*", default=["rl", "base"])
    a = ap.parse_args()
    backend = make_backend(mock_answers())
    cache = ResultCache(HERE / "cache" / "results.json", backend.name)
    slots = slot_configs()
    params = GenParams(temperature=0.0, max_new_tokens=a.max_tokens)
    for e in EXAMPLES:
        if a.only and e.id not in a.only:
            continue
        for key in a.slots:
            s = slots[key]
            t0 = time.time()
            text = ""
            for text in backend.stream(s, e.spec, params, e.id):
                pass
            gen = time.time() - t0
            ev = evaluate(text, e)
            cache.put(s, e, params, text, ev, gen)
            size = f"{ev.synth['luts']} LUT / {ev.synth['ffs']} FF" if ev.synth else "-"
            print(f"{e.id:10} {key:4} {ev.status:13} {size:16} {gen:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
