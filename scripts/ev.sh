#!/usr/bin/env bash
# ev.sh <tag> <eval_model args...>: run an eval unless results/<tag>.summary.json exists, so an interrupted
# post-step picks up where it stopped. Used by the POST_CMD / EVAL_CMD lines in jobs/*.env.
set -euo pipefail
tag="$1"; shift
if [ -f "results/$tag.summary.json" ]; then echo "have $tag"; exit 0; fi
python -m scripts.eval_model --tag "$tag" "$@"
