#!/usr/bin/env bash
# Assemble a self-contained Hugging Face Space (Docker SDK) in dist/space, ready to push:
#   bash demo/build_space.sh
#   cd dist/space && git init && git remote add origin https://huggingface.co/spaces/<you>/verilog-rl-demo
#   git add -A && git commit -m "Deploy demo" && git push -u origin main --force
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist/space"
rm -rf "$OUT" && mkdir -p "$OUT/demo"
cp -r "$ROOT/vrl" "$OUT/vrl"
cp -r "$ROOT/demo/app.py" "$ROOT/demo/precompute.py" "$ROOT/demo/requirements.txt" "$ROOT/demo/vrl_demo" "$ROOT/demo/static" "$OUT/demo/"
[ -d "$ROOT/demo/cache" ] && cp -r "$ROOT/demo/cache" "$OUT/demo/cache"
# Bake the model choice into the Space image: set RL_MODEL / RL_ADAPTER / RL_BASE_MODEL / BASE_MODEL / RL_LABEL /
# BASE_LABEL when running this script. With SPACE_PRELOAD=1 the Hub weights are downloaded at image build time,
# so the Space starts (and wakes from sleep) without fetching several GB.
EXTRA=""
for v in RL_MODEL RL_ADAPTER RL_BASE_MODEL BASE_MODEL RL_LABEL BASE_LABEL VRL_BACKEND; do
  if [ -n "${!v:-}" ]; then EXTRA+="ENV $v=\"${!v}\""$'\n'; fi
done
if [ "${SPACE_PRELOAD:-0}" = "1" ]; then
  REPOS="${BASE_MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct} ${RL_MODEL:-} ${RL_ADAPTER:-} ${RL_BASE_MODEL:-}"
  EXTRA+="RUN python3 -c \"import sys; from huggingface_hub import snapshot_download; [snapshot_download(r) for r in dict.fromkeys(sys.argv[1:])]\" $REPOS"$'\n'
fi
EXTRA="$EXTRA" awk '/^COPY --chown=1000 vrl vrl/ { printf "%s", ENVIRON["EXTRA"] } { print }' "$ROOT/demo/Dockerfile" > "$OUT/Dockerfile"
cp "$ROOT/LICENSE" "$OUT/LICENSE" 2>/dev/null || true
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
cat > "$OUT/README.md" <<'MD'
---
title: Verilog RL live demo
emoji: 🔌
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: RL-tuned vs base LLM writing Verilog, tested and synthesized
---

Live demo for [verilog-rl](https://github.com/PoisonousMarkers/verilog-rl): a 1.5B code model trained with GRPO
to write Verilog that passes simulation. Type a spec and compare the RL-tuned model with the
base model; every answer is simulated with Icarus Verilog and synthesized with Yosys for Xilinx 7-series.

Configure the models with Space variables: `RL_ADAPTER` (or `RL_MODEL`), `BASE_MODEL`, `VRL_BACKEND`.
MD
echo "Space bundle ready in $OUT"
