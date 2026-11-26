#!/usr/bin/env bash
# Phase 1 setup on the Linux evaluation host (run from the repository root,
# inside the project's Python environment). It installs nothing system-wide:
# Docker and Ollama must already be installed by the operator (see README).
set -euo pipefail

OUT_DIR="${1:-runs/eval_nl2bash/env}"
mkdir -p "$OUT_DIR"

echo "== Docker reachable without sudo?"
docker info --format '{{.ServerVersion}}' >/dev/null || {
  echo "Docker daemon not reachable by $(id -un); add the user to the docker group." >&2; exit 1; }

echo "== Python packages (pinned)"
python -m pip install -r eval_nl2bash/requirements.txt

echo "== Ollama server and embedding model"
command -v ollama >/dev/null || { echo "ollama not installed (see README)" >&2; exit 1; }
curl -fsS http://localhost:11434/api/version >/dev/null || {
  echo "Ollama server not running on localhost:11434 (start: ollama serve)" >&2; exit 1; }
ollama pull mxbai-embed-large

echo "== Build the five icalfa images (same builder icalfa uses)"
python - <<'PY'
from icalfa.assets import bash_build_docker
for i in range(1, 6):
    bash_build_docker(f"intercode-bash-{i}", f"nl2bash{i}.Dockerfile")
PY

echo "== Record versions"
python -m eval_nl2bash.env_info --out "$OUT_DIR/environment.json" >/dev/null
python - "$OUT_DIR/environment.json" <<'PY'
import json, sys
e = json.load(open(sys.argv[1]))
print("icalfa", e["packages"]["icalfa"], "unmodified:", e["icalfa_integrity"].get("matches_release_0_3_6"))
print("docker server", (e["docker"]["version"] or {}).get("Server", {}).get("Version"))
o = e.get("ollama", {})
print("ollama", o.get("version"), "embed model", (o.get("embed_model") or {}).get("digest"),
      "dim", o.get("embedding_dim"))
for img, meta in e["docker"]["images"].items():
    print(img, (meta or {}).get("id"), (meta or {}).get("created"))
PY
echo "Wrote $OUT_DIR/environment.json"
