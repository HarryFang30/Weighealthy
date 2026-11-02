#!/usr/bin/env bash
# Download model weights into $WEIGHEALTHY_MODELS. Uses a Hugging Face mirror when HF_ENDPOINT
# is set; the token stays local because a mirror is a third party.
set -euo pipefail

: "${WEIGHEALTHY_MODELS:=/workspace/models}"
export HF_HOME="$WEIGHEALTHY_MODELS/huggingface"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1

for repo in "$@"; do
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$repo'))"
done
