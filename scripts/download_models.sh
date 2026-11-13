#!/usr/bin/env bash
# Download model weights into $WEIGHEALTHY_MODELS/<model name>, the paths configs/ read from.
# Name a repository, or repository:file for one file of it:
#   scripts/download_models.sh Qwen/Qwen3.5-4B facebook/VGGT-Omega:vggt_omega_1b_512.pt
# With HF_ENDPOINT set to a mirror, your Hugging Face token stays local.
set -euo pipefail

: "${WEIGHEALTHY_MODELS:?Set WEIGHEALTHY_MODELS to the directory that holds the model weights.}"
export HF_HUB_DISABLE_XET=1
if [ -n "${HF_ENDPOINT:-}" ]; then
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
fi

for item in "$@"; do
  repo="${item%%:*}"
  pattern="*"
  if [[ "$item" == *:* ]]; then
    pattern="${item#*:}"
  fi
  python -c '
import sys
from huggingface_hub import snapshot_download

repo, pattern, target = sys.argv[1:]
print(snapshot_download(repo, allow_patterns=[pattern], local_dir=target))
' "$repo" "$pattern" "$WEIGHEALTHY_MODELS/${repo##*/}"
done
