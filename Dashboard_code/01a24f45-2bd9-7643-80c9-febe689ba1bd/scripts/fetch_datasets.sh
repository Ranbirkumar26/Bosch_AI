#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL="$ROOT/data/external"
mkdir -p "$EXTERNAL"

clone_or_update() {
  local name="$1"
  local url="$2"
  local branch="$3"
  local dest="$EXTERNAL/$name"
  shift 3
  local sparse_paths=("$@")

  if [[ -d "$dest/.git" ]]; then
    git -C "$dest" pull --ff-only
    return
  fi

  git clone --depth 1 --filter=blob:none --sparse --branch "$branch" "$url" "$dest"
  if [[ "${#sparse_paths[@]}" -gt 0 ]]; then
    git -C "$dest" sparse-checkout set "${sparse_paths[@]}" || true
  fi
}

clone_or_update "loghub" "https://github.com/logpai/loghub.git" "master" "HDFS" "BGL" "OpenStack"
clone_or_update "anomaly-detection-log-datasets" "https://github.com/ait-aecid/anomaly-detection-log-datasets.git" "main"
clone_or_update "OpenStack" "https://github.com/ParisaKalaki/OpenStack.git" "main"

echo "Datasets available under $EXTERNAL"
