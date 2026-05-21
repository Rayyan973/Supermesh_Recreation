#!/usr/bin/env bash
# Flatten micro_2025_new layout to match micro_2025 (move only; never delete files).
set -euo pipefail

ROOT="${SIMHOME:-$(cd "$(dirname "$0")" && pwd)}/micro_2025_new"
cd "$ROOT"

hoist_json_flat() {
  local dir="$1"
  [[ -d "$dir/json" ]] || return 0
  local archive="$dir/logs/archived_json"
  shopt -s nullglob
  for f in "$dir/json"/*; do
    [[ -e "$f" ]] || continue
    local base
    base=$(basename "$f")
    if [[ ! -e "$dir/$base" ]]; then
      mv "$f" "$dir/$base"
    elif cmp -s "$f" "$dir/$base"; then
      mkdir -p "$archive"
      mv "$f" "$archive/$base"
    else
      mkdir -p "$archive"
      mv "$f" "$archive/$base"
      echo "ARCHIVE (differs): $archive/$base"
    fi
  done
  shopt -u nullglob
  rmdir "$dir/json" 2>/dev/null || true
}

merge_dir_into() {
  local src="$1" dest="$2"
  [[ -d "$src" ]] || return 0
  mkdir -p "$dest"
  # Move contents (including hidden) without clobbering existing files.
  shopt -s dotglob nullglob
  for item in "$src"/*; do
    [[ -e "$item" ]] || continue
    local name
    name=$(basename "$item")
    if [[ -e "$dest/$name" ]]; then
      if [[ -d "$item" && -d "$dest/$name" ]]; then
        merge_dir_into "$item" "$dest/$name"
      else
        echo "SKIP (exists): $dest/$name"
      fi
    else
      mv "$item" "$dest/$name"
    fi
  done
  shopt -u dotglob nullglob
  rmdir "$src" 2>/dev/null || true
}

echo "=== Hoist JSON: bandwidth, scalability, models topologies ==="
for section in bandwidth scalability; do
  [[ -d "$section" ]] || continue
  for topo in "$section"/*; do
    [[ -d "$topo" ]] || continue
    hoist_json_flat "$topo"
  done
done

if [[ -d models ]]; then
  for topo in models/*; do
    [[ -d "$topo" ]] || continue
    [[ "$(basename "$topo")" == compute ]] && continue
    hoist_json_flat "$topo"
  done
fi

echo "=== Relocate compute/ and compute_short_32_b256/ under models/compute/ ==="
mkdir -p models/compute
if [[ -d compute ]]; then
  hoist_json_flat compute
  merge_dir_into compute models/compute
fi
if [[ -d compute_short_32_b256 ]]; then
  merge_dir_into compute_short_32_b256 models/compute/compute_short_32_b256
fi

echo "=== Cleanup leftover top-level compute_short_32_b256 ==="
if [[ -d compute_short_32_b256 ]]; then
  merge_dir_into compute_short_32_b256 models/compute/compute_short_32_b256
  rmdir compute_short_32_b256 2>/dev/null || true
fi

echo "=== Done. Top-level layout under $ROOT ==="
ls -1 "$ROOT"
