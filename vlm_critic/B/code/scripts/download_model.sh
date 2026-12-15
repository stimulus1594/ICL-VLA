#!/usr/bin/env bash
# Download a model snapshot from hf-mirror at a pinned revision into vlm_critic/B/models/<name>,
# then write sha256 of every file to <dir>/SHA256SUMS and check LFS files against the hub's sha256.
# usage: download_model.sh <repo_id> <revision> <out_dir>
set -euo pipefail
repo=$1; rev=$2; out=$3
mkdir -p "$out"
export HF_HUB_OFFLINE=0
meta="$out/.hub_meta.json"
curl -sfL --retry 5 "https://hf-mirror.com/api/models/$repo/revision/$rev?blobs=true" -o "$meta"
python3 - "$meta" > "$out/.files.tsv" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
for s in d["siblings"]:
    lfs = s.get("lfs") or {}
    print(f'{s["rfilename"]}\t{s.get("size")}\t{lfs.get("sha256", "")}')
EOF
pids=()
while IFS=$'\t' read -r f size sha; do
  [ "$f" = ".gitattributes" ] && continue
  mkdir -p "$out/$(dirname "$f")"
  (
    for attempt in 1 2 3 4 5 6; do
      if curl -sfL --retry 5 -C - "https://hf-mirror.com/$repo/resolve/$rev/$f" -o "$out/$f"; then break; fi
      echo "retry $attempt $f" >&2; sleep 10
    done
    echo "done $f $(stat -c %s "$out/$f")"
  ) &
  pids+=($!)
done < "$out/.files.tsv"
for p in "${pids[@]}"; do wait "$p"; done
cd "$out"
fail=0
while IFS=$'\t' read -r f size sha; do
  [ "$f" = ".gitattributes" ] && continue
  got=$(stat -c %s "$f")
  if [ "$got" != "$size" ]; then echo "SIZE MISMATCH $f $got != $size"; fail=1; fi
  if [ -n "$sha" ]; then
    h=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$h" != "$sha" ]; then echo "SHA MISMATCH $f"; fail=1; fi
  fi
done < .files.tsv
find . -type f ! -name SHA256SUMS ! -name '.hub_meta.json' ! -name '.files.tsv' -printf '%P\n' | sort | xargs -d '\n' sha256sum > SHA256SUMS
echo "revision $rev" > REVISION
[ $fail = 0 ] && echo "ALL OK" || { echo "FAILED"; exit 1; }
