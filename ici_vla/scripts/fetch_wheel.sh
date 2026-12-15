#!/usr/bin/env bash
# Fetch one wheel from files.pythonhosted.org through the proxy in N parallel byte ranges (the proxy gives each
# connection ~20-100 KB/s on 2026-12-08), check its sha256 and put it into $IV/.cache/wheels (UV_FIND_LINKS).
#   fetch_wheel.sh <url> <sha256> [N]
set -euo pipefail
url=$1; sha=$2; n=${3:-16}
dir=/high_perf_store3/users/fuhu/zero-wam/ici_vla/.cache/wheels
name=$(basename "$url")
tmp=$dir/.parts_$name
mkdir -p "$tmp"
size=$(curl -sIL --max-time 120 "$url" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
chunk=$(( (size + n - 1) / n ))
pids=()
for i in $(seq 0 $((n - 1))); do
  a=$((i * chunk)); b=$(( (i + 1) * chunk - 1 )); [ $b -ge $size ] && b=$((size - 1))
  [ $a -gt $b ] && continue
  ( for t in 1 2 3 4 5 6 7 8; do
      if [ -f "$tmp/$i" ] && [ $(stat -c %s "$tmp/$i") -eq $((b - a + 1)) ]; then break; fi
      curl -s --max-time 3600 -r $a-$b -o "$tmp/$i" "$url" || sleep 5
    done ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cat $(for i in $(seq 0 $((n - 1))); do [ -f "$tmp/$i" ] && echo "$tmp/$i"; done) > "$dir/$name.tmp"
got=$(sha256sum "$dir/$name.tmp" | cut -d' ' -f1)
if [ "$got" = "$sha" ]; then mv "$dir/$name.tmp" "$dir/$name"; rm -rf "$tmp"; echo "OK $name $size"; else echo "SHA MISMATCH $name $got"; exit 1; fi
