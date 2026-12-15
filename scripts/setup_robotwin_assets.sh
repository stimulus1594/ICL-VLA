#!/usr/bin/env bash
# Install RoboTwin 2.0 assets from the local robotwin2_offline bundle.
# The three zips are byte-identical to HF dataset TianxingChen/RoboTwin2.0 at
# revision 981c92aa34 (2026-09-14), the asset state when Zero-WAM was released.
set -euo pipefail
ZW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${ROBOTWIN_ASSET_SRC:-/high_perf_store3/users/fuhu/robotwin2_offline/assets}"
DST="${ZW_ROOT}/RoboTwin/assets"
declare -A SHA=(
  [background_texture.zip]=54ede0fb5b783e0faa2bc98720d3affd6ca3bb9280b225b48c1aafaf31473070
  [embodiments.zip]=6b87d7d55e106d8ff25917e0538eb1e177fc549280e8a742a8cec3cb9f953fc6
  [objects.zip]=6aa56b3cf1e1064f7c809308144da36b00815f8b137fef2d7e4de856f8becf27
)
cd "${DST}"
for z in embodiments.zip objects.zip background_texture.zip; do
  name="${z%.zip}"
  if [[ -d "${name}" ]]; then echo "skip ${name}: already extracted"; continue; fi
  [[ -f "${z}" ]] || cp "${SRC}/${z}" "${z}.partial" && mv -f "${z}.partial" "${z}" 2>/dev/null || true
  echo "${SHA[$z]}  ${z}" | sha256sum -c -
  unzip -q "${z}" && rm -f "${z}"
  echo "extracted ${name}"
done
