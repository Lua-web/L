#!/usr/bin/env bash
# Compile the stock PSD2Live 3.15.0 packer with a fixed 4K page size.
# Only the four train panels exceed 4K, so only those tiles need resampling.
set -euo pipefail
: "${P2L_SRC:?PSD2Live 3.15.0 source}" "${P2L_LIB:?PSD2Live lib/app folder}"
target="${1:?compiled classes directory}"
mkdir -p "$target"
src="$P2L_SRC/src/main/kotlin/io/github/psd2live/core/AtlasLayout.kt"
sed -e 's@val density = override?.density?.toDouble() ?: 1.0@val density = override?.density?.toDouble() ?: minOf(1.0, 4064.0 / maxOf(texture.raster.width, texture.raster.height))@' \
    -e 's@return maxOf(safeSize, nextPowerOfTwo(largest)).coerceAtMost(16384)@return safeSize@' "$src" > "$target/AtlasLayout.kt"
grep -q 4064 "$target/AtlasLayout.kt"
main=$(find "$P2L_LIB" -name 'psd2live-3.15.0-*.jar' | head -1)
cp=$(find "$P2L_LIB" -name '*.jar' | paste -sd:)
kotlinc -jvm-target 25 -Xfriend-paths="$main" -cp "$cp" "$target/AtlasLayout.kt" -d "$target"
