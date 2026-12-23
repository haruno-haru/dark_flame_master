#!/bin/sh
set -eu

for cand in "${DEVELOPER_DIR:-}" "/Applications/Xcode.app/Contents/Developer"; do
  if [ -n "$cand" ]; then
    metal_bin=$(env -u MACOSX_DEPLOYMENT_TARGET DEVELOPER_DIR="$cand" xcrun -sdk macosx --find metal 2>/dev/null || true)
    mlib_bin=$(env -u MACOSX_DEPLOYMENT_TARGET DEVELOPER_DIR="$cand" xcrun -sdk macosx --find metallib 2>/dev/null || true)
  else
    metal_bin=$(env -u MACOSX_DEPLOYMENT_TARGET xcrun -sdk macosx --find metal 2>/dev/null || true)
    mlib_bin=$(env -u MACOSX_DEPLOYMENT_TARGET xcrun -sdk macosx --find metallib 2>/dev/null || true)
  fi

  if [ -n "$metal_bin" ] && [ -n "$mlib_bin" ]; then
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/dfm_m4_probe.XXXXXX")
    cat > "$tmp/probe.metal" <<'EOF'
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
kernel void dfm_probe(device bfloat *a [[buffer(0)]]) {
    (void)a;
}
EOF
    ok=0
    if [ -n "$cand" ]; then
      if env -u MACOSX_DEPLOYMENT_TARGET DEVELOPER_DIR="$cand" xcrun -sdk macosx metal -std=metal4.0 -O2 -fno-fast-math -c "$tmp/probe.metal" -o "$tmp/probe.air" >/dev/null 2>&1 && \
         env -u MACOSX_DEPLOYMENT_TARGET DEVELOPER_DIR="$cand" xcrun -sdk macosx metallib "$tmp/probe.air" -o "$tmp/probe.metallib" >/dev/null 2>&1; then
        ok=1
      fi
    else
      if env -u MACOSX_DEPLOYMENT_TARGET xcrun -sdk macosx metal -std=metal4.0 -O2 -fno-fast-math -c "$tmp/probe.metal" -o "$tmp/probe.air" >/dev/null 2>&1 && \
         env -u MACOSX_DEPLOYMENT_TARGET xcrun -sdk macosx metallib "$tmp/probe.air" -o "$tmp/probe.metallib" >/dev/null 2>&1; then
        ok=1
      fi
    fi
    rm -rf "$tmp"
    if [ "$ok" = "1" ]; then
      if [ -n "$cand" ]; then
        printf '%s' "$cand"
      else
        printf 'DEFAULT'
      fi
      exit 0
    fi
  fi
done
