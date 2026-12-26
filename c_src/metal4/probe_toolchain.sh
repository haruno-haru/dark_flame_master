#!/bin/sh
set -eu

mode="metal40"
if [ "${1:-}" = "--metal41" ]; then
  mode="metal41"
elif [ -n "${1:-}" ]; then
  exit 2
fi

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
    if [ "$mode" = "metal41" ]; then
      cat > "$tmp/probe.metal" <<'EOF'
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__HAVE_TENSOR_MULTIPLANE__)
#error "Metal 4.1 tensor multiplane support not available"
#endif
kernel void dfm_probe41(device bfloat *a [[buffer(0)]]) { (void)a; }
EOF
      metal_flags="-std=metal4.1 -mmacosx-version-min=27.0 -O2 -fno-fast-math"
    else
      cat > "$tmp/probe.metal" <<'EOF'
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
kernel void dfm_probe(device bfloat *a [[buffer(0)]]) {
    (void)a;
}
EOF
      metal_flags="-std=metal4.0 -O2 -fno-fast-math"
    fi
    ok=0
    if [ -n "$cand" ]; then
      # shellcheck disable=SC2086
      if env -u MACOSX_DEPLOYMENT_TARGET DEVELOPER_DIR="$cand" xcrun -sdk macosx metal $metal_flags -c "$tmp/probe.metal" -o "$tmp/probe.air" >/dev/null 2>&1 && \
         env -u MACOSX_DEPLOYMENT_TARGET DEVELOPER_DIR="$cand" xcrun -sdk macosx metallib "$tmp/probe.air" -o "$tmp/probe.metallib" >/dev/null 2>&1; then
        ok=1
      fi
    else
      # shellcheck disable=SC2086
      if env -u MACOSX_DEPLOYMENT_TARGET xcrun -sdk macosx metal $metal_flags -c "$tmp/probe.metal" -o "$tmp/probe.air" >/dev/null 2>&1 && \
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
