#!/usr/bin/env bash
# nano-m2v.sh: translate the mega engine's concatenated MSL library into one
# .m2vlib blob for src/metal_linux.c / fm_open. Drives the same stages as
# metal2vk's compile.sh (metal_stdlib shim -> clang -> IR passes -> clspv ->
# spirv-val -> m2v-reflect -> make-m2vlib).
#
#   M2V=/path/to/metal2vk tools/nano-m2v.sh [mega|lfm|flint|flint-mlx|parakeet] [outdir]
#
# env: M2V (metal2vk checkout, required), CLANG (clang 20+), OPT (matching
#      LLVM opt), CLSPV (the patched clspv — REQUIRED, see metal2vk README
#      "clspv f2b01dd6 + tools/apply-clspv-patches.sh"), SPIRV_VAL.
# Every stage must come from one LLVM build; mixed-version clang/opt pairs
# produce IR clspv rejects.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
M2V=${M2V:?set M2V to the metal2vk checkout}
CLANG=${CLANG:-clang}
OPT=${OPT:-opt}
CLSPV=${CLSPV:?set CLSPV to the patched clspv binary}
SPIRV_VAL=${SPIRV_VAL:-spirv-val}
set_name=${1:-mega}
out=${2:-$here/build/m2vlib}
mkdir -p "$out" "$out/work"

case "$set_name" in
  mega)  srcs="kernels.metal inkling_plan.metal inkling_ops.metal inkling_long.metal inkling_lsa.metal inkling_tiles.metal fused.metal inkling_fast.metal decode.metal prefill.metal mlx.metal mlx2.metal decode2.metal exact2.metal qwen4.metal dflash2.metal inkling_vision.metal"; dir=src/mega ;;
  lfm)   srcs="kernels.metal fused.metal decode.metal prefill.metal mlx.metal mlx2.metal decode2.metal exact2.metal"; dir=src/mega ;;
  flint) srcs=$(cd "$here/src" && ls kernels.metal resident_plan.metal row_tiling*.metal routing.metal dense_matvec.metal attention_*.metal normalization*.metal kv_bf16.metal resident.metal token_batch*.metal 2>/dev/null | tr '\n' ' '); dir=src ;;
  parakeet) srcs="kernels.metal"; dir=src/parakeet ;;
  *) echo "unknown set $set_name (mega|lfm|flint|parakeet)" >&2; exit 2 ;;
esac

# Assemble one translation unit: the m2v metal_stdlib shim, then the sources in
# the same order the Zig side concatenates them.
cl="$out/work/$set_name.cl"
{
  echo '#include "metal_stdlib"'
  for s in $srcs; do printf '#include "%s"\n' "$here/$dir/$s"; done
} > "$cl"
# Kernel entry points: MSL `kernel void` + [[buffer(n)]] attribute lists are
# handled by the shim/prelude; entry names land in the reflection JSON.

ll="$out/work/$set_name.ll"
"$CLANG" --target=spir -x cl -cl-std=clc++2021 -Xclang -finclude-default-header \
  -cl-ext=-__opencl_c_generic_address_space -O0 -Xclang -disable-O0-optnone \
  -fno-strict-return -cl-kernel-arg-info -w \
  -I"$M2V/include" -I"$here/$dir" -S -emit-llvm "$cl" -o "$ll"

sed -i -E 's/\bnoinline\b//g' "$ll"
"$OPT" -passes='cgscc(inline),function(sroa,early-cse,simplifycfg)' -inline-threshold=100000 -S "$ll" -o "$ll.opt" 2>/dev/null || true
[ -s "$ll.opt" ] && mv "$ll.opt" "$ll"
sed -i -E 's/, !(alias\.scope|noalias) ![0-9]+//g; /llvm\.experimental\.noalias\.scope\.decl/d' "$ll"
grep -qE '(^|[^A-Za-z0-9_.])bfloat\b' "$ll" && python3 "$M2V/sweep/bfloat_to_i16.py" "$ll" || true
grep -q '@llvm.memcpy' "$ll" && python3 "$M2V/sweep/memcpy_mixed_as.py" "$ll" || true
python3 "$M2V/sweep/flatten_single_member_structs.py" "$ll" || true

spv="$out/work/$set_name.spv"
"$CLSPV" "$ll" -o "$spv" ${M2V_CLSPV_FLAGS:-}
"$SPIRV_VAL" --target-env vulkan1.3 "$spv"

json="$out/work/$set_name.json"
python3 "$M2V/m2v-reflect.py" "$spv" > "$json"
python3 "$M2V/host/tools/make-m2vlib.py" "$spv" "$json" "$out/$set_name.m2vlib"
echo "wrote $out/$set_name.m2vlib"
