#!/usr/bin/env bash
# Build the FMM probe library: build.sh OPSDIR OUT.so  (run under `pixi run -e dolfinx`)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ops="$(cd "$1" && pwd)"; out="$2"
treecode="$here/../../../native/src/treecode_bem"
OPT="${OPT:--O2 -march=native}"
if [ ! -e "$ops/ops.a" ] || [ "$ops/operators.cpp" -nt "$ops/ops.a" ]; then
  rm -f "$ops"/part_*
  python "$here/split_operators.py" "$ops"
  # largest first, at most 8 compilers at once
  ls -S "$ops"/part_*.cpp | xargs -P "${JOBS:-8}" -I{} clang++ -std=c++17 $OPT -fPIC -c {} -o {}.o
  ar rcs "$ops/ops.a" "$ops"/part_*.o
fi
clang -O2 -fPIC -I"$treecode" -c "$treecode/common.c" -o "$ops/common.o" 2>/dev/null
clang++ -std=c++17 -O3 -march=native -fPIC -fopenmp -I"$ops" -c "$here/engine.cpp" -o "$ops/engine.o"
clang++ -shared -fopenmp "$ops/engine.o" "$ops/common.o" "$ops/ops.a" \
  -L"${CONDA_PREFIX}/lib" -Wl,-rpath,"${CONDA_PREFIX}/lib" -o "$out"
