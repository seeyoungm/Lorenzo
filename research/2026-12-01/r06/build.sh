#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
${CC:-cc} -std=c11 -O3 -fPIC -shared -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror fused_top2.c -o build/fused_top2.so
