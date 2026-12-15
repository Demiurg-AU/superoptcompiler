#!/bin/sh
# C-25: build the external CPC proof checker ethos at the version cvc5 1.5.0 pins (contrib/get-ethos-checker:
# ETHOS_VERSION=74756fb0c4a8be42e0867c4fb718c012172d5507 = tag ethos-0.3.0), and fetch the CPC signatures of
# cvc5-1.5.0. GMP headers come from the Ubuntu libgmp-dev package EXTRACTED (dpkg -x), not installed.
# Usage: scripts/portability/build_ethos.sh DIR      -> DIR/ethos/build/src/ethos, DIR/cvc5src/proofs/eo/cpc
set -eu
D=${1:?dir}
mkdir -p "$D" && cd "$D"
[ -d ethos ] || git clone -q https://github.com/cvc5/ethos ethos
git -C ethos checkout -q 74756fb0c4a8be42e0867c4fb718c012172d5507
if [ ! -d cvc5src ]; then
  git clone -q --depth 1 --branch cvc5-1.5.0 --filter=blob:none --sparse https://github.com/cvc5/cvc5 cvc5src
  git -C cvc5src sparse-checkout set proofs/eo contrib
fi
grep -q 'ETHOS_VERSION="74756fb0c4a8be42e0867c4fb718c012172d5507"' cvc5src/contrib/get-ethos-checker
if [ ! -d gmpdev ]; then
  apt-get download libgmp-dev >/dev/null 2>&1
  dpkg -x libgmp-dev_*.deb gmpdev
fi
G=$D/gmpdev/usr
cmake -S ethos -B ethos/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-I$G/include -I$G/include/x86_64-linux-gnu" -DGMP_INCLUDE_DIR=$G/include/x86_64-linux-gnu \
  -DGMP_LIBRARIES="$G/lib/x86_64-linux-gnu/libgmpxx.a;$G/lib/x86_64-linux-gnu/libgmp.a" >/dev/null
ninja -C ethos/build >/dev/null
sha256sum ethos/build/src/ethos
