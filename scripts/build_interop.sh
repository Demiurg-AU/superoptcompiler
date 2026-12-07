#!/usr/bin/env bash
# Build adapter bound to one generated scalar kernel contract.
set -euo pipefail
cd "$(dirname "$0")/.."
kernel=$(realpath "${1:?generated kernel directory}")
out=$(realpath -m "${2:?new output directory}")
test ! -e "$out"
mkdir -p "$out"
# python3-config is the local embedding toolchain; no downloads.
read -r -a includes <<< "$(python3-config --includes)"
read -r -a libs <<< "$(python3-config --embed --ldflags)"
clang-22 -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared "${includes[@]}" -I"$kernel" -Iruntime runtime/interop.c "${libs[@]}" -o "$out/libsuperopt_adapter.so"
clang-22 -std=c11 -O2 -Wall -Wextra -Werror -Iruntime examples/interop/client.c -L"$out" -lsuperopt_adapter -Wl,-rpath,'$ORIGIN' -o "$out/client-c"
clang++-22 -std=c++17 -O2 -Wall -Wextra -Werror -Iruntime examples/interop/client.cpp -L"$out" -lsuperopt_adapter -Wl,-rpath,'$ORIGIN' -o "$out/client-cpp"
if command -v rustc >/dev/null; then
    rustc --edition=2021 examples/interop/client.rs -L "$out" -C link-arg=-Wl,-rpath,'$ORIGIN' -o "$out/client-rust"
else echo 'Rust: ABSTAIN (rustc unavailable)'; fi
if command -v go >/dev/null; then
    CGO_ENABLED=1 CGO_CFLAGS="-I$PWD/runtime" CGO_LDFLAGS="-L$out -Wl,-rpath,$out" GOCACHE="$out/go-cache" GOPATH="$out/go-path" GOPROXY=off go build -o "$out/client-go" examples/interop/client.go
else echo 'Go: ABSTAIN (go unavailable)'; fi
