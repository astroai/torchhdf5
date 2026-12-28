#!/bin/sh
# Builds the wheels for Linux and macOS, on any computer that has Rust and `pip install maturin ziglang`:
#     sh module/wheels.sh FOLDER
# Those for Linux work with glibc 2.17 and later, which is every system since 2014, or with musl, as in Alpine. All of them
# are for every Python from 3.11 on.
set -eu
folder=$(realpath "${1:?the folder for the wheels}")
cd "$(dirname "$0")/.."
build() {
    rustup target add "$1"
    maturin build --release --zig --target "$1" --out "$folder" ${2:+--compatibility "$2"}
}
for machine in x86_64 aarch64; do
    build $machine-unknown-linux-gnu manylinux_2_17
    build $machine-unknown-linux-musl musllinux_1_2
    build $machine-apple-darwin
done
