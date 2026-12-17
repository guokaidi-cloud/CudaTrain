#!/usr/bin/env bash
# cuobjdump 用源文件名命名 PTX。为每个目标隔离临时目录，避免同名 main.cu 并行覆盖。
set -euo pipefail
tool=$1
binary=$2
out=$3
stem=$4
mkdir -p "$out"
tmp=$(mktemp -d "$out/.$stem.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
"$tool" --dump-sass "$binary" > code.sass
# 分离编译的目标需要 --all-fatbin 才能读到设备链接前的 PTX。
"$tool" --all-fatbin --extract-ptx all "$binary" > /dev/null
shopt -s nullglob
files=(*.ptx)
if ! grep -q 'Function :' code.sass || (( ${#files[@]} == 0 )); then
    echo "无法从 $binary 提取 SASS 和 PTX，请检查是否同时生成机器码和虚拟架构代码。" >&2
    exit 1
fi
for file in "${files[@]}"; do
    grep -q '^\.target ' "$file" || { echo "$stem: PTX 缺少 .target" >&2; exit 1; }
done
mv code.sass "$out/$stem.sass"
if (( ${#files[@]} == 1 )); then
    mv "${files[0]}" "$out/$stem.ptx"
else
    # 多源文件或多架构时，各模块保留独立的 .version 和 .target。
    for file in "${files[@]}"; do
        mv "$file" "$out/$stem.$file"
    done
fi
echo "已导出 $stem 的 SASS 和 PTX"
