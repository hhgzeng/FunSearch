#!/usr/bin/env bash
# 克隆本仓库后执行一次：拉取 FunSearch 官方源码并建立 src/funsearch/implementation 软链接。
# （官方仓库不随本仓库上传，见 .gitignore）
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -d funsearch_repo ]; then
  git clone --depth 1 https://github.com/google-deepmind/funsearch.git funsearch_repo
fi

mkdir -p src/funsearch
touch src/funsearch/__init__.py
ln -sfn ../../funsearch_repo/implementation src/funsearch/implementation

echo "完成：官方实现已就位（src/funsearch/implementation -> funsearch_repo/implementation）"
echo "接下来：uv sync，然后按 README 第 1 节填写 .env。"
