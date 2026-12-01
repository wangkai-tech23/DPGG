#!/bin/bash
# 下载 Swin Transformer ImageNet-1K 预训练权重
#
# 用法:
#   cd SeqDeepFake
#   bash download_pretrained.sh          # 默认下载 Swin-Tiny
#   bash download_pretrained.sh tiny     # 下载 Swin-Tiny  (embed_dim=96,  depths=[2,2,6,2])
#   bash download_pretrained.sh base     # 下载 Swin-Base  (embed_dim=128, depths=[2,2,18,2])
#   bash download_pretrained.sh all      # 两个都下载

PRETRAINED_DIR="./pretrained"
mkdir -p "${PRETRAINED_DIR}"

# Swin-Tiny
TINY_FILE="${PRETRAINED_DIR}/swin_tiny_patch4_window7_224.pth"
TINY_URL="https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth"

# Swin-Base
BASE_FILE="${PRETRAINED_DIR}/swin_base_patch4_window7_224.pth"
BASE_URL="https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_base_patch4_window7_224.pth"

download_file() {
    local url=$1
    local target=$2
    local name=$3

    if [ -f "${target}" ]; then
        echo "${name} weights already exist: ${target}"
        echo "File size: $(du -h ${target} | cut -f1)"
        return 0
    fi

    echo "Downloading ${name} ImageNet-1K pretrained weights..."
    echo "URL: ${url}"
    echo "Target: ${target}"
    echo ""

    if command -v wget &> /dev/null; then
        wget -O "${target}" "${url}"
    elif command -v curl &> /dev/null; then
        curl -L -o "${target}" "${url}"
    else
        echo "ERROR: Neither wget nor curl is available."
        echo "Please download manually from:"
        echo "  ${url}"
        echo "And place it at:"
        echo "  ${target}"
        return 1
    fi

    if [ -f "${target}" ]; then
        echo ""
        echo "${name} download complete! File size: $(du -h ${target} | cut -f1)"
    else
        echo "ERROR: ${name} download failed."
        return 1
    fi
}

MODEL=${1:-tiny}

case "${MODEL}" in
    tiny)
        download_file "${TINY_URL}" "${TINY_FILE}" "Swin-Tiny"
        ;;
    base)
        download_file "${BASE_URL}" "${BASE_FILE}" "Swin-Base"
        ;;
    all)
        download_file "${TINY_URL}" "${TINY_FILE}" "Swin-Tiny"
        echo ""
        download_file "${BASE_URL}" "${BASE_FILE}" "Swin-Base"
        ;;
    *)
        echo "Unknown model: ${MODEL}"
        echo "Usage: bash download_pretrained.sh [tiny|base|all]"
        exit 1
        ;;
esac
