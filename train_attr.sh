#!/bin/bash
# ============================================================
# DPGG Training Script (facial_attributes)
#
# Graph-First Decoding + NPR + Hierarchical Graph + Reverse Prediction + Hidden SMCL
#
# Single-GPU:  CUDA_VISIBLE_DEVICES=0 bash train_attr.sh
# Multi-GPU:   CUDA_VISIBLE_DEVICES=0,1 bash train_attr.sh  (edit NUM_GPU below)
# Background:  CUDA_VISIBLE_DEVICES=0,1 nohup bash train_attr.sh > train_attr.log 2>&1 &
# ============================================================

PRETRAINED_WEIGHT="./pretrained/swin_tiny_patch4_window7_224.pth"
if [ ! -f "${PRETRAINED_WEIGHT}" ]; then
    echo "ERROR: Pretrained weights not found at ${PRETRAINED_WEIGHT}"
    echo "Please run: bash download_pretrained.sh"
    exit 1
fi

LOGNAME=dpgg_attr_$(date +"%Y%m%d_%H%M%S")
CONFIG='./configs/swin_base_graph_attr.json'
DATA_DIR='../../autodl-tmp/data'
DATASET_NAME='facial_attributes'
RESULTS_DIR='../../autodl-tmp/swin_results'

HOST='127.0.0.1'
PORT='12346'
NUM_GPU=2

python -u train.py \
  --log_name ${LOGNAME} \
  --cfg ${CONFIG} \
  --data_dir ${DATA_DIR} \
  --dataset_name ${DATASET_NAME} \
  --val_epoch 5 \
  --model_save_epoch 10 \
  --manual_seed 777 \
  --dist-url tcp://${HOST}:${PORT} \
  --world_size ${NUM_GPU} \
  --rank 0 \
  --launcher pytorch \
  --results_dir ${RESULTS_DIR}
