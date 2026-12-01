#!/bin/bash
# ============================================================
# DPGG Test Script (facial_components)
#
# Usage:
#   1. Find your training log directory:
#      ls results/swin_base/facial_components/
#   2. Set LOGNAME to your training log directory name
#   3. Choose TEST_TYPE: 'fixed' or 'adaptive'
#   4. Run: bash test.sh
#
# For simpler evaluation, use: python run_eval.py --model ours --ckpt <path>
# ============================================================

LOGNAME='pretrained'         # <-- CHANGE THIS
CONFIG='./configs/swin_base_graph_attr.json'
DATA_DIR='./data'
DATASET_NAME='facial_components'
TEST_TYPE='fixed'                        # fixed or adaptive
RESULTS_DIR='./results'

HOST='127.0.0.1'
PORT='12345'
NUM_GPU=1

CUDA_VISIBLE_DEVICES=0 python test.py \
  --log_name ${LOGNAME} \
  --cfg ${CONFIG} \
  --data_dir ${DATA_DIR} \
  --dataset_name ${DATASET_NAME} \
  --test_type ${TEST_TYPE} \
  --dist-url tcp://${HOST}:${PORT} \
  --world_size ${NUM_GPU} \
  --rank 0 \
  --launcher none \
  --results_dir ${RESULTS_DIR}
