#!/bin/bash
# ============================================================
# DPGG Test Script (facial_attributes)
# ============================================================

LOGNAME='your_training_log_name'         # <-- CHANGE THIS
CONFIG='./configs/swin_base_graph_attr.json'
DATA_DIR='./data'
DATASET_NAME='facial_attributes'
TEST_TYPE='fixed'                        # fixed or adaptive
RESULTS_DIR='./results'

HOST='127.0.0.1'
PORT='12346'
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
