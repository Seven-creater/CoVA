#!/usr/bin/env bash
set -euo pipefail

export MKL_NUM_THREADS=${MKL_NUM_THREADS:-24}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-24}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-24}

DATA_ROOT=${DATA_ROOT:-./dataset/audiocaps_cova}
OUTPUT_DIR=${OUTPUT_DIR:-./ckpts/audiocaps_cova}
RPORT=${RPORT:-$(shuf -i 10000-19999 -n 1)}
NPROC_PER_NODE=${NPROC_PER_NODE:-4}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

EPOCHS=${EPOCHS:-10}
BATCH_SIZE=${BATCH_SIZE:-64}
BATCH_SIZE_VAL=${BATCH_SIZE_VAL:-64}
NUM_THREAD_READER=${NUM_THREAD_READER:-12}
MAX_WORDS=${MAX_WORDS:-32}
MAX_FRAMES=${MAX_FRAMES:-8}
EVAL_MAX_FRAMES=${EVAL_MAX_FRAMES:-8}
LR=${LR:-1e-4}
SEED=${SEED:-42}

torchrun \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port "${RPORT}" \
  main_task_retrieval.py \
  --do_train \
  --num_thread_reader "${NUM_THREAD_READER}" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --batch_size_val "${BATCH_SIZE_VAL}" \
  --n_display 50 \
  --seed "${SEED}" \
  --train_json "${DATA_ROOT}/train.json" \
  --test_json "${DATA_ROOT}/test.json" \
  --gallery_json "${DATA_ROOT}/gallery.json" \
  --features_path "${DATA_ROOT}/video_3fps" \
  --audio_path "${DATA_ROOT}/wav" \
  --output_dir "${OUTPUT_DIR}" \
  --lr "${LR}" \
  --max_words "${MAX_WORDS}" \
  --max_frames "${MAX_FRAMES}" \
  --eval_max_frames "${EVAL_MAX_FRAMES}" \
  --datatype cova \
  --feature_framerate 1 \
  --coef_lr 1e-4 \
  --freeze_layer_num 12 \
  --slice_framepos 2 \
  --loose_type \
  --linear_patch 2d \
  --sim_header seqTransf \
  --pretrained_clip_name ViT-B/32 \
  --temperature 1.0 \
  --warmup_proportion 0.1 \
  --cross_num_hidden_layers 4 \
  --audio_query_layers 4 \
  --beta 0.2 \
  --margin_BD 0.1 \
  --gradient_accumulation_steps 1 \
  "$@"
