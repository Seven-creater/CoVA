#!/usr/bin/env bash
set -euo pipefail

TRAIN_CSV=${TRAIN_CSV:-/path/to/audiocaps/train.csv}
VAL_CSV=${VAL_CSV:-/path/to/audiocaps/val.csv}
TEST_CSV=${TEST_CSV:-/path/to/audiocaps/test.csv}
OUTPUT_ROOT=${OUTPUT_ROOT:-./dataset/audiocaps_cova}

VIDEO_MODEL_PATH=${VIDEO_MODEL_PATH:-/data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2-vl}
AUDIO_MODEL_PATH=${AUDIO_MODEL_PATH:-/data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2-audio}
OMNI_MODEL_PATH=${OMNI_MODEL_PATH:-/data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2.5-omni}

YT_DLP_BIN=${YT_DLP_BIN:-yt-dlp}
FFMPEG_BIN=${FFMPEG_BIN:-ffmpeg}
SOURCE_VIDEO_DIR=${SOURCE_VIDEO_DIR:-}
DOWNLOAD_TIMEOUT=${DOWNLOAD_TIMEOUT:-300}
NO_DOWNLOAD=${NO_DOWNLOAD:-0}
LIMIT_PER_SPLIT=${LIMIT_PER_SPLIT:-0}
TOP_K=${TOP_K:-20}
MIN_GALLERY_SIZE=${MIN_GALLERY_SIZE:-1000}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-196}
COOKIES=${COOKIES:-}
COOKIES_FROM_BROWSER=${COOKIES_FROM_BROWSER:-}

CMD=(
  python preprocess/build_audiocaps_cova.py
  --train_csv "${TRAIN_CSV}"
  --val_csv "${VAL_CSV}"
  --test_csv "${TEST_CSV}"
  --output_root "${OUTPUT_ROOT}"
  --video_model_path "${VIDEO_MODEL_PATH}"
  --audio_model_path "${AUDIO_MODEL_PATH}"
  --omni_model_path "${OMNI_MODEL_PATH}"
  --yt_dlp_bin "${YT_DLP_BIN}"
  --ffmpeg_bin "${FFMPEG_BIN}"
  --download_timeout "${DOWNLOAD_TIMEOUT}"
  --limit_per_split "${LIMIT_PER_SPLIT}"
  --top_k "${TOP_K}"
  --min_gallery_size "${MIN_GALLERY_SIZE}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
)

if [[ -n "${SOURCE_VIDEO_DIR}" ]]; then
  CMD+=(--source_video_dir "${SOURCE_VIDEO_DIR}")
fi

if [[ "${NO_DOWNLOAD}" == "1" ]]; then
  CMD+=(--no_download)
fi

if [[ -n "${COOKIES}" ]]; then
  CMD+=(--cookies "${COOKIES}")
fi

if [[ -n "${COOKIES_FROM_BROWSER}" ]]; then
  CMD+=(--cookies_from_browser "${COOKIES_FROM_BROWSER}")
fi

CMD+=("$@")
"${CMD[@]}"
