# CoVA: Text-guided Composed Video Retrieval For Audio-Visual Content
Implement of paper: [CoVA: Text-guided Composed Video Retrieval For Audio-Visual Content](https://perceptualai-lab.github.io/CoVA/)

## 🔍 Project Page

Visit our project page for additional information and interactive examples:
* **[CoVA: Text-guided Composed Video Retrieval For Audio-Visual Content](https://perceptualai-lab.github.io/CoVA/)**

## 🐳 Docker

Our implementation is also available as a Docker image:
* [Docker Hub](https://hub.docker.com/repository/docker/qkenr0804/goal/general)

```bash
# Pull the image
docker push jshfu/cova:latest
```

## 🏋️ Pre-trained Weights

Download CLIP (ViT-B/32) weight,
```bash
wget -P ./modules https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt
```

Download CLIP (ViT-B/16) weight,
```bash
wget -P ./modules https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt
```

Download AST weight from [AST](https://github.com/YuanGongND/ast) (Pretrained Models 1:"Full AudioSet, 10 tstride, 10 fstride, with Weight Averaging (0.459 mAP)").

## 📊 Datasets

Please download the datasets from the links below:

* AudioCaps Dataset
    * [Download link](https://audiocaps.github.io/)

## 🚀 Training

```bash
sh run.sh
```

## AudioCaps 2.0 -> CoVA Builder

This repo now includes an automated builder that turns AudioCaps metadata into a CoVA-compatible AV retrieval dataset without manual filtering.

Generated output layout:

```text
dataset/audiocaps_cova/
  train.json
  test.json
  gallery.json
  build_summary.json
  clip_metadata.jsonl
  pair_metadata.jsonl
  video_3fps/
  wav/
```

Main builder entry:

```bash
python preprocess/build_audiocaps_cova.py \
  --train_csv /path/to/audiocaps/train.csv \
  --val_csv /path/to/audiocaps/val.csv \
  --test_csv /path/to/audiocaps/test.csv \
  --output_root ./dataset/audiocaps_cova
```

Server-friendly wrapper:

```bash
TRAIN_CSV=/path/to/train.csv \
VAL_CSV=/path/to/val.csv \
TEST_CSV=/path/to/test.csv \
OUTPUT_ROOT=./dataset/audiocaps_cova \
sh run_build_audiocaps_cova.sh
```

Default local model paths used by the builder:

```text
Qwen2-VL-7B-Instruct:    /data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2-vl
Qwen2-Audio-7B-Instruct: /data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2-audio
Qwen2.5-Omni-7B:        /data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2.5-omni
```

The builder expects `yt-dlp` and `ffmpeg` to be available on the server. If a source clip cannot be downloaded, trimmed, decoded, or annotated, it is skipped and recorded in `build_summary.json`.

If the server cannot access YouTube, pre-download the source videos on another machine and place them in a directory with filenames like `{youtube_id}.mp4`, `{youtube_id}.mkv`, or `{youtube_id}.webm`. Then run the builder with:

```bash
SOURCE_VIDEO_DIR=/path/to/predownloaded/source_videos \
NO_DOWNLOAD=1 \
TRAIN_CSV=/path/to/train.csv \
VAL_CSV=/path/to/val.csv \
TEST_CSV=/path/to/test.csv \
OUTPUT_ROOT=./dataset/audiocaps_cova \
sh run_build_audiocaps_cova.sh
```

You can also pre-place already trimmed clips under `OUTPUT_ROOT/video_3fps/{clip_id}.mp4` and `OUTPUT_ROOT/wav/{clip_id}.wav`; the builder will reuse valid cached clip media.

Training on the generated dataset:

```bash
DATA_ROOT=./dataset/audiocaps_cova \
OUTPUT_DIR=./ckpts/audiocaps_cova \
sh run_audiocaps_cova.sh
```

Smoke-build suggestion before a full run:

```bash
TRAIN_CSV=/path/to/train.csv \
VAL_CSV=/path/to/val.csv \
TEST_CSV=/path/to/test.csv \
OUTPUT_ROOT=./dataset/audiocaps_cova_smoke \
sh run_build_audiocaps_cova.sh --limit_per_split 50 --verbose
```
