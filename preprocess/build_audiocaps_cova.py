from __future__ import annotations

import argparse
import ast
import csv
import json
import logging
import math
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torchaudio
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


LOGGER = logging.getLogger("build_audiocaps_cova")

DEFAULT_VIDEO_MODEL = "/data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2-vl"
DEFAULT_AUDIO_MODEL = "/data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2-audio"
DEFAULT_OMNI_MODEL = "/data02/pretrained_model/cvr_learn/cvr_model/03_audio_vlm2vec_backbone/qwen2.5-omni"
REQUIRED_SAMPLE_KEYS = (
    "query_id",
    "target_id",
    "text",
    "video_modification_text",
    "audio_modification_text",
)
VIDEO_MOD_KEYS = ("object", "action", "attribute")


@dataclass
class ClipRecord:
    clip_id: str
    youtube_id: str
    start_time: float
    end_time: float
    split: str
    caption: str
    source_row: Dict[str, Any]


@dataclass
class ClipAssets:
    video_path: str
    wav_path: str


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an AudioCaps-to-CoVA compatible dataset.")
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument("--val_csv", type=str, required=True)
    parser.add_argument("--test_csv", type=str, required=True)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--video_model_path", type=str, default=DEFAULT_VIDEO_MODEL)
    parser.add_argument("--audio_model_path", type=str, default=DEFAULT_AUDIO_MODEL)
    parser.add_argument("--omni_model_path", type=str, default=DEFAULT_OMNI_MODEL)
    parser.add_argument("--yt_dlp_bin", type=str, default="yt-dlp")
    parser.add_argument("--ffmpeg_bin", type=str, default="ffmpeg")
    parser.add_argument("--source_video_dir", type=str, default="")
    parser.add_argument("--clip_duration", type=float, default=10.0)
    parser.add_argument("--download_timeout", type=int, default=300)
    parser.add_argument("--limit_per_split", type=int, default=0)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_gallery_size", type=int, default=1000)
    parser.add_argument("--max_new_tokens", type=int, default=196)
    parser.add_argument("--cookies", type=str, default="")
    parser.add_argument("--cookies_from_browser", type=str, default="")
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--mock_models", action="store_true")
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def safe_clip_id(split: str, youtube_id: str, start_time: float) -> str:
    clean_youtube_id = re.sub(r"[^0-9A-Za-z_-]+", "_", youtube_id.strip())
    start_token = f"{int(round(start_time)):06d}"
    return f"{split}_{clean_youtube_id}_{start_token}"


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).strip()


def compare_text(text: str) -> str:
    return normalize_text(text).lower()


def join_non_empty(parts: Sequence[str], sep: str = " ") -> str:
    return sep.join(part for part in (normalize_text(p) for p in parts) if part)


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def infer_field(fieldnames: Sequence[str], candidates: Sequence[str], label: str, required: bool = True) -> Optional[str]:
    normalized = {name.strip().lower(): name for name in fieldnames if name}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    if not required:
        for key, original in normalized.items():
            if any(candidate in key for candidate in candidates):
                return original
        return None
    raise ValueError(f"Cannot infer {label} column from CSV fields: {list(fieldnames)}")


def load_split_records(csv_path: Path, split: str, clip_duration: float, limit: int = 0) -> List[ClipRecord]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        youtube_col = infer_field(fieldnames, ("youtube_id", "youtubeid", "ytid", "youtube"), "youtube_id")
        start_col = infer_field(fieldnames, ("start_time", "start", "start_sec", "start_s"), "start_time")
        caption_col = infer_field(fieldnames, ("caption", "sentence", "text", "description"), "caption")
        end_col = infer_field(fieldnames, ("end_time", "end", "end_sec", "end_s"), "end_time", required=False)
        id_col = infer_field(fieldnames, ("audiocap_id", "audiocaps_id", "audio_id", "cap_id", "id"), "id", required=False)

        records: List[ClipRecord] = []
        for idx, row in enumerate(reader):
            youtube_id = str(row.get(youtube_col, "") or "").strip()
            caption = normalize_text(str(row.get(caption_col, "") or ""))
            if not youtube_id or not caption:
                continue

            try:
                start_time = float(row.get(start_col, 0))
            except Exception:
                continue
            if end_col and str(row.get(end_col, "")).strip():
                try:
                    end_time = float(row[end_col])
                except Exception:
                    end_time = start_time + clip_duration
            else:
                end_time = start_time + clip_duration

            row_id = str(row.get(id_col, "") or "").strip() if id_col else ""
            clip_id = row_id if row_id else safe_clip_id(split, youtube_id, start_time)
            records.append(
                ClipRecord(
                    clip_id=clip_id,
                    youtube_id=youtube_id,
                    start_time=start_time,
                    end_time=end_time,
                    split=split,
                    caption=caption,
                    source_row=row,
                )
            )
            if limit > 0 and len(records) >= limit:
                break
    return records


def run_command(command: Sequence[str], desc: str, timeout: Optional[int] = None) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{desc} timed out after {timeout}s") from exc
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{desc} failed: {stderr[:1200]}")


def find_downloaded_source(cache_dir: Path, youtube_id: str) -> Optional[Path]:
    matches = sorted(cache_dir.glob(f"{youtube_id}.*"))
    return matches[0] if matches else None


def validate_video_file(video_path: Path) -> None:
    if not video_path.exists() or video_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing video file: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, _ = cap.read()
    cap.release()
    if frame_count <= 0 or not ok:
        raise ValueError(f"Video decode failed: {video_path}")


def validate_audio_file(wav_path: Path) -> None:
    if not wav_path.exists() or wav_path.stat().st_size <= 0:
        raise FileNotFoundError(f"Missing wav file: {wav_path}")
    waveform, sample_rate = torchaudio.load(str(wav_path))
    if waveform.numel() == 0 or sample_rate <= 0:
        raise ValueError(f"Audio decode failed: {wav_path}")


def extract_evenly_spaced_frames(video_path: Path, num_frames: int = 4) -> Tuple[tempfile.TemporaryDirectory, List[str]]:
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise ValueError(f"Cannot sample frames from video: {video_path}")

    frame_indices = np.linspace(0, max(frame_count - 1, 0), num=num_frames, dtype=int)
    tmp_dir = tempfile.TemporaryDirectory(prefix="cova_frames_")
    frame_paths: List[str] = []
    last_good_frame = None

    for idx, frame_index in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, frame = cap.read()
        if ok:
            last_good_frame = frame
        elif last_good_frame is not None:
            frame = last_good_frame.copy()
            ok = True
        if not ok or frame is None:
            cap.release()
            tmp_dir.cleanup()
            raise ValueError(f"Failed to decode frame {frame_index} from {video_path}")

        frame_path = Path(tmp_dir.name) / f"frame_{idx:02d}.jpg"
        if not cv2.imwrite(str(frame_path), frame):
            cap.release()
            tmp_dir.cleanup()
            raise ValueError(f"Failed to write frame image: {frame_path}")
        frame_paths.append(str(frame_path))

    cap.release()
    return tmp_dir, frame_paths


def extract_json_object(text: str) -> Dict[str, Any]:
    candidate = text.strip()
    candidate = candidate.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", candidate, flags=re.S)
    if not match:
        raise ValueError(f"No JSON object found in model response: {candidate[:400]}")
    blob = match.group(0)
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(blob)
        if not isinstance(parsed, dict):
            raise ValueError(f"Model response is not a JSON object: {blob[:400]}")
        return parsed


def parse_structured_response(text: str, keys: Sequence[str]) -> Dict[str, str]:
    payload = extract_json_object(text)
    parsed = {key: normalize_text(str(payload.get(key, "") or "")) for key in keys}
    return parsed


def tokenize_for_tfidf(text: str) -> str:
    lowered = normalize_text(text).lower()
    tokens = re.findall(r"[0-9a-z_]+", lowered)
    if tokens:
        return " ".join(tokens)
    return lowered or "__empty__"


def summarize_non_empty(fields: Dict[str, str]) -> int:
    return sum(1 for value in fields.values() if normalize_text(value))


class MockVisionAnnotator:
    def annotate(self, video_path: Path, caption: str) -> Dict[str, str]:
        tokens = re.findall(r"[A-Za-z]+", caption)
        object_text = " ".join(tokens[:5]) if tokens else caption
        action_text = ""
        attribute_text = ""
        for verb in ("running", "walking", "singing", "talking", "playing", "cooking", "driving"):
            if verb in caption.lower():
                action_text = verb
                break
        for attribute in ("indoor", "outdoor", "bright", "dark", "blue", "green", "crowded", "quiet"):
            if attribute in caption.lower():
                attribute_text = attribute
                break
        return {
            "object": object_text,
            "action": action_text,
            "attribute": attribute_text,
        }


class Qwen2VLVisionAnnotator:
    def __init__(self, model_path: str, max_new_tokens: int):
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=224 * 224, max_pixels=1024 * 28 * 28)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
        )
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def annotate(self, video_path: Path, caption: str) -> Dict[str, str]:
        tmp_dir, frame_paths = extract_evenly_spaced_frames(video_path, num_frames=4)
        try:
            prompt = (
                "You receive 4 evenly spaced frames from one 10-second video clip. "
                "Return JSON only with keys object, action, attribute. "
                "Use short English phrases. "
                "object = main entities or objects. "
                "action = dominant visible action. "
                "attribute = scene, environment, color, mood, or appearance. "
                "If uncertain, return an empty string."
            )
            content = [{"type": "image", "path": frame_path} for frame_path in frame_paths]
            content.append({"type": "text", "text": prompt})
            conversation = [{"role": "user", "content": content}]
            inputs = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            generated_ids = [
                output_ids[idx, inputs.input_ids.shape[1]:]
                for idx in range(output_ids.shape[0])
            ]
            output_text = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )[0]
            parsed = parse_structured_response(output_text, VIDEO_MOD_KEYS)
            if summarize_non_empty(parsed) == 0:
                raise ValueError("Vision annotation returned only empty fields")
            return parsed
        finally:
            tmp_dir.cleanup()


class MockAudioAnnotator:
    def annotate(self, wav_path: Path, caption: str) -> Dict[str, str]:
        lower_caption = caption.lower()
        speech_presence = "yes" if any(word in lower_caption for word in ("say", "speech", "talk", "voice", "speaking")) else "uncertain"
        return {
            "audio_events": caption,
            "audio_scene": "",
            "speech_presence": speech_presence,
        }


class Qwen2AudioAnnotator:
    def __init__(self, model_path: str, max_new_tokens: int):
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
        )
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def annotate(self, wav_path: Path, caption: str) -> Dict[str, str]:
        waveform, sample_rate = torchaudio.load(str(wav_path))
        if waveform.ndim > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        target_sr = self.processor.feature_extractor.sampling_rate
        if sample_rate != target_sr:
            waveform = torchaudio.functional.resample(waveform, sample_rate, target_sr)

        audio = waveform.squeeze(0).numpy()
        prompt = (
            "<|audio_bos|><|AUDIO|><|audio_eos|>"
            "Return JSON only with keys audio_events, audio_scene, speech_presence. "
            "Use short English phrases. speech_presence must be yes, no, or uncertain."
        )
        inputs = self.processor(text=prompt, audio=audio, return_tensors="pt")
        inputs = {key: value.to(self.model.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        output_ids = self.model.generate(**inputs, max_length=inputs["input_ids"].shape[1] + self.max_new_tokens)
        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        output_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        parsed = parse_structured_response(output_text, ("audio_events", "audio_scene", "speech_presence"))
        if not parsed["speech_presence"]:
            parsed["speech_presence"] = "uncertain"
        if summarize_non_empty(parsed) == 0:
            raise ValueError("Audio annotation returned only empty fields")
        return parsed


class RuleModificationGenerator:
    @staticmethod
    def _replace_sentence(prefix: str, source_text: str, target_text: str) -> str:
        source_text = normalize_text(source_text)
        target_text = normalize_text(target_text)
        if not target_text or compare_text(source_text) == compare_text(target_text):
            return ""
        if source_text:
            return f"将{prefix}从“{source_text}”改为“{target_text}”"
        return f"将{prefix}改为“{target_text}”"

    def generate(self, query_meta: Dict[str, Any], target_meta: Dict[str, Any]) -> Dict[str, str]:
        q_vision = query_meta["vision"]
        t_vision = target_meta["vision"]
        query_caption = query_meta["caption"]
        target_caption = target_meta["caption"]

        return {
            "object": self._replace_sentence("主体", q_vision.get("object", ""), t_vision.get("object", "")),
            "action": self._replace_sentence("动作", q_vision.get("action", ""), t_vision.get("action", "")),
            "attribute": self._replace_sentence("场景或属性", q_vision.get("attribute", ""), t_vision.get("attribute", "")),
            "audio": self._replace_sentence("音频", query_caption, target_caption),
        }


class OmniModificationGenerator:
    def __init__(self, model_path: str, max_new_tokens: int):
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
        )
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def generate(self, query_meta: Dict[str, Any], target_meta: Dict[str, Any]) -> Dict[str, str]:
        prompt = (
            "你是一个构建 CoVA 检索数据集的助手。"
            "请根据 query 与 target 的结构化描述，只输出 JSON，键必须是 object、action、attribute、audio。"
            "每个值都用中文短句描述“从 query 改到 target 的变化”。"
            "如果该维度没有变化，输出空字符串。"
            "不要输出 Markdown，不要解释。"
            f"\nquery={json.dumps(query_meta, ensure_ascii=False)}"
            f"\ntarget={json.dumps(target_meta, ensure_ascii=False)}"
        )
        conversation = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "你是严谨的数据集构建助手。"}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            },
        ]
        inputs = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        generated_ids = [
            output_ids[idx, inputs.input_ids.shape[1]:]
            for idx in range(output_ids.shape[0])
        ]
        output_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return parse_structured_response(output_text, VIDEO_MOD_KEYS + ("audio",))


class MediaBuilder:
    def __init__(self, args: argparse.Namespace, output_root: Path, summary: Counter):
        self.args = args
        self.output_root = output_root
        self.summary = summary
        self.video_dir = output_root / "video_3fps"
        self.wav_dir = output_root / "wav"
        self.cache_dir = output_root / "_cache" / "source_videos"
        self.source_video_dirs = []
        if args.source_video_dir:
            self.source_video_dirs.append(Path(args.source_video_dir).expanduser())
        self.source_video_dirs.append(self.cache_dir)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.wav_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _find_source_video(self, youtube_id: str) -> Optional[Path]:
        for source_dir in self.source_video_dirs:
            if not source_dir.exists():
                continue
            source_video = find_downloaded_source(source_dir, youtube_id)
            if source_video is not None:
                return source_video
        return None

    def prepare_assets(self, record: ClipRecord) -> Optional[ClipAssets]:
        video_path = self.video_dir / f"{record.clip_id}.mp4"
        wav_path = self.wav_dir / f"{record.clip_id}.wav"

        if video_path.exists() and wav_path.exists():
            try:
                validate_video_file(video_path)
                validate_audio_file(wav_path)
                return ClipAssets(
                    video_path=os.path.relpath(video_path, self.output_root),
                    wav_path=os.path.relpath(wav_path, self.output_root),
                )
            except Exception:
                LOGGER.warning("Rebuilding invalid cached media for %s", record.clip_id)

        source_video = self._find_source_video(record.youtube_id)
        if source_video is None:
            if self.args.no_download:
                self.summary["source_video_missing"] += 1
                LOGGER.warning("Source video missing for %s and download is disabled", record.clip_id)
                return None
            try:
                source_video = self._download_source_video(record.youtube_id)
            except Exception as exc:
                self.summary["download_failed"] += 1
                LOGGER.warning("Download failed for %s: %s", record.clip_id, exc)
                return None

        try:
            self._trim_clip(source_video, video_path, wav_path, record.start_time, record.end_time - record.start_time)
        except Exception as exc:
            self.summary["trim_failed"] += 1
            LOGGER.warning("Trim failed for %s: %s", record.clip_id, exc)
            return None

        try:
            validate_video_file(video_path)
        except Exception as exc:
            self.summary["video_decode_failed"] += 1
            LOGGER.warning("Video validation failed for %s: %s", record.clip_id, exc)
            return None

        try:
            validate_audio_file(wav_path)
        except Exception as exc:
            self.summary["audio_decode_failed"] += 1
            LOGGER.warning("Audio validation failed for %s: %s", record.clip_id, exc)
            return None

        return ClipAssets(
            video_path=os.path.relpath(video_path, self.output_root),
            wav_path=os.path.relpath(wav_path, self.output_root),
        )

    def _download_source_video(self, youtube_id: str) -> Path:
        template = self.cache_dir / f"{youtube_id}.%(ext)s"
        url = f"https://www.youtube.com/watch?v={youtube_id}"
        command = [
            self.args.yt_dlp_bin,
            "--quiet",
            "--no-warnings",
            "--no-progress",
            "--no-overwrites",
            "--merge-output-format",
            "mp4",
            "-f",
            "mp4/best[ext=mp4]/best",
            "-o",
            str(template),
        ]
        if self.args.cookies:
            command.extend(["--cookies", self.args.cookies])
        if self.args.cookies_from_browser:
            command.extend(["--cookies-from-browser", self.args.cookies_from_browser])
        command.append(url)
        run_command(command, f"yt-dlp download for {youtube_id}", timeout=self.args.download_timeout)
        downloaded = find_downloaded_source(self.cache_dir, youtube_id)
        if downloaded is None:
            raise FileNotFoundError(f"yt-dlp did not create a file for {youtube_id}")
        return downloaded

    def _trim_clip(self, source_video: Path, video_out: Path, wav_out: Path, start_time: float, duration: float) -> None:
        duration = max(0.1, duration)
        scale_filter = "fps=3,scale='if(gt(a,1),trunc(oh*a/2)*2,224)':'if(gt(a,1),224,trunc(ow*a/2)*2)'"
        video_command = [
            self.args.ffmpeg_bin,
            "-y",
            "-ss",
            str(start_time),
            "-t",
            str(duration),
            "-i",
            str(source_video),
            "-map",
            "0:v:0",
            "-vf",
            scale_filter,
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video_out),
        ]
        wav_command = [
            self.args.ffmpeg_bin,
            "-y",
            "-ss",
            str(start_time),
            "-t",
            str(duration),
            "-i",
            str(source_video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(wav_out),
        ]
        run_command(video_command, f"ffmpeg clip video for {source_video.name}")
        run_command(wav_command, f"ffmpeg clip wav for {source_video.name}")


def build_annotators(args: argparse.Namespace, summary: Counter) -> Tuple[Any, Any, Any]:
    use_mock = args.mock_models
    if not use_mock and not Path(args.video_model_path).exists():
        LOGGER.warning("Video model path does not exist, falling back to mock annotator: %s", args.video_model_path)
        use_mock = True
    if not use_mock and not Path(args.audio_model_path).exists():
        LOGGER.warning("Audio model path does not exist, falling back to mock annotator: %s", args.audio_model_path)
        use_mock = True
    if not use_mock and not Path(args.omni_model_path).exists():
        LOGGER.warning("Omni model path does not exist, modifications will use rules: %s", args.omni_model_path)

    if use_mock:
        summary["mock_models_enabled"] += 1
        return MockVisionAnnotator(), MockAudioAnnotator(), None

    return (
        Qwen2VLVisionAnnotator(args.video_model_path, args.max_new_tokens),
        Qwen2AudioAnnotator(args.audio_model_path, args.max_new_tokens),
        OmniModificationGenerator(args.omni_model_path, args.max_new_tokens)
        if Path(args.omni_model_path).exists()
        else None,
    )


def load_existing_clip_metadata(output_root: Path) -> Dict[str, Dict[str, Any]]:
    rows = read_jsonl(output_root / "clip_metadata.jsonl")
    return {row["clip_id"]: row for row in rows if row.get("clip_id")}


def annotate_records(
    args: argparse.Namespace,
    records_by_split: Dict[str, List[ClipRecord]],
    output_root: Path,
    summary: Counter,
    vision_annotator: Any,
    audio_annotator: Any,
) -> Dict[str, Dict[str, Any]]:
    existing = load_existing_clip_metadata(output_root)
    media_builder = MediaBuilder(args, output_root, summary)

    all_annotations: Dict[str, Dict[str, Any]] = {}

    for split, records in records_by_split.items():
        summary[f"{split}_source_rows"] = len(records)
        for record in records:
            cached = existing.get(record.clip_id)
            if cached and cached.get("status") == "ok":
                video_rel = cached.get("video_path", "")
                wav_rel = cached.get("wav_path", "")
                if (output_root / video_rel).exists() and (output_root / wav_rel).exists():
                    all_annotations[record.clip_id] = cached
                    summary[f"{split}_reused_annotations"] += 1
                    continue

            assets = media_builder.prepare_assets(record)
            if assets is None:
                summary[f"{split}_media_failed"] += 1
                continue

            try:
                vision = vision_annotator.annotate(output_root / assets.video_path, record.caption)
            except Exception as exc:
                summary["vlm_failed"] += 1
                summary[f"{split}_annotation_failed"] += 1
                LOGGER.warning("Vision annotation failed for %s: %s", record.clip_id, exc)
                continue

            try:
                audio = audio_annotator.annotate(output_root / assets.wav_path, record.caption)
            except Exception as exc:
                summary["alm_failed"] += 1
                summary[f"{split}_annotation_failed"] += 1
                LOGGER.warning("Audio annotation failed for %s: %s", record.clip_id, exc)
                continue

            metadata = {
                "clip_id": record.clip_id,
                "youtube_id": record.youtube_id,
                "start_time": record.start_time,
                "end_time": record.end_time,
                "split": record.split,
                "caption": record.caption,
                "video_path": assets.video_path,
                "wav_path": assets.wav_path,
                "vision": vision,
                "audio": audio,
                "status": "ok",
            }
            all_annotations[record.clip_id] = metadata
            summary[f"{split}_annotated_clips"] += 1

    clip_rows = [all_annotations[key] for key in sorted(all_annotations.keys())]
    write_jsonl(output_root / "clip_metadata.jsonl", clip_rows)
    return all_annotations


def build_pair_texts(metadata: Dict[str, Any]) -> Tuple[str, str]:
    visual_text = join_non_empty(
        (
            metadata["vision"].get("object", ""),
            metadata["vision"].get("action", ""),
            metadata["vision"].get("attribute", ""),
        )
    )
    audio_text = join_non_empty(
        (
            metadata.get("caption", ""),
            metadata["audio"].get("audio_events", ""),
            metadata["audio"].get("audio_scene", ""),
            metadata["audio"].get("speech_presence", ""),
        )
    )
    return tokenize_for_tfidf(visual_text), tokenize_for_tfidf(audio_text)


def has_any_change(rule_mods: Dict[str, str]) -> bool:
    return any(normalize_text(value) for value in rule_mods.values())


def compose_text(rule_or_model_mods: Dict[str, str]) -> str:
    return "；".join(
        normalize_text(rule_or_model_mods[key])
        for key in ("object", "action", "attribute", "audio")
        if normalize_text(rule_or_model_mods[key])
    )


def select_pairs_for_split(
    split: str,
    clip_ids: List[str],
    annotations: Dict[str, Dict[str, Any]],
    rule_generator: RuleModificationGenerator,
    omni_generator: Optional[Any],
    top_k: int,
    summary: Counter,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if len(clip_ids) < 2:
        return [], []

    metas = [annotations[clip_id] for clip_id in clip_ids]
    visual_docs = []
    audio_docs = []
    for meta in metas:
        visual_text, audio_text = build_pair_texts(meta)
        visual_docs.append(visual_text)
        audio_docs.append(audio_text)

    visual_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    audio_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    visual_matrix = visual_vectorizer.fit_transform(visual_docs)
    audio_matrix = audio_vectorizer.fit_transform(audio_docs)
    combined = hstack(
        [
            visual_matrix * math.sqrt(0.7),
            audio_matrix * math.sqrt(0.3),
        ],
        format="csr",
    )

    neighbor_count = min(top_k + 1, len(clip_ids))
    knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=neighbor_count, n_jobs=-1)
    knn.fit(combined)
    distances, indices = knn.kneighbors(combined, return_distance=True)

    pair_rows: List[Dict[str, Any]] = []
    pair_metadata_rows: List[Dict[str, Any]] = []
    used_unordered_pairs = set()

    for row_idx, query_meta in enumerate(metas):
        selected = None
        selected_meta = None

        for neighbor_rank, target_idx in enumerate(indices[row_idx]):
            if target_idx == row_idx:
                continue
            target_meta = metas[target_idx]
            pair_key = tuple(sorted((query_meta["clip_id"], target_meta["clip_id"])))
            if pair_key in used_unordered_pairs:
                continue

            rule_mods = rule_generator.generate(query_meta, target_meta)
            if not has_any_change(rule_mods):
                continue

            fallback_used = False
            mods = rule_mods
            if omni_generator is not None:
                try:
                    candidate_mods = omni_generator.generate(query_meta, target_meta)
                    if has_any_change(candidate_mods):
                        mods = candidate_mods
                    else:
                        fallback_used = True
                        summary["json_fallback_count"] += 1
                except Exception as exc:
                    fallback_used = True
                    summary["json_fallback_count"] += 1
                    LOGGER.warning(
                        "Omni generation failed for %s -> %s: %s",
                        query_meta["clip_id"],
                        target_meta["clip_id"],
                        exc,
                    )

            text = compose_text(mods)
            if not text:
                continue

            visual_similarity = float(visual_matrix[row_idx].multiply(visual_matrix[target_idx]).sum())
            audio_similarity = float(audio_matrix[row_idx].multiply(audio_matrix[target_idx]).sum())
            combined_similarity = 1.0 - float(distances[row_idx][neighbor_rank])

            selected = {
                "query_id": query_meta["clip_id"],
                "target_id": target_meta["clip_id"],
                "text": text,
                "video_modification_text": {
                    "object": mods["object"],
                    "action": mods["action"],
                    "attribute": mods["attribute"],
                },
                "audio_modification_text": mods["audio"],
            }
            selected_meta = {
                "split": split,
                "query_id": query_meta["clip_id"],
                "target_id": target_meta["clip_id"],
                "query_caption": query_meta["caption"],
                "target_caption": target_meta["caption"],
                "visual_similarity": round(visual_similarity, 6),
                "audio_similarity": round(audio_similarity, 6),
                "combined_similarity": round(combined_similarity, 6),
                "fallback_used": fallback_used,
                "query_vision": query_meta["vision"],
                "target_vision": target_meta["vision"],
                "query_audio": query_meta["audio"],
                "target_audio": target_meta["audio"],
                "mods": mods,
            }
            used_unordered_pairs.add(pair_key)
            break

        if selected is None:
            summary["pairing_failed"] += 1
            summary[f"{split}_pairing_failed"] += 1
            continue

        pair_rows.append(selected)
        pair_metadata_rows.append(selected_meta)

    return pair_rows, pair_metadata_rows


def validate_dataset(output_root: Path) -> Dict[str, Any]:
    train_path = output_root / "train.json"
    test_path = output_root / "test.json"
    gallery_path = output_root / "gallery.json"

    issues: List[str] = []
    coverage = {}

    for path in (train_path, test_path, gallery_path):
        if not path.exists():
            issues.append(f"Missing file: {path.name}")

    if issues:
        return {"ok": False, "issues": issues, "coverage": coverage}

    train_rows = json.loads(train_path.read_text(encoding="utf-8"))
    test_rows = json.loads(test_path.read_text(encoding="utf-8"))
    gallery_ids = json.loads(gallery_path.read_text(encoding="utf-8"))

    for split, rows in (("train", train_rows), ("test", test_rows)):
        field_counter = Counter()
        for idx, row in enumerate(rows):
            for key in REQUIRED_SAMPLE_KEYS:
                if key not in row:
                    issues.append(f"{split}[{idx}] missing key: {key}")
            if not normalize_text(row.get("text", "")):
                issues.append(f"{split}[{idx}] has empty text")
            if not isinstance(row.get("video_modification_text", None), dict):
                issues.append(f"{split}[{idx}] video_modification_text is not a dict")
                continue
            for mod_key in VIDEO_MOD_KEYS:
                if normalize_text(row["video_modification_text"].get(mod_key, "")):
                    field_counter[mod_key] += 1
            if normalize_text(row.get("audio_modification_text", "")):
                field_counter["audio"] += 1

            for clip_key in ("query_id", "target_id"):
                clip_id = row.get(clip_key, "")
                video_exists = any((output_root / "video_3fps" / f"{clip_id}.{ext}").exists() for ext in ("mp4", "mkv", "webm"))
                wav_exists = (output_root / "wav" / f"{clip_id}.wav").exists()
                if not video_exists:
                    issues.append(f"{split}[{idx}] missing video for {clip_key}={clip_id}")
                if not wav_exists:
                    issues.append(f"{split}[{idx}] missing wav for {clip_key}={clip_id}")

        coverage[split] = dict(field_counter)
        if field_counter["audio"] == 0:
            issues.append(f"{split} has zero non-empty audio_modification_text rows")
        if field_counter["action"] == 0:
            issues.append(f"{split} has zero non-empty action rows")
        if field_counter["attribute"] == 0:
            issues.append(f"{split} has zero non-empty attribute rows")

    if not gallery_ids:
        issues.append("gallery.json is empty")
    else:
        for clip_id in gallery_ids:
            video_exists = any((output_root / "video_3fps" / f"{clip_id}.{ext}").exists() for ext in ("mp4", "mkv", "webm"))
            wav_exists = (output_root / "wav" / f"{clip_id}.wav").exists()
            if not video_exists:
                issues.append(f"gallery missing video for clip_id={clip_id}")
            if not wav_exists:
                issues.append(f"gallery missing wav for clip_id={clip_id}")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "coverage": coverage,
        "train_size": len(train_rows),
        "test_size": len(test_rows),
        "gallery_size": len(gallery_ids),
    }


def build_summary_payload(
    args: argparse.Namespace,
    summary: Counter,
    validation: Dict[str, Any],
    train_pairs: List[Dict[str, Any]],
    test_pairs: List[Dict[str, Any]],
    gallery_ids: List[str],
) -> Dict[str, Any]:
    return {
        "paths": {
            "train_json": "train.json",
            "test_json": "test.json",
            "gallery_json": "gallery.json",
            "clip_metadata": "clip_metadata.jsonl",
            "pair_metadata": "pair_metadata.jsonl",
            "features_path": "video_3fps",
            "audio_path": "wav",
        },
        "counts": dict(summary),
        "dataset": {
            "train_pairs": len(train_pairs),
            "test_pairs": len(test_pairs),
            "gallery_ids": len(gallery_ids),
        },
        "validation": validation,
        "settings": {
            "clip_duration": args.clip_duration,
            "top_k": args.top_k,
            "min_gallery_size": args.min_gallery_size,
            "limit_per_split": args.limit_per_split,
            "video_model_path": args.video_model_path,
            "audio_model_path": args.audio_model_path,
            "omni_model_path": args.omni_model_path,
            "mock_models": args.mock_models,
        },
    }


def build_dataset(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if args.validate_only:
        validation = validate_dataset(output_root)
        dump_json(output_root / "build_summary.json", {"validation": validation})
        if validation["ok"]:
            LOGGER.info("Validation passed.")
            return 0
        LOGGER.error("Validation failed with %d issues.", len(validation["issues"]))
        return 1

    limit = args.limit_per_split if args.limit_per_split > 0 else 0
    records_by_split = {
        "train": load_split_records(Path(args.train_csv), "train", args.clip_duration, limit=limit),
        "val": load_split_records(Path(args.val_csv), "val", args.clip_duration, limit=limit),
        "test": load_split_records(Path(args.test_csv), "test", args.clip_duration, limit=limit),
    }

    summary = Counter()
    vision_annotator, audio_annotator, omni_generator = build_annotators(args, summary)
    annotations = annotate_records(
        args,
        records_by_split,
        output_root,
        summary,
        vision_annotator,
        audio_annotator,
    )

    annotations_by_split: Dict[str, List[str]] = defaultdict(list)
    for clip_id, metadata in annotations.items():
        annotations_by_split[metadata["split"]].append(clip_id)

    rule_generator = RuleModificationGenerator()

    train_pairs, train_pair_metadata = select_pairs_for_split(
        "train",
        sorted(annotations_by_split["train"]),
        annotations,
        rule_generator,
        omni_generator,
        args.top_k,
        summary,
    )
    test_pairs, test_pair_metadata = select_pairs_for_split(
        "test",
        sorted(annotations_by_split["test"]),
        annotations,
        rule_generator,
        omni_generator,
        args.top_k,
        summary,
    )

    val_gallery_ids = sorted(annotations_by_split["val"])
    gallery_ids = list(val_gallery_ids)
    if len(gallery_ids) < args.min_gallery_size:
        used_test_ids = {row["query_id"] for row in test_pairs} | {row["target_id"] for row in test_pairs}
        for clip_id in sorted(annotations_by_split["test"]):
            if clip_id not in used_test_ids and clip_id not in gallery_ids:
                gallery_ids.append(clip_id)
            if len(gallery_ids) >= args.min_gallery_size:
                break

    dump_json(output_root / "train.json", train_pairs)
    dump_json(output_root / "test.json", test_pairs)
    dump_json(output_root / "gallery.json", gallery_ids)
    write_jsonl(output_root / "pair_metadata.jsonl", train_pair_metadata + test_pair_metadata)

    validation = validate_dataset(output_root)
    summary_payload = build_summary_payload(args, summary, validation, train_pairs, test_pairs, gallery_ids)
    dump_json(output_root / "build_summary.json", summary_payload)

    if validation["ok"]:
        LOGGER.info(
            "Build finished. train=%d test=%d gallery=%d",
            len(train_pairs),
            len(test_pairs),
            len(gallery_ids),
        )
        return 0

    LOGGER.error("Build finished with validation issues:")
    for issue in validation["issues"][:20]:
        LOGGER.error("  %s", issue)
    return 1


def main() -> int:
    args = parse_args()
    setup_logging(args.verbose)
    return build_dataset(args)


if __name__ == "__main__":
    raise SystemExit(main())
