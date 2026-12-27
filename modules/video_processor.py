"""FFmpeg-native video analysis, subject tracking, captions, and rendering."""
from __future__ import annotations

import re
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import (
    ANALYSIS_FRAME_COUNT,
    CAPTION_FONT_SIZE,
    CAPTION_HIGHLIGHT_COLOR,
    CAPTION_ELEGANT_COLOR,
    CAPTION_MAX_CHARS_PER_LINE,
    CAPTION_MAX_WORDS_PER_LINE,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    SMART_CROP_SAMPLES,
    TARGET_ASPECT_RATIO,
    TRACKING_MAX_PAN_PER_SAMPLE,
    TRACKING_SPEAKER_SWITCH_MARGIN,
    TRACKING_REACTION_BOOST,
    RENDER_CRF,
    RENDER_PRESET,
    RENDER_MAXRATE_SHORT,
    RENDER_MAXRATE_MEDIUM,
    RENDER_MAXRATE_LONG,
    RENDER_BUFSIZE_MULTIPLIER,
    RENDER_AUDIO_BITRATE,
    TRACKING_MIN_X,
    TRACKING_MAX_X,
    EDITORIAL_MIN_SUBJECT_AREA,
    EDITORIAL_SWITCH_MARGIN,
    EDITORIAL_TWO_SUBJECT_MAX_GAP,
    EDITORIAL_SMOOTH_ALPHA,
    LOUDNESS_TARGET_LUFS,
    LOUDNESS_TARGET_TP,
    LOUDNESS_TARGET_LRA,
    PACING_MIN_GAP_TO_CUT,
    PACING_CUT_PAD,
    PACING_MIN_SEGMENT,
    REFRAME_EDITORIAL_ROUTE_MIN_CONFIDENCE,
    LETTERBOX_DETECTION_ENABLED,
    LETTERBOX_BLACK_THRESHOLD,
    LETTERBOX_DETECT_DURATION,
    LETTERBOX_MIN_BAR_PX,
    AUDIO_HIGHPASS_HZ,
    AUDIO_DENOISE_NOISE_FLOOR_DB,
    ENABLE_FRAMING_DECISION,
    FRAMING_DECISION_SAMPLES,
    ALLOW_PADDING_FALLBACK,
    PADDING_BLUR_BACKGROUND,
    SPEAKER_INTELLIGENCE_SAMPLE_FPS,
    SPEAKER_INTELLIGENCE_MAX_SAMPLES,
)
from .platforms import PlatformProfile, get_platform_profile
from .ffmpeg_utils import detect_letterbox_bars, find_ffmpeg, probe_media, run_command, validate_media_file
from .shot_detector import shot_intervals
from .reframing import CameraState, ReframeMode, estimate_camera_path, classify_content, perceive
from .observability import log_event
from .speaker_intelligence import active_speakers_at, map_speakers_to_faces
from .edit_timeline import EditDecisionList
from .framing import (
    CameraMotionConfig,
    ClipFramingPlan,
    FramingAction,
    FramingDecision,
    ShotPlan,
    TargetTracker,
    TrackedTarget,
    choose_padding_style,
    decide_framing,
    plan_shot,
    split_into_shots,
    stitch_camera_path,
)
from .subject_detection import (
    detect_faces as _detect_faces,
    detect_people as _detect_people,
    subject_candidates as _subject_candidates,
    detect_subject_center as _detect_subject_center,
)
from .captions import CaptionEngine, CaptionConfig, build_config, resolve_style_name
from .captions.config import infer_caption_language
from .audio_engine import (
    build_select_expr,
    clean_audio_filter,
    detect_internal_silences,
    loudnorm_filter,
    plan_jump_cuts,
    removed_duration,
)


def _fmt_ass_time(seconds: float) -> str:
    # ASS uses centiseconds. Round the *total* time first so carries across
    # 59.99 -> 60.00 and 3599.99 -> 3600.00 normalize correctly.
    total_cs = max(0, int(round(float(seconds) * 100.0)))
    total_seconds, cs = divmod(total_cs, 100)
    h, rem = divmod(total_seconds, 3600)
    m, s_int = divmod(rem, 60)
    return f"{h}:{m:02d}:{s_int:02d}.{cs:02d}"


def _clean_caption_text(text: str) -> str:
    """Remove stray separator characters and normalize whitespace."""
    value = str(text)
    # These can leak from transcript/segmentation formats. They are never
    # useful as visible caption characters.
    for token in ("|", "¦", "｜", "∣", "┃", "│"):
        value = value.replace(token, " ")
    value = value.replace("\\", " ")
    return re.sub(r"\s+", " ", value).strip()


def _ass_escape(text: str) -> str:
    """Escape visible ASS characters without breaking the line-break token."""
    value = str(text)
    # Preserve the literal ASS newline token while stripping stray backslashes.
    value = value.replace("\\N", "\u0000")
    for token in ("|", "¦", "｜", "∣", "┃", "│"):
        value = value.replace(token, " ")
    value = value.replace("\\", " ")
    value = value.replace("{", "\\{").replace("}", "\\}")
    value = re.sub(r"[ \t]+", " ", value).strip()
    return value.replace("\u0000", "\\N")


def _wrap_caption(text: str, max_words: int = CAPTION_MAX_WORDS_PER_LINE, max_chars: int = CAPTION_MAX_CHARS_PER_LINE, max_lines: int = 2) -> str:
    words = _clean_caption_text(text).split()
    if not words:
        return ""
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join(current + [word])
        if current and (len(current) >= max_words or len(trial) > max_chars):
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return r"\N".join(lines[:max_lines])


def _caption_events(
    transcript: list[dict[str, Any]],
    start_time: float,
    end_time: float,
    profile: PlatformProfile,
    word_by_word: bool = False,
) -> list[tuple[float, float, str]]:
    """Build word-timed, non-overlapping caption events.

    Transcript providers usually expose cue-level timings, not word-level
    timings. We estimate word timestamps inside each cue and then group words
    into compact 1–2 line caption cards. This avoids missing words, delayed
    cards, and old captions lingering under new ones.

    If `word_by_word` is set, grouping is skipped entirely and every word
    becomes its own caption event (one word on screen at a time), each timed
    to its own estimated or transcribed word window.
    """
    clip_start = float(start_time)
    clip_end = float(end_time)
    clip_duration = max(0.1, clip_end - clip_start)

    entries: list[tuple[float, float, str]] = []
    for entry in transcript or []:
        try:
            cue_start = float(entry.get("start", 0.0))
            cue_duration = max(0.05, float(entry.get("duration", 0.0)))
        except (TypeError, ValueError):
            continue
        text = _clean_caption_text(entry.get("text", ""))
        if text:
            entries.append((cue_start, cue_start + cue_duration, text))

    entries.sort(key=lambda item: item[0])
    if not entries:
        return []

    # Convert cue-level timing to estimated word-level timing. The next cue's
    # start is used as the preferred boundary so a stale provider duration
    # cannot keep a caption visible after the next phrase begins.
    word_items: list[tuple[float, float, str]] = []
    for i, (cue_start, cue_end, text) in enumerate(entries):
        if cue_end <= clip_start or cue_start >= clip_end:
            continue

        next_start = entries[i + 1][0] if i + 1 < len(entries) else cue_end
        effective_end = min(clip_end, max(cue_start + 0.05, next_start))
        effective_start = max(clip_start, cue_start)
        if effective_end <= effective_start:
            continue

        words = text.split()
        if not words:
            continue

        # Prefer true word timestamps from faster-whisper when present.
        raw_words = entry.get("words")
        timed_words: list[tuple[float, float, str]] = []
        if isinstance(raw_words, list):
            for raw_word in raw_words:
                try:
                    word_text = str(raw_word.get("word", "")).strip()
                    w0 = float(raw_word.get("start", effective_start))
                    w1 = float(raw_word.get("end", w0 + 0.08))
                except (AttributeError, TypeError, ValueError):
                    continue
                if word_text and w1 > w0 and w1 > clip_start and w0 < clip_end:
                    timed_words.append((max(clip_start, w0), min(clip_end, w1), word_text))

        if timed_words and len(timed_words) >= max(1, len(words) // 2):
            word_items.extend(timed_words)
        else:
            span = max(0.05, effective_end - effective_start)
            # Equal word timing remains the robust fallback for cue-only subtitles.
            for word_index, word in enumerate(words):
                w0 = effective_start + span * (word_index / len(words))
                w1 = effective_start + span * ((word_index + 1) / len(words))
                word_items.append((w0, w1, word))

    if not word_items:
        return []

    max_words = 1 if word_by_word else max(1, int(profile.caption_max_words_per_line))
    max_lines = 1 if word_by_word else max(1, int(profile.caption_max_lines))
    max_words_per_event = max_words * max_lines
    max_chars = max(8, int(profile.caption_max_chars_per_line))

    # Group sequential words, preserving every word exactly once.
    groups: list[tuple[float, float, str]] = []
    current: list[tuple[float, float, str]] = []

    def fits(candidate: list[tuple[float, float, str]]) -> bool:
        if len(candidate) > max_words_per_event:
            return False
        wrapped = _wrap_caption(
            " ".join(item[2] for item in candidate),
            max_words=max_words,
            max_chars=max_chars,
            max_lines=max_lines,
        )
        if not wrapped:
            return False
        if len(wrapped.split(r"\N")) > max_lines:
            return False
        # Detect truncation: every source word must survive the wrapping.
        return wrapped.replace(r"\N", " ").split() == [item[2] for item in candidate]

    for word in word_items:
        candidate = current + [word]
        if current and not fits(candidate):
            groups.append((current[0][0], current[-1][1], " ".join(item[2] for item in current)))
            current = [word]
        else:
            current = candidate
    if current:
        groups.append((current[0][0], current[-1][1], " ".join(item[2] for item in current)))

    if not groups:
        return []

    # Turn groups into contiguous caption cards. Each card disappears before
    # the next one begins, eliminating lingering/overlapping text.
    events: list[tuple[float, float, str]] = []
    epsilon = 0.01
    for i, (group_start_abs, group_end_abs, raw_text) in enumerate(groups):
        rel_start = max(0.0, group_start_abs - clip_start)
        if i + 1 < len(groups):
            next_rel_start = max(0.0, groups[i + 1][0] - clip_start)
            rel_end = min(clip_duration, max(rel_start + 0.08, next_rel_start - epsilon))
        else:
            rel_end = min(clip_duration, max(rel_start + 0.08, group_end_abs - clip_start))

        caption = _wrap_caption(
            raw_text,
            max_words=max_words,
            max_chars=max_chars,
            max_lines=max_lines,
        )
        if not caption or rel_end <= rel_start:
            continue

        # Guarantee no overlap with the previous event.
        if events and rel_start < events[-1][1]:
            rel_start = events[-1][1]
        if rel_end - rel_start >= 0.05:
            events.append((round(rel_start, 3), round(rel_end, 3), caption))

    return events


def _write_ass(path: Path, events: list[tuple[float, float, str]], style: str = "bold", profile: PlatformProfile | None = None) -> None:
    # Tuples are: (font, size, primary, outline, outline_w, shadow, bold, align, margin_v, spacing)
    styles = {
        "minimal": ("Arial", max(48, CAPTION_FONT_SIZE - 12), "&H00FFFFFF", "&H00000000", 2, 3, 1, 2, 70, 0),
        "bold": ("Arial", CAPTION_FONT_SIZE, "&H00FFFFFF", "&H00000000", 4, 3, 1, 5, 620, 0),
        "highlight": ("Arial", CAPTION_FONT_SIZE + 2, CAPTION_HIGHLIGHT_COLOR, "&H00000000", 4, 3, 1, 5, 620, 0),
        # Refined, editorial look: lighter weight, soft ivory instead of pure
        # white, a thin low-contrast outline instead of a heavy black stroke,
        # gentle letter-spacing, and lower-third placement instead of
        # screen-center. "Helvetica Neue" is used where available and falls
        # back gracefully via fontconfig substitution if the render machine
        # doesn't have it installed; swap for any elegant sans/serif you have.
        "elegant": ("Helvetica Neue", CAPTION_FONT_SIZE - 8, CAPTION_ELEGANT_COLOR, "&H001A1A1A", 1, 1, 0, 2, 110, 1),
    }
    font, size, primary, outline, outline_w, shadow, bold, align, margin_v, spacing = styles.get(style, styles["bold"])
    if profile is not None:
        margin_v = profile.caption_margin_v
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font},{size},{primary},{primary},{outline},&H00000000,{bold},0,0,0,100,100,{spacing},0,1,{outline_w},{shadow},{align},50,50,{margin_v},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for rel_start, rel_end, text in events:
        lines.append(f"Dialogue: 0,{_fmt_ass_time(rel_start)},{_fmt_ass_time(rel_end)},Default,,0,0,0,,{_ass_escape(text)}")
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def _face_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def _face_area_ratio(box: tuple[int, int, int, int], width: int, height: int) -> float:
    _x, _y, w, h = box
    return min(1.0, max(0.0, (w * h) / max(1, width * height)))


def _extract_face_roi(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    height, width = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y + int(h * 0.38))
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=frame.dtype)
    return frame[y1:y2, x1:x2]


def _roi_motion(current: np.ndarray, previous: np.ndarray | None) -> float:
    if previous is None or current.size == 0 or previous.size == 0:
        return 0.0
    try:
        c = cv2.resize(cv2.cvtColor(current, cv2.COLOR_RGB2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        p = cv2.resize(cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        return float(min(1.0, np.mean(np.abs(c - p)) / 255.0 * 6.0))
    except Exception:
        return 0.0


def _face_priority_score(area_ratio: float, motion: float, center_distance: float, presence: float = 1.0) -> float:
    area_score = max(0.0, min(1.0, area_ratio * 18.0))
    center_score = max(0.0, min(1.0, 1.0 - center_distance * 2.0))
    return 0.55 * max(0.0, min(1.0, motion)) + 0.25 * area_score + 0.10 * center_score + 0.10 * max(0.0, min(1.0, presence))


def _choose_auto_reframing_strategy(motion_score: float, face_count: int, multiple_face_ratio: float) -> str:
    if face_count <= 0:
        return "center"
    if face_count >= 2 or multiple_face_ratio >= 0.35:
        return "hybrid" if motion_score >= 0.72 else "dynamic_face"
    if motion_score >= 0.72:
        return "hybrid"
    if motion_score >= 0.45:
        return "dynamic_face"
    return "smooth_face"


def _extract_jpeg(
    ffmpeg: str, input_path: Path, t: float, target: Path, width: int = 960,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> bool:
    vf = f"crop={crop_rect[0]}:{crop_rect[1]}:{crop_rect[2]}:{crop_rect[3]}," if crop_rect else ""
    vf += f"scale={width}:-2"
    result = run_command(
        [ffmpeg, "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(input_path), "-frames:v", "1", "-vf", vf, str(target)],
        timeout=60,
    )
    return result.returncode == 0 and target.exists()

def _extract_jpegs_batch(
    ffmpeg: str, input_path: Path, start: float, end: float, target_dir: Path, count: int, width: int = 960,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> list[Path]:
    """Extract tracking frames in one FFmpeg process instead of N seeks/processes.

    ``crop_rect``, when given as ``(w, h, x, y)`` (ffmpeg crop-filter order,
    e.g. from ``ffmpeg_utils.detect_letterbox_bars``), is applied *before*
    the analysis scale-down. Every downstream consumer (both reframing
    engines) derives its working width/height from the loaded frame's own
    shape rather than from external metadata, so cropping here is
    sufficient to make face/saliency detection and the resulting camera
    track coordinates consistent with a letterbox-stripped render -- no
    changes needed in the tracking/scoring math itself.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("batch_*.jpg"):
        old.unlink(missing_ok=True)
    duration = max(0.2, float(end) - float(start))
    count = max(8, int(count))
    fps = max(0.25, (count - 1) / duration)
    pattern = target_dir / "batch_%03d.jpg"
    vf = f"crop={crop_rect[0]}:{crop_rect[1]}:{crop_rect[2]}:{crop_rect[3]}," if crop_rect else ""
    vf += f"fps={fps:.8f},scale={width}:-2"
    result = run_command(
        [
            ffmpeg, "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
            "-i", str(input_path), "-vf", vf,
            "-q:v", "3", "-vsync", "0", str(pattern),
        ],
        timeout=180,
    )
    if result.returncode != 0:
        return []
    return sorted(target_dir.glob("batch_*.jpg"))[:count]


def _track_similarity(box_a: tuple[int, int, int, int], box_b: tuple[float, float, int, int], frame_width: int) -> float:
    """Return normalized center distance between face boxes."""
    ax, ay, aw, ah = box_a
    acx, acy = ax + aw / 2.0, ay + ah / 2.0
    bcx, bcy = box_b[0], box_b[1]
    return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5 / max(1.0, float(frame_width))


def _extract_face_metrics(frame: np.ndarray, box: tuple[int, int, int, int], previous_face: np.ndarray | None) -> tuple[float, float, float]:
    """Return mouth-motion, full-face-motion and reaction-motion signals."""
    x, y, w, h = box
    h_img, w_img = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w_img, x + w), min(h_img, y + h)
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0.0, 0.0

    face_roi = frame[y1:y2, x1:x2]
    mouth_roi = _extract_face_roi(frame, box)
    full_motion = _roi_motion(face_roi, previous_face)
    mouth_motion = _roi_motion(mouth_roi, previous_face)
    # Reaction motion emphasizes change outside the mouth region.
    reaction_motion = max(0.0, min(1.0, full_motion - 0.55 * mouth_motion))
    return mouth_motion, full_motion, reaction_motion


# NOTE: estimate_focus_track() below is not called anywhere in the live
# process_clip() pipeline — it is only reachable via
# estimate_shot_aware_focus_track() further down, which is itself unused.
# Both are kept because tests/test_speaker_centering.py exercises
# estimate_focus_track() directly. The two engines actually used by
# process_clip() are estimate_editorial_focus_track() (talking-head/
# two-person/group/reaction content) and reframing.estimate_camera_path()
# (everything else) — see should_route_to_editorial().
def estimate_focus_track(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    samples: int = SMART_CROP_SAMPLES,
    strategy: str = "smooth_face",
    reset_times: list[float] | None = None,
) -> tuple[list[tuple[float, float]], float]:
    """Build a time-varying crop target using active-speaker/reaction selection.

    Key behavior for multi-person/high-motion clips:
      * track every visible face rather than selecting one face for the whole clip
      * use mouth motion as the primary speaker signal
      * use broader face motion as a reaction signal
      * switch focus only when a new subject is meaningfully stronger and persists
      * smooth every focus transition and cap per-sample movement
      * bias the final crop toward the center so the result never feels nervous
    """
    strategy = str(strategy or "auto").lower()
    if strategy == "center":
        return [], 0.5

    path = Path(input_path)
    meta = probe_media(path)
    duration = float(meta["duration"])
    start = max(0.0, min(float(start_time), duration))
    end = max(start + 0.1, min(float(end_time), duration))
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return [], 0.5

    frame_dir = path.parent / "focus_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    count = max(8, min(14, int(samples)))
    frame_paths = _extract_jpegs_batch(ffmpeg, path, start, end, frame_dir, count, width=640)
    sampled: list[tuple[float, np.ndarray, list[tuple[tuple[int, int, int, int], str]]]] = []
    prev_gray: np.ndarray | None = None
    global_motion: list[float] = []

    for i, target in enumerate(frame_paths):
        rel_t = (end - start) * i / max(1, len(frame_paths) - 1)
        try:
            frame = np.array(Image.open(target).convert("RGB"))
            subjects = _subject_candidates(frame)
            gray = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY),
                (96, 54),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)
            if prev_gray is not None:
                global_motion.append(float(min(1.0, np.mean(np.abs(gray - prev_gray)) / 255.0 * 4.0)))
            prev_gray = gray
            sampled.append((rel_t, frame, subjects))
        except Exception:
            continue

    if not sampled:
        return [], 0.5

    motion_score = float(np.clip(np.median(global_motion) if global_motion else 0.0, 0.0, 1.0))
    face_counts = [sum(1 for _box, kind in subjects if kind == "face") for _t, _frame, subjects in sampled]
    subject_counts = [len(subjects) for _t, _frame, subjects in sampled]
    multi_ratio = sum(n >= 2 for n in subject_counts) / max(1, len(subject_counts))

    if strategy == "auto":
        strategy = _choose_auto_reframing_strategy(
            motion_score,
            max(subject_counts) if subject_counts else 0,
            multi_ratio,
        )
    if strategy == "center":
        return [], 0.5
    if strategy not in {"smooth_face", "dynamic_face", "hybrid"}:
        strategy = "smooth_face"

    # Persistent track state. We deliberately do not require a full-track winner.
    tracks: dict[int, dict[str, Any]] = {}
    previous_boxes: dict[int, tuple[float, float, int, int]] = {}
    previous_rois: dict[int, np.ndarray | None] = {}
    next_id = 0
    per_frame: list[tuple[float, dict[int, dict[str, float]], bool]] = []
    reset_points = sorted(float(x) for x in (reset_times or []) if 0.0 < float(x) < (end - start))
    reset_index = 0

    for rel_t, frame, subjects in sampled:
        is_boundary = False
        if reset_index < len(reset_points) and rel_t >= reset_points[reset_index] - 0.15:
            is_boundary = True
            reset_index += 1
            previous_boxes = {}
            previous_rois = {}
            tracks = {}
            next_id = 0
        current_boxes: dict[int, tuple[int, int, int, int]] = {}
        unmatched = set(previous_boxes.keys())
        frame_scores: dict[int, dict[str, float]] = {}

        for box, subject_kind in sorted(subjects, key=lambda item: item[0][2] * item[0][3], reverse=True):
            cx, cy = _face_center(box)
            best_id, best_dist = None, 1e9
            for tid in list(unmatched):
                d = _track_similarity(box, previous_boxes[tid], frame.shape[1])
                if d <= 0.20 and d < best_dist:
                    best_id, best_dist = tid, d
            if best_id is None:
                best_id = next_id
                next_id += 1
                tracks[best_id] = {"hits": 0, "last_center": 0.5, "centers": []}
                previous_rois[best_id] = None

            unmatched.discard(best_id)
            current_boxes[best_id] = box
            data = tracks[best_id]

            x, y, w, h = box
            roi_y1 = max(0, y)
            roi_y2 = min(frame.shape[0], y + h)
            roi_x1 = max(0, x)
            roi_x2 = min(frame.shape[1], x + w)
            face_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
            prev_roi = previous_rois.get(best_id)
            mouth_motion, full_motion, reaction_motion = _extract_face_metrics(frame, box, prev_roi) if subject_kind == 'face' else (0.0, _roi_motion(face_roi, prev_roi), 0.0)
            area = _face_area_ratio(box, frame.shape[1], frame.shape[0])
            center_distance = abs((cx / max(1.0, frame.shape[1])) - 0.5)

            data["hits"] += 1
            data["centers"].append(cx / max(1.0, frame.shape[1]))
            data["last_center"] = cx / max(1.0, frame.shape[1])
            previous_rois[best_id] = face_roi

            presence = min(1.0, data["hits"] / 3.0)
            # Speaker score: mouth activity dominates. Area/presence stabilize IDs.
            speaker_score = (
                (0.60 * mouth_motion if subject_kind == 'face' else 0.18 * full_motion)
                + 0.15 * full_motion
                + 0.10 * min(1.0, area * 18.0)
                + 0.10 * presence
                + 0.05 * (1.0 - min(1.0, center_distance * 2.0))
            )
            if subject_kind == 'person':
                # Full-body fallback is less confident than a detected face, so
                # cap its influence rather than making body motion look like speech.
                speaker_score *= 0.72
            reaction_score = (
                0.62 * reaction_motion
                + 0.16 * full_motion
                + 0.12 * min(1.0, area * 18.0)
                + 0.10 * presence
            )
            frame_scores[best_id] = {
                "x": cx / max(1.0, frame.shape[1]),
                "speaker": float(np.clip(speaker_score, 0.0, 1.0)),
                "reaction": float(np.clip(reaction_score, 0.0, 1.0)),
                "area": float(area),
            }

        if frame_scores:
            per_frame.append((rel_t, frame_scores, is_boundary))
        previous_boxes = {
            tid: (*_face_center(box), box[2], box[3])
            for tid, box in current_boxes.items()
        }

    if not per_frame:
        return [], 0.5

    # Strategy controls responsiveness, not the identity-selection logic.
    if strategy == "dynamic_face":
        alpha, center_bias, max_move = 0.42, 0.08, 0.10
    elif strategy == "hybrid":
        alpha, center_bias, max_move = 0.30, 0.20, 0.075
    else:
        alpha, center_bias, max_move = 0.20, 0.32, 0.055
    max_move = min(float(TRACKING_MAX_PAN_PER_SAMPLE), max_move)

    focus_points: list[tuple[float, float]] = []
    current_id: int | None = None
    pending_id: int | None = None
    pending_count = 0
    current_x = 0.5

    for rel_t, frame_scores, is_boundary in per_frame:
        if is_boundary:
            current_id = None
            pending_id = None
            pending_count = 0
            # Start the new shot close to its best detected subject instead of
            # dragging the previous shot's identity across the cut.
        candidates = []
        for tid, scores in frame_scores.items():
            # Reaction can temporarily win over a quiet speaker only when it is
            # substantially stronger; normal speaking remains the default winner.
            combined = max(scores["speaker"], scores["reaction"] * (1.0 + float(TRACKING_REACTION_BOOST)))
            candidates.append((combined, tid, scores))
        candidates.sort(reverse=True, key=lambda item: item[0])
        best_score, best_id, best = candidates[0]

        if current_id is None:
            current_id = best_id
            pending_id = None
            pending_count = 0
        elif best_id != current_id:
            current_score = 0.0
            if current_id in frame_scores:
                cur = frame_scores[current_id]
                current_score = max(cur["speaker"], cur["reaction"] * (1.0 + float(TRACKING_REACTION_BOOST)))
            # Require a clear advantage; this hysteresis prevents face-to-face jitter.
            margin = float(TRACKING_SPEAKER_SWITCH_MARGIN)
            if best_score >= current_score + margin:
                if pending_id == best_id:
                    pending_count += 1
                else:
                    pending_id = best_id
                    pending_count = 1
                if pending_count >= 2:
                    current_id = best_id
                    pending_id = None
                    pending_count = 0
            else:
                pending_id = None
                pending_count = 0

        target = frame_scores.get(current_id, best)
        target_x = float(target["x"])
        if is_boundary and focus_points:
            # A real shot cut is allowed to change composition instantly; do not
            # pan across the *previous* shot on the frames leading into the cut.
            prev_t, prev_x = focus_points[-1]
            guard_t = max(prev_t, rel_t - 0.001)
            if guard_t > prev_t:
                focus_points.append((guard_t, prev_x))
            current_x = target_x
        delta = target_x - current_x
        # Keep a small dead-zone around the current composition.
        if abs(delta) < 0.025:
            delta = 0.0
        delta = float(np.clip(delta, -max_move, max_move))
        current_x += alpha * delta
        current_x = current_x * (1.0 - center_bias) + 0.5 * center_bias
        current_x = float(np.clip(current_x, TRACKING_MIN_X, TRACKING_MAX_X))
        focus_points.append((rel_t, current_x))

    fallback = float(np.median([x for _t, x in focus_points])) if focus_points else 0.5
    return focus_points, fallback


def _box_is_plausible(box: tuple[int, int, int, int], width: int, height: int, kind: str) -> bool:
    x, y, w, h = map(int, box)
    if w <= 0 or h <= 0 or x + w <= 0 or y + h <= 0 or x >= width or y >= height:
        return False
    ratio = (w * h) / max(1.0, float(width * height))
    aspect = w / max(1.0, float(h))
    if kind == "face":
        return ratio >= float(EDITORIAL_MIN_SUBJECT_AREA) and 0.45 <= aspect <= 1.65 and w >= 24 and h >= 24
    return ratio >= float(EDITORIAL_MIN_SUBJECT_AREA) * 1.5 and 0.20 <= aspect <= 1.15 and h >= 70


def _normalized_roi_motion(frame: np.ndarray, box: tuple[int, int, int, int], previous_roi: np.ndarray | None, size: tuple[int, int] = (48, 48)) -> float:
    if previous_roi is None:
        return 0.0
    x, y, w, h = box
    hh, ww = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(ww, x + w), min(hh, y + h)
    if x2 <= x1 or y2 <= y1 or previous_roi.size == 0:
        return 0.0
    cur = frame[y1:y2, x1:x2]
    try:
        cur_g = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY)
        prev_g = cv2.cvtColor(previous_roi, cv2.COLOR_RGB2GRAY) if previous_roi.ndim == 3 else previous_roi
        cur_g = cv2.resize(cur_g, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        prev_g = cv2.resize(prev_g, size, interpolation=cv2.INTER_AREA).astype(np.float32)
        # Light blur suppresses compression noise while preserving mouth/head motion.
        cur_g = cv2.GaussianBlur(cur_g, (3, 3), 0)
        prev_g = cv2.GaussianBlur(prev_g, (3, 3), 0)
        return float(np.clip(np.mean(np.abs(cur_g - prev_g)) / 255.0 * 7.0, 0.0, 1.0))
    except Exception:
        return 0.0


def _editorial_shot_focus(
    frame_records: list[tuple[float, np.ndarray, list[tuple[tuple[int, int, int, int], str]]]],
    shot_start: float,
    shot_end: float,
    previous_focus: float | None,
) -> float:
    """Pick a stable editorial crop target for one shot.

    Faces are preferred, false-positive tiny faces are rejected, and nearby
    subjects are clustered before selection. The selection rewards persistence
    and mouth activity so a static listener is less likely to steal the crop
    from the active speaker.
    """
    observations: list[dict[str, float]] = []
    prev_by_x: list[tuple[float, np.ndarray, str]] = []
    for rel_t, frame, subjects in frame_records:
        current_by_x: list[tuple[float, np.ndarray, str]] = []
        for box, kind in subjects:
            h, w = frame.shape[:2]
            if not _box_is_plausible(box, w, h, kind):
                continue
            cx, cy = _face_center(box)
            nx = float(np.clip(cx / max(1.0, w), 0.0, 1.0))
            roi = frame[max(0, box[1]):min(h, box[1] + box[3]), max(0, box[0]):min(w, box[0] + box[2])]
            nearest = min(prev_by_x, key=lambda p: abs(p[0] - nx), default=None)
            full_motion = _normalized_roi_motion(frame, box, nearest[1] if nearest and abs(nearest[0] - nx) < 0.13 else None)
            # Approximate mouth motion with lower 38% of face for face detections.
            mouth_motion = 0.0
            if kind == "face":
                mx, my, mw, mh = box
                mh_box = max(8, int(mh * 0.42))
                mouth_box = (mx, my + mh - mh_box, mw, mh_box)
                prev_mouth = None
                if nearest and abs(nearest[0] - nx) < 0.13 and nearest[2] == "face":
                    # Reuse the previous complete ROI; normalized resize makes this tolerant to bbox jitter.
                    prev_mouth = nearest[1]
                mouth_motion = _normalized_roi_motion(frame, mouth_box, prev_mouth)
            area = _face_area_ratio(box, w, h)
            center = 1.0 - min(1.0, abs(nx - 0.5) * 1.6)
            speaker = (0.58 * mouth_motion if kind == "face" else 0.10 * full_motion) + 0.18 * full_motion + 0.16 * min(1.0, area * 18.0) + 0.08 * center
            reaction = 0.68 * max(0.0, full_motion - 0.55 * mouth_motion) + 0.16 * min(1.0, area * 18.0) + 0.16 * center
            observations.append({"t": rel_t, "x": nx, "speaker": float(np.clip(speaker, 0, 1)), "reaction": float(np.clip(reaction, 0, 1)), "area": area, "kind": 1.0 if kind == "face" else 0.0})
            current_by_x.append((nx, roi, kind))
        prev_by_x = current_by_x

    if not observations:
        return 0.5 if previous_focus is None else float(previous_focus)

    # X-proximity clustering is enough at this stage because shot cuts have already reset identity.
    clusters: list[list[dict[str, float]]] = []
    for obs in sorted(observations, key=lambda o: o["x"]):
        best = None
        best_dist = 9.0
        for cluster in clusters:
            cx = float(np.median([item["x"] for item in cluster]))
            d = abs(obs["x"] - cx)
            if d < 0.12 and d < best_dist:
                best, best_dist = cluster, d
        if best is None:
            clusters.append([obs])
        else:
            best.append(obs)

    candidates: list[dict[str, float]] = []
    for cluster in clusters:
        xs = [o["x"] for o in cluster]
        persistence = min(1.0, len(cluster) / max(1.0, len(frame_records) * 0.45))
        speaker = float(np.percentile([o["speaker"] for o in cluster], 75))
        reaction = float(np.percentile([o["reaction"] for o in cluster], 75))
        face_ratio = float(np.mean([o["kind"] for o in cluster]))
        area = float(np.percentile([o["area"] for o in cluster], 70))
        x = float(np.median(xs))
        continuity = 1.0 - min(1.0, abs(x - (previous_focus if previous_focus is not None else 0.5)) * 1.5)
        score = 0.34 * speaker + 0.20 * persistence + 0.18 * face_ratio + 0.12 * min(1.0, area * 18.0) + 0.08 * continuity + 0.08 * (1.0 - min(1.0, abs(x - 0.5) * 2.0))
        candidates.append({"x": x, "score": score, "speaker": speaker, "reaction": reaction, "count": float(len(cluster))})

    candidates.sort(key=lambda c: c["score"], reverse=True)
    best = candidates[0]
    # When two persistent people fit inside one vertical crop, preserve the
    # conversation instead of aggressively punching into just one face.
    strong = [c for c in candidates if c["score"] >= best["score"] - float(EDITORIAL_SWITCH_MARGIN) and c["count"] >= 2]
    if len(strong) >= 2:
        a, b = sorted(strong[:2], key=lambda c: c["x"])[:2]
        gap = abs(a["x"] - b["x"])
        if gap <= float(EDITORIAL_TWO_SUBJECT_MAX_GAP):
            return float(np.clip((a["x"] + b["x"]) / 2.0, TRACKING_MIN_X, TRACKING_MAX_X))

    target = float(best["x"])
    # Keep the subject away from the extreme crop edges. This is especially
    # useful for wide shots where a detector lands near the boundary.
    if target < 0.22:
        target += 0.04
    elif target > 0.78:
        target -= 0.04
    return float(np.clip(target, TRACKING_MIN_X, TRACKING_MAX_X))


def estimate_editorial_focus_track(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    shot_boundaries: list[float] | None = None,
    strategy: str = "auto",
    samples: int = 24,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> tuple[list[tuple[float, float]], float, int]:
    """Editorial reframing pass: stable per-shot composition with optional motion.

    Instead of letting every frame pull the crop around, each shot gets a
    deliberate composition target. Hard cuts can switch instantly; within a
    shot, the target is eased only when the subject meaningfully changes.
    """
    path = Path(input_path)
    meta = probe_media(path)
    duration = float(meta["duration"])
    start = max(0.0, min(float(start_time), duration))
    end = max(start + 0.1, min(float(end_time), duration))
    if str(strategy or "auto").lower() == "center":
        return [], 0.5, 1
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return [], 0.5, 1
    frame_dir = path.parent / "editorial_focus_frames"
    paths = _extract_jpegs_batch(ffmpeg, path, start, end, frame_dir, max(12, int(samples)), width=640, crop_rect=crop_rect)
    records: list[tuple[float, np.ndarray, list[tuple[tuple[int, int, int, int], str]]]] = []
    for i, target in enumerate(paths):
        rel_t = (end - start) * i / max(1, len(paths) - 1)
        try:
            frame = np.array(Image.open(target).convert("RGB"))
            records.append((rel_t, frame, _subject_candidates(frame)))
        except Exception:
            continue
    if not records:
        return [], 0.5, 1

    points = sorted(float(x) for x in (shot_boundaries or []) if start < float(x) < end)
    local_bounds = [0.0, *[x - start for x in points], end - start]
    focus_track: list[tuple[float, float]] = []
    previous = 0.5
    prev_target: float | None = None
    for shot_a, shot_b in zip(local_bounds, local_bounds[1:]):
        shot_records = [r for r in records if shot_a - 1e-4 <= r[0] <= shot_b + 1e-4]
        if not shot_records:
            continue
        target = _editorial_shot_focus(shot_records, shot_a, shot_b, prev_target)
        # Strategy tweaks responsiveness while maintaining the same editorial target.
        st = str(strategy or "auto").lower()
        if st == "dynamic_face":
            alpha = 0.55
        elif st == "hybrid":
            alpha = 0.35
        else:
            alpha = float(EDITORIAL_SMOOTH_ALPHA)
        if prev_target is None:
            first = target
        else:
            # Crossing a hard shot cut: jump directly, do not pan through the old composition.
            first = target
        t0 = max(0.0, shot_a)
        t1 = min(end - start, shot_b)
        if not focus_track or abs(first - focus_track[-1][1]) > 0.015:
            focus_track.append((round(t0, 3), float(np.clip(first, TRACKING_MIN_X, TRACKING_MAX_X))))
        # Only add a small eased correction inside long shots. Most short cuts remain static.
        if (t1 - t0) >= 1.8 and prev_target is not None and abs(target - prev_target) > 0.06:
            mid = t0 + min(1.0, (t1 - t0) * 0.45)
            eased = prev_target + (target - prev_target) * alpha
            focus_track.append((round(mid, 3), float(np.clip(eased, TRACKING_MIN_X, TRACKING_MAX_X))))
            focus_track.append((round(t1, 3), float(np.clip(target, TRACKING_MIN_X, TRACKING_MAX_X))))
        elif not focus_track or abs(focus_track[-1][0] - t1) > 0.01:
            focus_track.append((round(t1, 3), float(np.clip(target, TRACKING_MIN_X, TRACKING_MAX_X))))
        prev_target = target
        previous = target
    focus_track = sorted(focus_track, key=lambda p: p[0])
    # Deduplicate same timestamps while retaining the latest intentional target.
    dedup: list[tuple[float, float]] = []
    for t, x in focus_track:
        if dedup and abs(t - dedup[-1][0]) < 0.005:
            dedup[-1] = (t, x)
        else:
            dedup.append((t, x))
    return dedup, float(prev_target if prev_target is not None else previous), len(points) + 1

def estimate_shot_aware_focus_track(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    shot_boundaries: list[float] | None = None,
    strategy: str = "smooth_face",
) -> tuple[list[tuple[float, float]], float, int]:
    """Estimate one efficient focus timeline while hard-resetting identity at shot cuts.

    NOTE: not called anywhere in the live process_clip() pipeline. See the
    note above estimate_focus_track() for the actually-used engines.
    """
    boundaries = sorted(float(x) for x in (shot_boundaries or []) if float(start_time) <= float(x) <= float(end_time))
    interior = [x for x in boundaries if float(start_time) < x < float(end_time)]
    reset_times = [x - float(start_time) for x in interior]
    track, fallback = estimate_focus_track(
        input_path, start_time, end_time, samples=max(10, min(18, SMART_CROP_SAMPLES)),
        strategy=strategy, reset_times=reset_times,
    )
    return track, fallback, len(interior) + 1

def _piecewise_center_expression(track: list[tuple[float, float]]) -> str:
    if len(track) < 2:
        return f"{track[0][1]:.5f}" if track else "0.5"
    expr = f"{track[-1][1]:.5f}"
    for i in range(len(track) - 2, -1, -1):
        t0, x0 = track[i]
        t1, x1 = track[i + 1]
        dt = max(0.001, t1 - t0)
        segment = f"({x0:.5f}+({x1:.5f}-{x0:.5f})*(t-{t0:.3f})/{dt:.3f})"
        expr = f"if(lt(t\\,{t1:.3f})\\,{segment}\\,{expr})"
    return expr


def _video_filter(width: int, height: int, focus_track: list[tuple[float, float]] | None, fallback_focus: float, output_width: int, output_height: int) -> str:
    target_ratio = TARGET_ASPECT_RATIO[0] / TARGET_ASPECT_RATIO[1]
    ratio = width / max(1, height)
    if ratio > target_ratio:
        crop_w = "ih*9/16"
        center = _piecewise_center_expression(focus_track or [(0.0, fallback_focus)])
        x = f"min(max(iw*{center}-{crop_w}/2\\,0)\\,iw-{crop_w})"
        return f"crop={crop_w}:ih:{x}:0,scale={output_width}:{output_height}:flags=bicubic,setsar=1"
    if ratio < target_ratio:
        crop_h = "iw*16/9"
        y = f"(ih-{crop_h})/2"
        return f"crop=iw:{crop_h}:0:{y},scale={output_width}:{output_height}:flags=bicubic,setsar=1"
    return f"scale={output_width}:{output_height}:flags=bicubic,setsar=1"



def _video_filter_padded(
    width: int,
    height: int,
    output_width: int,
    output_height: int,
    blur_background: bool = True,
) -> str:
    """Fit the whole source inside the vertical canvas instead of cropping it.

    This is the render path that makes a ``FramingAction.PAD`` decision
    possible at all. Before it existed, every code path in this module
    cropped: a 16:9 source could only ever keep ~31.6% of its width, so
    content genuinely spread across the frame (two far-apart speakers, a
    gameplay HUD, a wide cinematic shot) had no representable output and the
    engine quietly cropped away the parts it couldn't fit.

    The background is a blurred, zoom-filled copy of the same frame rather
    than flat black bars: it keeps the output visually full-bleed on a phone
    screen, which reads far better in a vertical feed, while the foreground
    copy preserves the original composition intact.
    """
    if blur_background:
        # Background: fill the canvas (cropping as needed), heavily blurred and
        # slightly darkened so it never competes with the foreground.
        background = (
            f"scale={output_width}:{output_height}:force_original_aspect_ratio=increase,"
            f"crop={output_width}:{output_height},"
            f"boxblur=luma_radius=min(h\\,w)/18:luma_power=1:chroma_radius=min(cw\\,ch)/18:chroma_power=1,"
            f"eq=brightness=-0.06"
        )
        # Foreground: the untouched composition, scaled to fit entirely.
        foreground = (
            f"scale={output_width}:{output_height}:force_original_aspect_ratio=decrease"
        )
        return (
            f"split=2[bg][fg];"
            f"[bg]{background}[bgout];"
            f"[fg]{foreground}[fgout];"
            f"[bgout][fgout]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    return (
        f"scale={output_width}:{output_height}:force_original_aspect_ratio=decrease,"
        f"pad={output_width}:{output_height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1"
    )


def _build_per_shot_video_graph(
    shots: list[Any],
    *,
    duration: float,
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
    crop_rect: tuple[int, int, int, int] | None,
) -> tuple[str, str]:
    """Build a filter graph that applies each AUTO framing decision per shot.

    Each shot is trimmed to its own time range and has its own camera/pad
    filter. The resulting streams all have matching dimensions and are
    concatenated in source order, so hard cuts stay hard cuts and audio can
    continue on its original uninterrupted timeline.
    """
    usable = sorted(
        [shot for shot in shots if float(getattr(shot, "end", 0)) > float(getattr(shot, "start", 0))],
        key=lambda shot: float(shot.start),
    )
    if not usable:
        raise ValueError("Per-shot framing plan contained no valid shot intervals.")

    graph: list[str] = []
    video_labels: list[str] = []
    cursor = 0.0
    non_crop_actions = {FramingAction.PAD.value, FramingAction.PRESERVE_ORIGINAL.value}
    for index, shot in enumerate(usable):
        # Make the shot intervals a contiguous partition even if the planner
        # timestamps differ by a few milliseconds after rounding.
        shot_start = cursor
        shot_end = float(np.clip(float(shot.end), shot_start, duration))
        if index == len(usable) - 1:
            shot_end = duration
        if shot_end - shot_start < 0.04:
            raise ValueError("Per-shot framing plan contains an empty/near-empty shot interval.")
        source_label = f"vsrc{index}"
        output_label = f"vshot{index}"
        filters = [f"trim=start={shot_start:.3f}:end={shot_end:.3f}", "setpts=PTS-STARTPTS"]
        if crop_rect is not None:
            cw, ch, cx, cy = map(int, crop_rect)
            filters.append(f"crop={cw}:{ch}:{cx}:{cy}")

        if str(getattr(shot, "action", "")) in non_crop_actions:
            graph.append(f"[{source_label}]" + ",".join(filters) + f"[prepad{index}]")
            padding_style = choose_padding_style(list(getattr(shot, "targets", []) or []))
            if PADDING_BLUR_BACKGROUND and padding_style == "blurred":
                graph.append(
                    f"[prepad{index}]split=2[bg{index}][fg{index}];"
                    f"[bg{index}]scale={output_width}:{output_height}:force_original_aspect_ratio=increase,"
                    f"crop={output_width}:{output_height},"
                    f"boxblur=luma_radius=min(h\\,w)/18:luma_power=1:chroma_radius=min(cw\\,ch)/18:chroma_power=1,"
                    f"eq=brightness=-0.06[bgout{index}];"
                    f"[fg{index}]scale={output_width}:{output_height}:force_original_aspect_ratio=decrease[fgout{index}];"
                    f"[bgout{index}][fgout{index}]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={OUTPUT_FPS}[{output_label}]"
                )
            else:
                graph.append(
                    f"[prepad{index}]scale={output_width}:{output_height}:force_original_aspect_ratio=decrease,"
                    f"pad={output_width}:{output_height}:(ow-iw)/2:(oh-ih)/2:color=black,"
                    f"setsar=1,fps={OUTPUT_FPS}[{output_label}]"
                )
        else:
            winner = getattr(shot, "winner", None)
            fallback = (
                float(getattr(winner, "center_x", 0.5)),
                float(getattr(winner, "center_y", 0.5)),
                float(getattr(winner, "scale", 1.0)),
            ) if winner is not None else (0.5, 0.5, 1.0)
            track = list(getattr(shot, "camera_path", []) or [])
            shot_filter = _video_filter_camera(
                source_width, source_height, track, fallback, output_width, output_height,
            )
            graph.append(
                f"[{source_label}]" + ",".join(filters) + f",{shot_filter},fps={OUTPUT_FPS}[{output_label}]"
            )

        video_labels.append(f"[{output_label}]")
        cursor = shot_end

    if not video_labels:
        raise ValueError("Per-shot framing plan did not produce renderable intervals.")
    sources = "".join(f"[vsrc{i}]" for i in range(len(video_labels)))
    graph.insert(0, f"[0:v]setpts=PTS-STARTPTS,split={len(video_labels)}{sources}")
    # Use the concat filter rather than xfade: the source's edit points are
    # intended hard cuts and must not be interpolated across unrelated shots.
    concat_input = "".join(video_labels)
    graph.append(f"{concat_input}concat=n={len(video_labels)}:v=1:a=0[vcat]")
    return ";".join(graph), "[vcat]"


def plan_framing(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    *,
    shot_boundaries: list[float] | None = None,
    samples: int = 14,
    crop_rect: tuple[int, int, int, int] | None = None,
    allow_padding: bool = True,
) -> tuple[FramingDecision | None, dict[str, Any]]:
    """Run the framing decision layer over a clip and report what to do.

    This is the stage the engine previously lacked entirely: it asks whether
    reframing is warranted *before* anything tries to compute where to crop.

    Cost note: it reuses the same sampled-frame extraction and the same
    ``perceive()`` detectors the camera-path engines already run, at a lower
    sample count, so it adds one cheap extraction pass rather than a second
    full analysis. Returns ``(decision, telemetry)``; ``decision`` is None
    when frames could not be read, in which case callers keep their existing
    behaviour unchanged.
    """
    path = Path(input_path)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None, {"error": "ffmpeg not found"}
    meta = probe_media(path)
    src_w = int(crop_rect[0]) if crop_rect else int(meta["width"])
    src_h = int(crop_rect[1]) if crop_rect else int(meta["height"])
    if src_w <= 0 or src_h <= 0:
        return None, {"error": "invalid source dimensions"}
    source_ratio = src_w / float(src_h)

    # Each concurrently rendered clip gets an isolated frame cache directory.
    frame_dir = path.parent / "framing_plan_frames" / f"clip_{int(start * 1000)}_{int(end * 1000)}"
    paths = _extract_jpegs_batch(
        ffmpeg, path, float(start_time), float(end_time), frame_dir,
        max(8, int(samples)), width=480, crop_rect=crop_rect,
    )
    if not paths:
        return None, {"error": "no frames extracted"}

    boundaries = sorted(
        float(b) - float(start_time)
        for b in (shot_boundaries or [])
        if float(start_time) < float(b) < float(end_time)
    )
    duration = max(0.1, float(end_time) - float(start_time))

    tracker = TargetTracker()
    prev_frame = None
    visible: list[TrackedTarget] = []
    motion_energy = 0.0
    next_boundary = 0
    for i, frame_path in enumerate(paths):
        try:
            frame = np.array(Image.open(frame_path).convert("RGB"))
        except Exception:
            continue
        rel_t = duration * i / max(1, len(paths) - 1)
        # Identity must not survive a hard cut: matching a face in shot B to
        # one in shot A would invent a relationship that doesn't exist.
        while next_boundary < len(boundaries) and rel_t >= boundaries[next_boundary]:
            tracker.reset()
            next_boundary += 1

        fh, fw = frame.shape[:2]
        detections = []
        for target in perceive(frame, prev_frame):
            x, y, w, h = target.bbox
            detections.append({
                "category": target.category,
                "bbox": (x / max(1, fw), y / max(1, fh), w / max(1, fw), h / max(1, fh)),
                "confidence": target.confidence,
                "importance": target.importance,
                "semantic_score": target.semantic_score,
                "action_score": target.action_score,
                "text_score": target.text_score,
                "source": target.source,
            })
            if target.category == "motion":
                motion_energy = max(motion_energy, target.action_score)
        visible = tracker.update(detections)
        prev_frame = frame

    decision = decide_framing(
        visible, source_ratio, motion_energy=motion_energy, allow_padding=allow_padding,
    )
    telemetry = {
        "source_ratio": round(source_ratio, 4),
        "frames_analyzed": len(paths),
        "tracks": len(visible),
        "subject_tracks": sum(1 for t in visible if t.is_subject()),
        "motion_energy": round(motion_energy, 4),
        "crop_necessity": round(decision.crop_necessity, 3),
        "action": decision.action,
        "reason": decision.reason,
    }
    return decision, telemetry



def _bbox_iou_normalized(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1e-9, aw * ah + bw * bh - intersection)
    return intersection / union


def _apply_speaker_evidence_to_shot(
    shot_records: list[tuple[float, list[dict], Path]],
    speaker_turns: list[dict[str, Any]],
    shot_index: int,
) -> tuple[list[tuple[float, list[dict]]], dict[str, Any]]:
    """Annotate the same detections plan_shot will track with audio-confirmed speaker scores.

    The shadow tracker is deliberately initialized with the same detections,
    order and defaults as plan_shot. That makes its per-shot IDs reproducible
    without changing the existing framing/tracking API.
    """
    if not shot_records or not speaker_turns:
        return [(t, detections) for t, detections, _path in shot_records], {
            "assignments": 0, "reason": "speaker turns or visual samples unavailable",
        }

    tracker = TargetTracker()
    previous_mouth: dict[int, np.ndarray] = {}
    previous_face: dict[int, np.ndarray] = {}
    observations: list[dict[str, Any]] = []
    frame_track_ids: list[dict[int, int]] = []

    for timestamp, detections, frame_path in shot_records:
        try:
            frame = np.array(Image.open(frame_path).convert("RGB"))
        except Exception:
            # Keep the shadow tracker's ID lifecycle in sync with plan_shot,
            # which still receives these detections even if the JPEG is unreadable.
            tracker.update(detections)
            frame_track_ids.append({})
            continue

        visible = tracker.update(detections)
        fh, fw = frame.shape[:2]
        indexed_tracks: dict[int, int] = {}
        for detection_index, detection in enumerate(detections):
            if str(detection.get("category", "")) != "face":
                continue
            bbox = tuple(float(value) for value in detection.get("bbox", (0, 0, 0, 0)))
            matches = [
                track for track in visible
                if track.category == "face"
            ]
            if not matches:
                continue
            track = max(matches, key=lambda item: _bbox_iou_normalized(bbox, item.bbox))
            overlap = _bbox_iou_normalized(bbox, track.bbox)
            if overlap < 0.15:
                continue

            x = int(round(bbox[0] * fw))
            y = int(round(bbox[1] * fh))
            w = max(1, int(round(bbox[2] * fw)))
            h = max(1, int(round(bbox[3] * fh)))
            face_box = (x, y, w, h)
            mouth_h = max(8, int(round(h * 0.34)))
            mouth_w = max(8, int(round(w * 0.70)))
            mouth_x = x + max(0, (w - mouth_w) // 2)
            mouth_y = y + max(0, int(round(h * 0.58)))
            mouth_box = (mouth_x, mouth_y, mouth_w, mouth_h)

            mouth_motion = _normalized_roi_motion(
                frame, mouth_box, previous_mouth.get(track.track_id), size=(48, 24),
            )
            full_motion = _normalized_roi_motion(
                frame, face_box, previous_face.get(track.track_id), size=(48, 48),
            )
            previous_mouth[track.track_id] = frame[
                max(0, mouth_y):min(fh, mouth_y + mouth_h),
                max(0, mouth_x):min(fw, mouth_x + mouth_w),
            ].copy()
            previous_face[track.track_id] = frame[
                max(0, y):min(fh, y + h),
                max(0, x):min(fw, x + w),
            ].copy()

            # Subtract some whole-face movement so nods/head turns are less
            # likely to masquerade as speech articulation.
            speech_motion = max(0.0, min(1.0, mouth_motion - 0.30 * full_motion))
            indexed_tracks[detection_index] = track.track_id
            observations.append({
                "timestamp": float(timestamp),
                "shot_id": 0,
                "track_id": int(track.track_id),
                "mouth_motion": speech_motion,
            })
        frame_track_ids.append(indexed_tracks)

    mapping = map_speakers_to_faces(observations, speaker_turns)
    annotated: list[tuple[float, list[dict]]] = []
    for record_index, (timestamp, detections, _frame_path) in enumerate(shot_records):
        track_ids = frame_track_ids[record_index] if record_index < len(frame_track_ids) else {}
        active = active_speakers_at(speaker_turns, timestamp)
        speaker_score_by_track = {
            int(mapping[(0, speaker_id)]["track_id"]):
                float(mapping[(0, speaker_id)]["confidence"])
            for speaker_id in active
            if (0, speaker_id) in mapping
        }
        for detection_index, detection in enumerate(detections):
            track_id = track_ids.get(detection_index)
            detection["speaker_score"] = (
                speaker_score_by_track.get(int(track_id), 0.0)
                if track_id is not None else 0.0
            )
        annotated.append((float(timestamp), detections))

    assignments = [
        {
            "speaker_id": speaker_id,
            "face_track_id": int(item["track_id"]),
            "confidence": float(item["confidence"]),
        }
        for (_shot_id, speaker_id), item in mapping.items()
    ]
    return annotated, {
        "assignments": len(assignments),
        "matches": assignments,
        "unmapped_speakers": max(
            0, len({turn["speaker_id"] for turn in speaker_turns}) - len(assignments)
        ),
    }

def plan_framing_per_shot(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    *,
    shot_boundaries: list[float] | None = None,
    samples: int = 18,
    crop_rect: tuple[int, int, int, int] | None = None,
    allow_padding: bool = True,
    reframing_hint: str | None = None,
    speaker_turns: list[dict[str, Any]] | None = None,
) -> tuple[ClipFramingPlan | None, dict[str, Any]]:
    """Plan framing per shot: each shot gets its own decision and camera path.

    Reuses the clip's already-computed shot boundaries (from the existing
    FFmpeg-native ``modules.shot_detector``) and the same single sampled-frame
    extraction as the clip-level planner, so per-shot analysis costs one pass
    in total rather than one pass per shot.
    """
    path = Path(input_path)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None, {"error": "ffmpeg not found"}
    meta = probe_media(path)
    src_w = int(crop_rect[0]) if crop_rect else int(meta["width"])
    src_h = int(crop_rect[1]) if crop_rect else int(meta["height"])
    if src_w <= 0 or src_h <= 0:
        return None, {"error": "invalid source dimensions"}
    source_ratio = src_w / float(src_h)

    start, end = float(start_time), float(end_time)
    duration = max(0.1, end - start)
    windows = split_into_shots(start, end, shot_boundaries)

    # Concurrent clip renders must not delete or overwrite each other's samples.
    frame_dir = path.parent / "framing_plan_frames" / f"clip_{int(start * 1000)}_{int(end * 1000)}"
    sample_count = max(10, int(samples))
    if speaker_turns:
        desired_samples = int(duration * float(SPEAKER_INTELLIGENCE_SAMPLE_FPS)) + 1
        sample_count = min(
            int(SPEAKER_INTELLIGENCE_MAX_SAMPLES),
            max(sample_count, desired_samples),
        )
    frame_paths = _extract_jpegs_batch(
        ffmpeg, path, start, end, frame_dir, sample_count,
        width=480, crop_rect=crop_rect,
    )
    if not frame_paths:
        return None, {"error": "no frames extracted"}

    # Detect once per sampled frame, then bucket by shot. Detection is the
    # expensive part, so it must not be repeated per shot.
    detections_by_time: list[tuple[float, list[dict], Path]] = []
    prev_frame = None
    for i, frame_path in enumerate(frame_paths):
        try:
            frame = np.array(Image.open(frame_path).convert("RGB"))
        except Exception:
            continue
        absolute_t = start + duration * i / max(1, len(frame_paths) - 1)
        fh, fw = frame.shape[:2]
        detections = []
        for target in perceive(frame, prev_frame):
            x, y, w, h = target.bbox
            detections.append({
                "category": target.category,
                "bbox": (x / max(1, fw), y / max(1, fh), w / max(1, fw), h / max(1, fh)),
                "confidence": target.confidence,
                "importance": target.importance,
                "semantic_score": target.semantic_score,
                "action_score": target.action_score,
                "text_score": target.text_score,
                "source": target.source,
            })
        detections_by_time.append((absolute_t, detections, Path(frame_path)))
        prev_frame = frame

    # Gemini's per-clip suggestion is a soft hint to the AUTO planner, not a
    # strategy override. Actual crop-vs-pad decisions still come from shot
    # evidence and the framing validator can reject unsafe crops.
    hint = str(reframing_hint or "").strip().lower()
    if hint not in {"center", "smooth_face", "dynamic_face", "hybrid"}:
        hint = "hybrid"
    motion_presets = {
        "center": CameraMotionConfig(prediction_horizon=0.25, dead_zone=0.025, max_speed=0.035, max_acceleration=0.012, deceleration_distance=0.08, settle_factor=0.45, max_zoom_speed=0.008),
        "smooth_face": CameraMotionConfig(prediction_horizon=0.8, dead_zone=0.018, max_speed=0.052, max_acceleration=0.016, deceleration_distance=0.07, settle_factor=0.50, max_zoom_speed=0.012),
        "dynamic_face": CameraMotionConfig(prediction_horizon=2.0, dead_zone=0.010, max_speed=0.085, max_acceleration=0.030, deceleration_distance=0.06, settle_factor=0.60, max_zoom_speed=0.022),
        "hybrid": CameraMotionConfig(),
    }
    plans: list[ShotPlan] = []
    for index, (shot_start, shot_end) in enumerate(windows):
        shot_records = [
            (t, dets, frame_path) for t, dets, frame_path in detections_by_time
            if shot_start <= t < shot_end or (index == len(windows) - 1 and t >= shot_start)
        ]
        used_nearest_frame = False
        if not shot_records:
            # A shot too short to catch a sampled frame still needs a decision;
            # preserve the original zero-relative-time fallback. A neighbouring
            # shot's face must never be associated with this shot's speaker turn.
            nearest = min(
                detections_by_time,
                key=lambda item: abs(item[0] - (shot_start + shot_end) / 2.0),
                default=None,
            )
            shot_records = [(nearest[0], nearest[1], nearest[2])] if nearest else []
            used_nearest_frame = bool(nearest)
        if speaker_turns and shot_records and not used_nearest_frame:
            absolute_shot_frames, speaker_alignment = _apply_speaker_evidence_to_shot(
                shot_records, list(speaker_turns), index,
            )
            # Speaker matching uses absolute source timestamps; the camera
            # planner consumes timestamps relative to this shot's start.
            shot_frames = [
                (timestamp - shot_start, detections)
                for timestamp, detections in absolute_shot_frames
            ]
        elif used_nearest_frame:
            shot_frames = [(0.0, shot_records[0][1])]
            speaker_alignment = {
                "assignments": 0,
                "reason": "No frame sampled inside this shot; used adjacent-shot visual fallback.",
            }
        else:
            shot_frames = [(t - shot_start, dets) for t, dets, _path in shot_records]
            speaker_alignment = {"assignments": 0, "reason": "Speaker Intelligence disabled"}
        if not shot_frames:
            shot_frames = [(0.0, [])]
        plans.append(plan_shot(
            index, shot_start - start, shot_end - start, shot_frames, source_ratio,
            allow_padding=allow_padding, motion_config=motion_presets[hint],
        ))
        if speaker_turns:
            log_event(
                "speaker_face_alignment",
                shot_index=index,
                assignments=speaker_alignment.get("assignments", 0),
                unmapped_speakers=speaker_alignment.get("unmapped_speakers", 0),
                matches=speaker_alignment.get("matches", []),
            )

    plan = ClipFramingPlan(
        shots=plans,
        camera_path=stitch_camera_path(plans, duration),
        source_ratio=source_ratio,
    )
    telemetry = {
        "source_ratio": round(source_ratio, 4),
        "frames_analyzed": len(detections_by_time),
        "reframing_hint": hint,
        "speaker_intelligence_enabled": bool(speaker_turns),
        **plan.summary(),
    }
    return plan, telemetry


def _piecewise_camera_expression(track: list[tuple[float, float, float, float]], index: int, fallback: float) -> str:
    """Return a time-varying FFmpeg expression for camera x/y/scale."""
    if not track:
        return f"{fallback:.5f}"
    values = [(float(t), float(v[index])) for t, *v in track]
    expr = f"{values[-1][1]:.5f}"
    for i in range(len(values) - 2, -1, -1):
        t0, v0 = values[i]
        t1, v1 = values[i + 1]
        dt = max(0.001, t1 - t0)
        segment = f"({v0:.5f}+({v1:.5f}-{v0:.5f})*(t-{t0:.3f})/{dt:.3f})"
        expr = f"if(lt(t\\,{t1:.3f})\\,{segment}\\,{expr})"
    return expr


def _video_filter_camera(
    width: int,
    height: int,
    camera_track: list[tuple[float, float, float, float]] | None,
    fallback_state: tuple[float, float, float],
    output_width: int,
    output_height: int,
) -> str:
    """Dynamic 2D camera crop for landscape, square, and portrait sources."""
    target_ratio = TARGET_ASPECT_RATIO[0] / TARGET_ASPECT_RATIO[1]
    ratio = width / max(1, height)
    cx = _piecewise_camera_expression(camera_track or [], 0, fallback_state[0])
    cy = _piecewise_camera_expression(camera_track or [], 1, fallback_state[1])
    scale = _piecewise_camera_expression(camera_track or [], 2, fallback_state[2])
    if ratio >= target_ratio:
        crop_h = f"ih/{scale}"
        crop_w = f"({crop_h})*9/16"
    else:
        crop_w = f"iw/{scale}"
        crop_h = f"({crop_w})*16/9"
    esc_comma = "\\,"
    x = f"min(max(iw*{cx}-{crop_w}/2{esc_comma}0){esc_comma}iw-{crop_w})"
    y = f"min(max(ih*{cy}-{crop_h}/2{esc_comma}0){esc_comma}ih-{crop_h})"
    return f"crop={crop_w}:{crop_h}:{x}:{y},scale={output_width}:{output_height}:flags=bicubic,setsar=1"


def estimate_content_aware_camera_track(
    input_path: str | Path,
    start_time: float,
    end_time: float,
    content_type: str | None = None,
    shot_boundaries: list[float] | None = None,
    strategy: str = "auto",
    samples: int = 24,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> tuple[list[tuple[float, float, float, float]], tuple[float, float, float], str, float, int]:
    """Build the AI-editor camera path while respecting hard shot boundaries."""
    path = Path(input_path)
    duration = float(probe_media(path)["duration"])
    start = max(0.0, min(float(start_time), duration))
    end = max(start + 0.1, min(float(end_time), duration))
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return [], (0.5, 0.5, 1.0), "unknown", 0.0, 1
    frames_paths = _extract_jpegs_batch(ffmpeg, path, start, end, path.parent / "content_reframe_frames", max(12, int(samples)), width=720, crop_rect=crop_rect)
    frames: list[tuple[float, np.ndarray]] = []
    for i, target in enumerate(frames_paths):
        try:
            frame = np.array(Image.open(target).convert("RGB"))
            t = (end - start) * i / max(1, len(frames_paths) - 1)
            frames.append((t, frame))
        except Exception:
            continue
    if not frames:
        return [], (0.5, 0.5, 1.0), "unknown", 0.0, 1
    mode_request = content_type
    if str(strategy).lower() == "center":
        return [], (0.5, 0.5, 1.0), "unknown", 0.0, 1

    boundaries = sorted(float(x) for x in (shot_boundaries or []) if start < float(x) < end)
    if not boundaries:
        camera, fallback, mode, confidence = estimate_camera_path(frames, mode_request, strategy=strategy)
        return camera, (fallback.center_x, fallback.center_y, fallback.scale), mode, confidence, 1

    local_bounds = [0.0, *[x - start for x in boundaries], end - start]
    all_camera: list[tuple[float, float, float, float]] = []
    last_mode, last_conf = ReframeMode.UNKNOWN.value, 0.0
    for shot_index, (shot_a, shot_b) in enumerate(zip(local_bounds, local_bounds[1:])):
        shot_frames = [(t, frame) for t, frame in frames if shot_a - 1e-4 <= t <= shot_b + 1e-4]
        if len(shot_frames) < 2:
            continue
        shot_camera, shot_fallback, shot_mode, shot_conf = estimate_camera_path(shot_frames, mode_request, strategy=strategy)
        if not shot_camera:
            continue
        last_mode, last_conf = shot_mode, shot_conf
        if shot_index > 0 and all_camera:
            cut_t = float(shot_a)
            old_state = all_camera[-1][1:]
            new_state = shot_camera[0][1:]
            all_camera.append((max(0.0, cut_t - 0.001), *old_state))
            all_camera.append((cut_t, *new_state))
        all_camera.extend(shot_camera if shot_index == 0 else [p for p in shot_camera if p[0] >= shot_a + 1e-4])

    if all_camera:
        all_camera.sort(key=lambda p: p[0])
        final = CameraState(*all_camera[-1][1:])
        return all_camera, (final.center_x, final.center_y, final.scale), last_mode, last_conf, len(boundaries) + 1

    camera, fallback, mode, confidence = estimate_camera_path(frames, mode_request, strategy=strategy)
    return camera, (fallback.center_x, fallback.center_y, fallback.scale), mode, confidence, len(boundaries) + 1


def _escape_filter_path(path: Path) -> str:
    return path.resolve().as_posix().replace(":", r"\:")


def analyze_audio(input_path: str | Path, start_time: float, end_time: float) -> dict[str, Any]:
    """Measure silence around a candidate using FFmpeg silencedetect."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return {"leading_silence": 0.0, "trailing_silence": 0.0, "internal_silence": 0.0}
    duration = max(0.1, float(end_time) - float(start_time))
    result = run_command(
        [ffmpeg, "-hide_banner", "-ss", f"{start_time:.3f}", "-t", f"{duration:.3f}", "-i", str(input_path), "-af", "silencedetect=noise=-35dB:d=0.30", "-f", "null", "-"],
        timeout=120,
    )
    text = (result.stderr or "")
    starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", text)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", text)]
    leading = min(duration, starts[0]) if starts and starts[0] <= 0.15 else 0.0
    trailing = min(duration, duration - ends[-1]) if ends and ends[-1] >= duration - 0.5 else 0.0
    internal = max(0.0, sum(max(0.0, e - s) for s, e in zip(starts, ends)) - leading - trailing)
    return {"leading_silence": leading, "trailing_silence": trailing, "internal_silence": internal}


def refine_audio_boundaries(input_path: str | Path, start_time: float, end_time: float) -> tuple[float, float, dict[str, Any]]:
    stats = analyze_audio(input_path, start_time, end_time)
    start = float(start_time)
    end = float(end_time)
    # Remove only obvious leading/trailing silence; never remove the middle of speech.
    start += min(0.8, stats["leading_silence"])
    end -= min(0.8, stats["trailing_silence"])
    if end - start < 5:
        return float(start_time), float(end_time), stats
    return round(start, 2), round(end, 2), stats


def sample_frames(
    input_path: str | Path, output_dir: str | Path, count: int = ANALYSIS_FRAME_COUNT,
    crop_rect: tuple[int, int, int, int] | None = None,
) -> list[str]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")
    meta = probe_media(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink(missing_ok=True)
    paths: list[str] = []
    duration = float(meta["duration"])
    n = max(1, int(count))
    for i in range(n):
        t = min(max(0.05, duration - 0.05), duration * i / max(1, n - 1))
        target = out_dir / f"frame_{i:02d}.jpg"
        if _extract_jpeg(ffmpeg, Path(input_path), t, target, width=640, crop_rect=crop_rect):
            paths.append(str(target))
    if not paths:
        raise RuntimeError("Could not extract analysis frames from the downloaded video.")
    return paths


def sample_candidate_frames(
    input_path: str | Path,
    candidates: list[Any],
    output_dir: str | Path,
    *,
    shot_boundaries: list[float] | None = None,
    max_candidates: int = 6,
    frames_per_candidate: int = 2,
    max_frames: int = 12,
    width: int = 640,
) -> list[dict[str, Any]]:
    """Extract a bounded set of candidate-aligned, source-timestamped frames.

    One OpenCV decoder is reused across the requested timestamps. This avoids
    spawning one FFmpeg process per image. Extraction is best-effort: missing
    frames are omitted and should be treated as unknown by the model.
    Returned dictionaries contain ``candidate_id``, ``timestamp``, and
    ``path`` so prompt construction cannot accidentally detach an image from
    its source window.
    """
    if not candidates or max_frames <= 0 or max_candidates <= 0:
        return []
    from pathlib import Path
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = list(candidates[:max_candidates])
    requests: list[tuple[int, float, Path]] = []
    shot_boundaries = sorted(float(value) for value in (shot_boundaries or []))
    frame_budget = min(max_frames, max_candidates * max(1, frames_per_candidate))
    for candidate in selected:
        start = max(0.0, float(candidate.start_time))
        end = max(start, float(candidate.end_time))
        duration = end - start
        if duration <= 0.1:
            continue
        frame_count = max(1, min(3, int(frames_per_candidate)))
        # Spread samples from opening through payoff; do not silently ignore a
        # configured third frame. Keep a little distance from exact boundaries.
        proportions = {1: [0.5], 2: [0.28, 0.76], 3: [0.12, 0.5, 0.86]}[frame_count]
        times = [start + duration * proportion for proportion in proportions]
        inner_cuts = [cut for cut in shot_boundaries if start + 0.2 < cut < end - 0.2]
        if inner_cuts and len(times) >= 2:
            # Keep timestamps ordered when anchoring a sample just after a
            # shot cut. Only use cuts that fit safely between adjacent samples.
            target_index = 1 if len(times) >= 3 else len(times) - 1
            lower = times[target_index - 1] + 0.1
            upper = (times[target_index + 1] - 0.1) if target_index + 1 < len(times) else end - 0.05
            cut_samples = [cut + 0.12 for cut in inner_cuts if lower <= cut + 0.12 <= upper]
            if cut_samples:
                reference = times[target_index]
                times[target_index] = min(cut_samples, key=lambda value: abs(value - reference))
        for frame_index, timestamp in enumerate(times[:frame_count]):
            timestamp = max(start, min(end - 0.03, timestamp))
            target = out_dir / f"candidate_{int(candidate.candidate_id):03d}_f{frame_index + 1}_{int(timestamp * 1000):09d}.jpg"
            requests.append((int(candidate.candidate_id), round(timestamp, 3), target))
            if len(requests) >= frame_budget:
                break
        if len(requests) >= frame_budget:
            break
    if not requests:
        return []

    # Reuse cached files within this job workspace. A workspace is unique per
    # source/job; filenames also encode candidate ID and source timestamp.
    missing = [(cid, timestamp, path) for cid, timestamp, path in requests if not path.is_file()]
    if missing:
        capture = cv2.VideoCapture(str(input_path))
        try:
            if not capture.isOpened():
                return [
                    {"candidate_id": cid, "timestamp": timestamp, "path": str(path)}
                    for cid, timestamp, path in requests if path.is_file()
                ]
            for cid, timestamp, target in missing:
                try:
                    capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
                    ok, frame = capture.read()
                    if not ok or frame is None or frame.size == 0:
                        continue
                    h, w = frame.shape[:2]
                    target_w = min(max(160, int(width)), w)
                    if w > target_w:
                        target_h = max(2, int(round(h * target_w / w)))
                        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                    if not cv2.imwrite(str(target), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]):
                        target.unlink(missing_ok=True)
                except Exception:
                    # Optional visual evidence must not abort transcript-led
                    # analysis; the critic will be told that it is unavailable.
                    continue
        finally:
            capture.release()
    return [
        {"candidate_id": cid, "timestamp": timestamp, "path": str(path)}
        for cid, timestamp, path in requests if path.is_file()
    ]


def _render_rate_controls(clip_duration: float) -> tuple[str, str]:
    """Choose a bitrate ceiling appropriate for clip length.

    CRF remains the primary quality control; maxrate/bufsize act as a safety
    ceiling so short-form outputs do not become disproportionately large.
    """
    duration = max(0.0, float(clip_duration))
    if duration <= 30.0:
        maxrate = str(RENDER_MAXRATE_SHORT)
    elif duration <= 60.0:
        maxrate = str(RENDER_MAXRATE_MEDIUM)
    else:
        maxrate = str(RENDER_MAXRATE_LONG)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)M", maxrate, flags=re.IGNORECASE)
    if m:
        bufsize = f"{float(m.group(1)) * float(RENDER_BUFSIZE_MULTIPLIER):g}M"
    else:
        bufsize = maxrate
    return maxrate, bufsize


@dataclass(frozen=True)
class ProcessClipResult:
    """Rich result returned when ``process_clip(..., return_details=True)``.

    Carries the *actual* rendered start/end (after audio-boundary
    refinement and, if enabled, dead-air jump-cuts) so callers that build
    sidecar assets (SRT/VTT, cover frame) from the original source video can
    line them up exactly with what's on screen, rather than re-deriving the
    AI-suggested (pre-refinement) window.
    """
    path: str
    start_time: float
    end_time: float
    duration: float
    jump_cuts_applied: bool
    seconds_removed_by_pacing: float
    edit_timeline: EditDecisionList | None = None


_FACE_CENTRIC_MODES = {
    ReframeMode.TALKING_HEAD.value, ReframeMode.TWO_PERSON.value,
    ReframeMode.GROUP.value, ReframeMode.REACTION.value,
}


def should_route_to_editorial(content_type: str | None, strategy: str) -> bool:
    """Decide whether a clip should render through the editorial engine
    (mouth-motion active-speaker detection + two-subject-gap handling) or
    the generic content-aware engine. See the longer comment at the call
    site in ``process_clip`` for the reasoning; kept as a standalone
    function so the routing decision itself is directly unit-testable.
    """
    mode_guess, mode_conf = classify_content(content_type)
    return (
        (mode_guess in _FACE_CENTRIC_MODES and mode_conf >= REFRAME_EDITORIAL_ROUTE_MIN_CONFIDENCE)
        or (strategy != "auto" and not content_type)
    )


def process_clip(
    input_path: str | Path,
    output_path: str | Path,
    start_time: float,
    end_time: float,
    transcript: list[dict[str, Any]] | None = None,
    add_captions: bool = True,
    caption_style: str = "bold",
    caption_layout: str | None = None,
    caption_debug: bool = False,
    caption_preset: str | None = None,
    caption_theme: str | None = None,
    caption_language: str | None = None,
    caption_overrides: dict[str, Any] | None = None,
    target_aspect: tuple[int, int] = TARGET_ASPECT_RATIO,
    platform: str = "tiktok",
    reframing_strategy: str = "smooth_face",
    reframing_hint: str | None = None,
    shot_boundaries: list[float] | None = None,
    speaker_turns: list[dict[str, Any]] | None = None,
    content_type: str | None = None,
    normalize_loudness: bool = True,
    tighten_pacing: bool = False,
    clean_audio: bool = False,
    return_details: bool = False,
) -> str | ProcessClipResult:
    profile = get_platform_profile(platform)
    del target_aspect
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found.")

    meta = validate_media_file(input_path, require_audio=False)
    duration = float(meta["duration"])
    start = max(0.0, min(float(start_time), max(0.0, duration - 0.1)))
    end = max(start + 1.0, min(float(end_time), duration))
    start, end, _ = refine_audio_boundaries(input_path, start, end)
    if end - start < 5.0:
        raise ValueError("Clip became too short after audio-boundary refinement.")

    # Letterbox/pillarbox stripping. Detected once against the source (bars
    # don't change mid-clip in practice) and applied consistently in two
    # places: the analysis frames both reframing engines extract below (so
    # face/saliency detection and the resulting camera-track coordinates
    # are expressed relative to the actual content, not the padded canvas),
    # and the final render's own crop filter. `render_width`/`render_height`
    # -- the *post*-bar-crop dimensions -- replace meta["width"]/["height"]
    # for every reframing computation from here on.
    crop_rect: tuple[int, int, int, int] | None = None
    render_width, render_height = int(meta["width"]), int(meta["height"])
    if LETTERBOX_DETECTION_ENABLED:
        crop_rect = detect_letterbox_bars(
            input_path, start, end, render_width, render_height,
            black_threshold=LETTERBOX_BLACK_THRESHOLD, sample_duration=LETTERBOX_DETECT_DURATION,
            min_bar_px=LETTERBOX_MIN_BAR_PX,
        )
        if crop_rect is not None:
            render_width, render_height = crop_rect[0], crop_rect[1]

    strategy = str(reframing_strategy or "smooth_face").lower()
    if strategy not in {"auto", "center", "smooth_face", "dynamic_face", "hybrid"}:
        strategy = "auto"

    # --- Framing decision layer (AUTO only) --------------------------------
    # Ask *whether* to reframe before asking where. Restricted to AUTO so the
    # explicit legacy modes keep their exact previous behaviour: someone who
    # asked for "smooth_face" asked for a crop, and this layer must not
    # silently overrule that. AUTO is where the intelligence belongs.
    framing_plan: ClipFramingPlan | None = None
    per_shot_graph: str | None = None
    if strategy == "auto" and ENABLE_FRAMING_DECISION:
        try:
            framing_plan, telemetry = plan_framing_per_shot(
                input_path, start, end, shot_boundaries=shot_boundaries,
                samples=FRAMING_DECISION_SAMPLES, crop_rect=crop_rect,
                allow_padding=ALLOW_PADDING_FALLBACK, reframing_hint=reframing_hint,
                speaker_turns=speaker_turns,
            )
            if framing_plan is not None and framing_plan.shots:
                log_event("framing_plan", **telemetry)
                per_shot_graph, _video_label = _build_per_shot_video_graph(
                    framing_plan.shots,
                    duration=end - start,
                    source_width=render_width,
                    source_height=render_height,
                    output_width=profile.width,
                    output_height=profile.height,
                    crop_rect=crop_rect,
                )
        except Exception as exc:
            # The decision layer is an enhancement, never a new failure mode:
            # any problem here falls through to the pre-existing engines.
            log_event("framing_plan_failed", error=str(exc))
            per_shot_graph, framing_plan = None, None

    non_crop_actions = {FramingAction.PAD.value, FramingAction.PRESERVE_ORIGINAL.value}
    if per_shot_graph is not None:
        # Each planned source shot is now rendered with its own selected crop
        # or pad path, then concatenated using hard cuts. Post-filters such as
        # captions and pacing are applied after concatenation to keep their
        # timeline consistent with the finished clip.
        vf = ""
    elif framing_plan is not None and framing_plan.dominant_action() in non_crop_actions:
        # Fit-and-pad instead of destroying content that cannot be cropped to
        # fit (two far-apart speakers, wide HUD/screen regions, cinematic
        # frames). Previously unrepresentable: every path cropped.
        all_targets = [t for s in framing_plan.shots for t in s.targets]
        padding_style = choose_padding_style(all_targets)
        vf = _video_filter_padded(
            render_width, render_height, profile.width, profile.height,
            blur_background=PADDING_BLUR_BACKGROUND and padding_style == "blurred",
        )
        log_event("framing_padding", style=padding_style)
    elif should_route_to_editorial(content_type, strategy):
        track, fallback_focus, _shot_count = estimate_editorial_focus_track(
            input_path, start, end, shot_boundaries=shot_boundaries, strategy=strategy,
            samples=max(20, SMART_CROP_SAMPLES + 8), crop_rect=crop_rect,
        )
        vf = _video_filter(render_width, render_height, track, fallback_focus, profile.width, profile.height)
    else:
        camera_track, fallback_state, detected_mode, _mode_conf, _shot_count = estimate_content_aware_camera_track(
            input_path, start, end, content_type=content_type, shot_boundaries=shot_boundaries,
            strategy=strategy, samples=max(18, SMART_CROP_SAMPLES + 10), crop_rect=crop_rect,
        )
        if camera_track:
            vf = _video_filter_camera(render_width, render_height, camera_track, fallback_state, profile.width, profile.height)
        else:
            vf = _video_filter(render_width, render_height, None, fallback_state[0], profile.width, profile.height)
    if crop_rect is not None and per_shot_graph is None:
        vf = f"crop={crop_rect[0]}:{crop_rect[1]}:{crop_rect[2]}:{crop_rect[3]}," + vf
    post_video_filters: list[str] = []
    ass_path: Path | None = None

    if add_captions and transcript:
        # Premium caption engine: uses true word-level timestamps when present,
        # and its own explicit fallback only when they are unavailable.
        style_kwargs: dict[str, Any] = {}
        if caption_style:
            style_kwargs.update(resolve_style_name(caption_style))
        if caption_preset:
            style_kwargs["preset"] = caption_preset
        if caption_theme:
            style_kwargs["theme"] = caption_theme
        if caption_layout:
            style_kwargs["layout"] = caption_layout

        field_overrides: dict[str, Any] = dict(caption_overrides or {})
        if caption_language:
            if str(caption_language).strip().lower() == "auto":
                text_for_language = " ".join(str(item.get("text", "")) for item in transcript if isinstance(item, dict))
                field_overrides["language"] = infer_caption_language(text_for_language, fallback="en")
            else:
                field_overrides["language"] = caption_language
        if caption_debug:
            field_overrides["debug"] = True
        field_overrides.setdefault("max_words_per_line", int(profile.caption_max_words_per_line))
        field_overrides.setdefault("max_lines", int(profile.caption_max_lines))
        field_overrides.setdefault("max_chars_per_line", int(profile.caption_max_chars_per_line))
        field_overrides.setdefault("safe_margin_bottom", int(profile.caption_margin_v))
        field_overrides.setdefault("width", int(profile.width))
        field_overrides.setdefault("height", int(profile.height))

        caption_config = build_config(**style_kwargs, **field_overrides)
        build_result = CaptionEngine(caption_config).build(
            transcript, start, end, platform_margin_v=profile.caption_margin_v
        )
        if "Dialogue:" in build_result.ass_text:
            ass_path = output_path.with_suffix(".ass")
            ass_path.write_text(build_result.ass_text, encoding="utf-8-sig")
            subtitle_filter = f"subtitles='{_escape_filter_path(ass_path)}'"
            if per_shot_graph is not None:
                post_video_filters.append(subtitle_filter)
            else:
                vf += f",{subtitle_filter}"

    # Dead-air jump-cuts (opt-in). Planned against the already
    # boundary-refined [start, end) window, using clip-relative time
    # (matching the camera-track / subtitle timing convention above), and
    # applied to the filter graph *after* cropping/subtitles so libass still
    # burns captions against the original, uncut timeline.
    window_duration = end - start
    keep_segments: list[tuple[float, float]] = [(0.0, window_duration)]
    seconds_removed_by_pacing = 0.0
    jump_cuts_applied = False
    if tighten_pacing:
        silences = detect_internal_silences(input_path, start, end)
        segments = plan_jump_cuts(
            window_duration, silences,
            min_gap_to_cut=PACING_MIN_GAP_TO_CUT, pad=PACING_CUT_PAD, min_segment=PACING_MIN_SEGMENT,
        )
        is_trivial = len(segments) == 1 and abs(segments[0][0]) < 1e-6 and abs(segments[0][1] - window_duration) < 1e-3
        if not is_trivial:
            keep_segments = list(segments)
            select_expr = build_select_expr(segments)
            if per_shot_graph is not None:
                post_video_filters.extend([f"select='{select_expr}'", "setpts=N/FRAME_RATE/TB"])
            else:
                vf += f",select='{select_expr}',setpts=N/FRAME_RATE/TB"
            jump_cuts_applied = True
            seconds_removed_by_pacing = removed_duration(window_duration, segments)

    af_parts: list[str] = []
    if clean_audio:
        # Clean the signal (rumble/noise) BEFORE loudness normalization, so
        # the loudnorm measurement isn't skewed by noise floor energy that's
        # about to be removed anyway.
        af_parts.append(clean_audio_filter(AUDIO_HIGHPASS_HZ, AUDIO_DENOISE_NOISE_FLOOR_DB))
    if normalize_loudness:
        af_parts.append(loudnorm_filter(LOUDNESS_TARGET_LUFS, LOUDNESS_TARGET_TP, LOUDNESS_TARGET_LRA))
    if jump_cuts_applied:
        # `segments`/`select_expr` are always defined together with
        # jump_cuts_applied=True above.
        af_parts.append(f"aselect='{select_expr}'")
        af_parts.append("asetpts=N/SR/TB")

    maxrate, bufsize = _render_rate_controls(window_duration)
    command = [
        ffmpeg, "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(input_path),
        "-t", f"{window_duration:.3f}",
    ]
    if per_shot_graph is not None:
        final_filters = ",".join(post_video_filters) if post_video_filters else "null"
        command += [
            "-filter_complex", f"{per_shot_graph};[vcat]{final_filters}[vout]",
            "-map", "[vout]", "-map", "0:a:0?",
        ]
    else:
        command += ["-vf", vf, "-map", "0:v:0", "-map", "0:a:0?"]
    command += [
        "-c:v", "libx264", "-preset", str(RENDER_PRESET), "-crf", str(RENDER_CRF),
        "-maxrate", maxrate, "-bufsize", bufsize, "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", str(RENDER_AUDIO_BITRATE), "-ar", "48000", "-movflags", "+faststart",
        "-r", str(OUTPUT_FPS),
    ]
    if af_parts and meta["has_audio"]:
        command += ["-af", ",".join(af_parts)]
    command.append(str(output_path))
    try:
        result = run_command(command, timeout=900)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"FFmpeg rendering failed: {detail[-1400:]}")
        out_meta = validate_media_file(output_path, require_audio=meta["has_audio"])
    finally:
        # ASS files sit beside exports for FFmpeg's subtitle filter. They are
        # temporary implementation artifacts, including on timeouts/probe errors.
        if ass_path:
            ass_path.unlink(missing_ok=True)
    if return_details:
        timeline = EditDecisionList.from_kept_ranges(
            start, end, keep_segments, source_duration=duration,
            metadata={
                "jump_cuts_applied": jump_cuts_applied,
                "seconds_removed_by_pacing": round(seconds_removed_by_pacing, 2),
                "reframing_strategy": str(reframing_strategy or "auto").lower(),
                "reframing_hint": str(reframing_hint or "").lower() or None,
            },
        )
        return ProcessClipResult(
            path=str(output_path),
            start_time=start,
            end_time=end,
            duration=float(out_meta["duration"]),
            jump_cuts_applied=jump_cuts_applied,
            seconds_removed_by_pacing=round(seconds_removed_by_pacing, 2),
            edit_timeline=timeline,
        )
    return str(output_path)


def get_video_duration(input_path: str | Path) -> float:
    return float(probe_media(input_path)["duration"])
