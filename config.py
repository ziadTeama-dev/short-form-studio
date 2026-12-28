"""Configuration for the YouTube → TikTok viral clip generator."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp"
OUTPUT_DIR = BASE_DIR / "output"
PROJECTS_DIR = BASE_DIR / ".shortform_projects"
CACHE_DIR = TEMP_DIR / "cache"
FRAME_DIR = TEMP_DIR / "frames"

for directory in (TEMP_DIR, OUTPUT_DIR, CACHE_DIR, FRAME_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Clip constraints
MAX_CLIP_DURATION = 90
PREFERRED_MAX_CLIP_DURATION = 75
MIN_CLIP_DURATION = 8
MAX_CLIPS_TO_GENERATE = 8
MAX_VIDEO_DURATION = 1800  # 30 minutes
# Streamlit enforces its own upload cap; this application-level limit also
# protects CLI/API callers before the source bytes are copied to disk.
MAX_UPLOAD_SIZE_MB = max(1, int(os.getenv("MAX_UPLOAD_SIZE_MB", "512")))
TARGET_ASPECT_RATIO = (9, 16)
OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
OUTPUT_FPS = 30

# AI
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def _model_ids_from_env(name: str, default: str = "") -> tuple[str, ...]:
    """Read a comma-separated, duplicate-free list of Gemini model IDs."""
    values = os.getenv(name, default)
    return tuple(dict.fromkeys(item.strip() for item in values.split(",") if item.strip()))


# Current stable, broadly available fallback models. Premium-only models such
# as gemini-4-neon / gemini-4-carbon are opt-in through the extra list below.
GEMINI_FALLBACK_MODELS = _model_ids_from_env(
    "GEMINI_FALLBACK_MODELS",
    "gemini-helium,gemini-3.5-flash-lite",
)
GEMINI_EXTRA_FALLBACK_MODELS = _model_ids_from_env("GEMINI_EXTRA_FALLBACK_MODELS", "")
GEMINI_TIMEOUT = max(60, int(os.getenv("GEMINI_TIMEOUT", "120")))
# Candidate ranking may carry a large transcript and frame evidence. Keep the
# client-side request deadline long enough for slower model/account conditions.
GEMINI_RANK_TIMEOUT = max(60, int(os.getenv("GEMINI_RANK_TIMEOUT", "900")))
GEMINI_HTTP_RETRY_ATTEMPTS = max(1, int(os.getenv("GEMINI_HTTP_RETRY_ATTEMPTS", "5")))
GEMINI_BACKGROUND_RANKING = os.getenv("GEMINI_BACKGROUND_RANKING", "true").lower() in {"1", "true", "yes", "on"}
GEMINI_API_VERSION = os.getenv("GEMINI_API_VERSION", "v1")
AI_CRITIC_RETRIES = int(os.getenv("AI_CRITIC_RETRIES", "2"))
# Long final critiques run as Gemini background interactions and are polled.
# Retry creation separately because a transient 429/5xx can reject the job before
# an interaction ID exists; this is independent of sync-critique retry settings.
GEMINI_BACKGROUND_START_RETRIES = max(0, int(os.getenv("GEMINI_BACKGROUND_START_RETRIES", "2")))
GEMINI_BACKGROUND_POLL_RETRIES = max(0, int(os.getenv("GEMINI_BACKGROUND_POLL_RETRIES", "2")))
GEMINI_BACKGROUND_CRITIQUE = os.getenv("GEMINI_BACKGROUND_CRITIQUE", "true").lower() in {"1", "true", "yes", "on"}
GEMINI_BACKGROUND_POLL_SECONDS = float(os.getenv("GEMINI_BACKGROUND_POLL_SECONDS", "4"))
GEMINI_BACKGROUND_MAX_WAIT = int(os.getenv("GEMINI_BACKGROUND_MAX_WAIT", "900"))
ANALYSIS_CACHE_VERSION = "v37_agentic_video_multiclip_resume"
# Agentic video is opt-in: the full source file is uploaded to Gemini only
# after the user separately consents in the UI.
GEMINI_AGENTIC_VIDEO_ENABLED_DEFAULT = os.getenv("GEMINI_AGENTIC_VIDEO_ENABLED", "false").lower() in {"1", "true", "yes", "on"}
GEMINI_AGENTIC_API_VERSION = os.getenv("GEMINI_AGENTIC_API_VERSION", "v1beta")
GEMINI_AGENTIC_MIN_VIDEO_SECONDS = max(0, int(os.getenv("GEMINI_AGENTIC_MIN_VIDEO_SECONDS", "300")))
GEMINI_AGENTIC_TIMEOUT = max(60, int(os.getenv("GEMINI_AGENTIC_TIMEOUT", "900")))
GEMINI_AGENTIC_UPLOAD_POLL_SECONDS = max(1.0, float(os.getenv("GEMINI_AGENTIC_UPLOAD_POLL_SECONDS", "5")))
GEMINI_AGENTIC_UPLOAD_MAX_WAIT = max(60, int(os.getenv("GEMINI_AGENTIC_UPLOAD_MAX_WAIT", "900")))
GEMINI_AGENTIC_MAX_NEW_CANDIDATES = min(8, max(0, int(os.getenv("GEMINI_AGENTIC_MAX_NEW_CANDIDATES", "5"))))

# Performance: keep the AI context focused without weakening story-completeness checks.
AI_PREFILTER_CANDIDATES = 28
AI_RANK_FRAMES = 8
AI_CRITIC_FRAMES = 4
AI_CANDIDATE_FRAME_CANDIDATES = min(6, max(1, int(os.getenv("AI_CANDIDATE_FRAME_CANDIDATES", "6"))))
AI_CANDIDATE_FRAMES_PER_WINDOW = min(3, max(1, int(os.getenv("AI_CANDIDATE_FRAMES_PER_WINDOW", "2"))))
AI_CANDIDATE_FRAME_MAX = min(12, max(1, int(os.getenv("AI_CANDIDATE_FRAME_MAX", "12"))))
# NOTE: this used to be defined twice -- once here as `int(os.getenv(...))`
# and again a few lines below as a hardcoded `= 2`, which silently made the
# env-var override dead (the second assignment always won). The effective
# value has always been 2 in production, so that's kept as the default here
# rather than changing behavior; only the "env var does nothing" bug is fixed.
AI_RANK_RETRIES = int(os.getenv("AI_RANK_RETRIES", "2"))
AI_RETRY_BASE_SECONDS = 2.0

# Multimodal sampling
ANALYSIS_FRAME_COUNT = 10
SMART_CROP_SAMPLES = 12

# Captions
CAPTIONS_ENABLED_BY_DEFAULT = True
CAPTION_FONT_SIZE = 72
CAPTION_MAX_WORDS_PER_LINE = 4
CAPTION_MAX_CHARS_PER_LINE = 26
CAPTION_HIGHLIGHT_COLOR = "&H0000FFFF"
CAPTION_ELEGANT_COLOR = "&H00EAF0F5"

# Premium word-by-word caption engine defaults
CAPTION_DEFAULT_PRESET = os.getenv("CAPTION_DEFAULT_PRESET", "viral")
CAPTION_DEFAULT_THEME = os.getenv("CAPTION_DEFAULT_THEME", "VIRAL_YELLOW")
CAPTION_DEBUG = os.getenv("CAPTION_DEBUG", "false").lower() in {"1", "true", "yes", "on"}  # soft warm ivory (RGB 245,240,234), not pure white

PAGE_TITLE = "YouTube → Short-Form Clip Studio"
PAGE_ICON = "🎬"

# Adaptive speaker/reaction reframing
TRACKING_MAX_PAN_PER_SAMPLE = 0.075
TRACKING_SPEAKER_SWITCH_MARGIN = 0.12
TRACKING_REACTION_BOOST = 0.18

# Optional local Speaker Intelligence sampling. The feature is disabled unless
# selected in the UI/CLI; these limits apply only to its audio/visual matching.
SPEAKER_INTELLIGENCE_SAMPLE_FPS = min(3.0, max(0.5, float(os.getenv("SPEAKER_INTELLIGENCE_SAMPLE_FPS", "2.0"))))
SPEAKER_INTELLIGENCE_MAX_SAMPLES = max(24, int(os.getenv("SPEAKER_INTELLIGENCE_MAX_SAMPLES", "180")))
SPEAKER_INTELLIGENCE_DEVICE = os.getenv("SPEAKER_INTELLIGENCE_DEVICE", "cpu").strip().lower()


# Scene / shot detection
SHOT_DETECTION_THRESHOLD = float(os.getenv("SHOT_DETECTION_THRESHOLD", "0.30"))
SHOT_MIN_DURATION = float(os.getenv("SHOT_MIN_DURATION", "0.50"))
SHOT_DETECTION_TIMEOUT = int(os.getenv("SHOT_DETECTION_TIMEOUT", "900"))

# Local upload transcription
LOCAL_WHISPER_MODEL = os.getenv("LOCAL_WHISPER_MODEL", "small")
LOCAL_TRANSCRIPT_LANGUAGE = os.getenv("LOCAL_TRANSCRIPT_LANGUAGE", "auto")

# Video render quality / motion safety
# H.264 output optimization: balanced quality/size for short-form video.
# CRF controls visual quality while maxrate/bufsize prevent pathological file growth.
RENDER_CRF = int(os.getenv("RENDER_CRF", "21"))
RENDER_PRESET = os.getenv("RENDER_PRESET", "fast")
RENDER_MAXRATE_SHORT = os.getenv("RENDER_MAXRATE_SHORT", "6M")
RENDER_MAXRATE_MEDIUM = os.getenv("RENDER_MAXRATE_MEDIUM", "7M")
RENDER_MAXRATE_LONG = os.getenv("RENDER_MAXRATE_LONG", "8M")
RENDER_BUFSIZE_MULTIPLIER = float(os.getenv("RENDER_BUFSIZE_MULTIPLIER", "2.0"))
RENDER_AUDIO_BITRATE = os.getenv("RENDER_AUDIO_BITRATE", "128k")
TRACKING_MIN_X = 0.18
TRACKING_MAX_X = 0.82
# Editorial composition heuristics (v23)
EDITORIAL_MIN_SUBJECT_AREA = float(os.getenv("EDITORIAL_MIN_SUBJECT_AREA", "0.0020"))
EDITORIAL_SWITCH_MARGIN = float(os.getenv("EDITORIAL_SWITCH_MARGIN", "0.12"))
EDITORIAL_TWO_SUBJECT_MAX_GAP = float(os.getenv("EDITORIAL_TWO_SUBJECT_MAX_GAP", "0.26"))
# Minimum classify_content() confidence, when derived purely from the AI's
# content_type label, required to route a clip to the editorial engine
# (mouth-motion active-speaker detection + two-subject gap handling) instead
# of the generic content-aware engine. A direct/aliased content_type match
# scores 0.93; the no-data heuristic fallback scores 0.40 -- 0.7 cleanly
# separates "confidently a face-centric content type" from "unclassified".
REFRAME_EDITORIAL_ROUTE_MIN_CONFIDENCE = float(os.getenv("REFRAME_EDITORIAL_ROUTE_MIN_CONFIDENCE", "0.70"))
EDITORIAL_SMOOTH_ALPHA = float(os.getenv("EDITORIAL_SMOOTH_ALPHA", "0.28"))

# Content-aware reframing v28
REFRAME_MIN_SCALE = float(os.getenv("REFRAME_MIN_SCALE", "1.00"))
REFRAME_MAX_SCALE = float(os.getenv("REFRAME_MAX_SCALE", "1.18"))
REFRAME_MAX_CROP_SPEED = float(os.getenv("REFRAME_MAX_CROP_SPEED", "0.070"))
REFRAME_MAX_ZOOM_SPEED = float(os.getenv("REFRAME_MAX_ZOOM_SPEED", "0.045"))
REFRAME_PREDICTION_HORIZON = float(os.getenv("REFRAME_PREDICTION_HORIZON", "0.45"))
REFRAME_TARGET_SWITCH_THRESHOLD = float(os.getenv("REFRAME_TARGET_SWITCH_THRESHOLD", "0.10"))
REFRAME_MIN_TARGET_HOLD = float(os.getenv("REFRAME_MIN_TARGET_HOLD", "0.55"))
REFRAME_CAPTION_TOP = float(os.getenv("REFRAME_CAPTION_TOP", "0.16"))
REFRAME_CAPTION_BOTTOM = float(os.getenv("REFRAME_CAPTION_BOTTOM", "0.82"))
REFRAME_DETECTION_INTERVAL = int(os.getenv("REFRAME_DETECTION_INTERVAL", "1"))
REFRAME_OPTIMIZATION_SAMPLES = int(os.getenv("REFRAME_OPTIMIZATION_SAMPLES", "9"))

# Production workspace / observability
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
ENABLE_JOB_ISOLATION = os.getenv("ENABLE_JOB_ISOLATION", "true").lower() in {"1","true","yes","on"}

# v28: audio loudness normalization + dead-air pacing tightening
NORMALIZE_LOUDNESS_BY_DEFAULT = os.getenv("NORMALIZE_LOUDNESS", "true").lower() in {"1", "true", "yes", "on"}
LOUDNESS_TARGET_LUFS = float(os.getenv("LOUDNESS_TARGET_LUFS", "-14.0"))
LOUDNESS_TARGET_TP = float(os.getenv("LOUDNESS_TARGET_TP", "-1.5"))
LOUDNESS_TARGET_LRA = float(os.getenv("LOUDNESS_TARGET_LRA", "11.0"))
# Off by default: it's a strong, opinionated edit (removes dead air) that
# should be an explicit creator choice, unlike loudness normalization which
# is safe to always apply.
TIGHTEN_PACING_BY_DEFAULT = os.getenv("TIGHTEN_PACING", "false").lower() in {"1", "true", "yes", "on"}
PACING_MIN_GAP_TO_CUT = float(os.getenv("PACING_MIN_GAP_TO_CUT", "1.2"))
PACING_CUT_PAD = float(os.getenv("PACING_CUT_PAD", "0.12"))
PACING_MIN_SEGMENT = float(os.getenv("PACING_MIN_SEGMENT", "0.35"))

# v28: bonus per-clip artifacts
EXPORT_THUMBNAIL_BY_DEFAULT = os.getenv("EXPORT_THUMBNAIL", "true").lower() in {"1", "true", "yes", "on"}
EXPORT_SUBTITLES_BY_DEFAULT = os.getenv("EXPORT_SUBTITLES", "true").lower() in {"1", "true", "yes", "on"}
RENDER_CONCURRENCY = int(os.getenv("RENDER_CONCURRENCY", "2"))

# v28.4: letterbox/pillarbox detection
# On by default: this only ever crops genuine near-black borders, so it has
# no downside for content that doesn't have any (nothing gets cropped).
LETTERBOX_DETECTION_ENABLED = os.getenv("LETTERBOX_DETECTION_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
LETTERBOX_BLACK_THRESHOLD = int(os.getenv("LETTERBOX_BLACK_THRESHOLD", "24"))  # matches ffmpeg cropdetect's own default
LETTERBOX_DETECT_DURATION = float(os.getenv("LETTERBOX_DETECT_DURATION", "3.0"))
LETTERBOX_MIN_BAR_PX = int(os.getenv("LETTERBOX_MIN_BAR_PX", "6"))  # ignore trivial/rounding-noise bars

# v28.4: optional audio cleanup (denoise + rumble highpass + de-ess)
# Off by default, unlike loudness normalization: it's a more opinionated,
# more aggressive edit than simple leveling, and denoising can introduce
# artifacts on audio that didn't need it.
CLEAN_AUDIO_BY_DEFAULT = os.getenv("CLEAN_AUDIO", "false").lower() in {"1", "true", "yes", "on"}
AUDIO_HIGHPASS_HZ = int(os.getenv("AUDIO_HIGHPASS_HZ", "80"))
AUDIO_DENOISE_NOISE_FLOOR_DB = float(os.getenv("AUDIO_DENOISE_NOISE_FLOOR_DB", "-25"))

# v29: framing decision layer (AUTO mode only)
# On by default: it only ever *reduces* destructive cropping, and any failure
# inside it falls through to the pre-existing engines unchanged.
ENABLE_FRAMING_DECISION = os.getenv("ENABLE_FRAMING_DECISION", "true").lower() in {"1", "true", "yes", "on"}
FRAMING_DECISION_SAMPLES = int(os.getenv("FRAMING_DECISION_SAMPLES", "14"))
# Allows the engine to answer "don't crop" with an actually renderable output.
ALLOW_PADDING_FALLBACK = os.getenv("ALLOW_PADDING_FALLBACK", "true").lower() in {"1", "true", "yes", "on"}
PADDING_BLUR_BACKGROUND = os.getenv("PADDING_BLUR_BACKGROUND", "true").lower() in {"1", "true", "yes", "on"}

# v28.4: YouTube download resilience
YOUTUBE_DOWNLOAD_RETRIES = int(os.getenv("YOUTUBE_DOWNLOAD_RETRIES", "2"))
YOUTUBE_RETRY_BASE_SECONDS = float(os.getenv("YOUTUBE_RETRY_BASE_SECONDS", "2.0"))
