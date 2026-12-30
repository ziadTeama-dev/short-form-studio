"""YouTube metadata, downloads, and transcript handling."""
from __future__ import annotations

import re
import time
from urllib.parse import parse_qs, urlsplit, urlunsplit
from pathlib import Path
from typing import Any, Callable

# These integrations are declared runtime dependencies, but keep the rest of
# the application and the retry-classification tests importable in offline/dev
# environments where optional download packages have not been installed yet.
# Actual YouTube operations fail with an actionable message at the call site.
try:
    import yt_dlp
except ImportError:  # pragma: no cover - exercised by dependency-optional tests
    class _MissingYoutubeDL:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError(
                "YouTube download support requires yt-dlp. Install declared dependencies with `pip install -r requirements.txt`."
            )

    class _YtDlpUnavailable:
        YoutubeDL = _MissingYoutubeDL

    yt_dlp = _YtDlpUnavailable()  # type: ignore[assignment]

try:
    from youtube_transcript_api import YouTubeTranscriptApi
except ImportError:  # pragma: no cover - environment-dependent
    YouTubeTranscriptApi = None  # type: ignore[assignment,misc]

from config import YOUTUBE_DOWNLOAD_RETRIES, YOUTUBE_RETRY_BASE_SECONDS
from .ffmpeg_utils import ensure_h264_mp4, find_ffmpeg, validate_media_file

try:
    from youtube_transcript_api._errors import NoTranscriptFound, TranscriptsDisabled
except ImportError:  # pragma: no cover
    NoTranscriptFound = Exception
    TranscriptsDisabled = Exception


VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"}


def canonicalize_youtube_url(url: str) -> str | None:
    """Validate an unambiguous supported YouTube URL and return a canonical watch URL."""
    value = (url or "").strip()
    if not value or any(ord(ch) < 32 for ch in value) or "\\" in value:
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"https", "http"} or not parsed.netloc:
            return None
        if parsed.username is not None or parsed.password is not None or parsed.port not in (None, 80, 443):
            return None
        host = (parsed.hostname or "").lower().rstrip(".")
        if host not in YOUTUBE_HOSTS:
            return None
        path = parsed.path.rstrip("/")
        video_id = None
        if host.endswith("youtu.be"):
            parts = path.strip("/").split("/")
            if len(parts) == 1:
                video_id = parts[0]
        elif path == "/watch":
            query_values = parse_qs(parsed.query, keep_blank_values=True)
            values = query_values.get("v", [])
            if set(query_values) == {"v"} and len(values) == 1:
                video_id = values[0]
        else:
            match = re.fullmatch(r"/(?:shorts|embed|live)/([A-Za-z0-9_-]{11})", path)
            if match:
                video_id = match.group(1)
        if not video_id or not VIDEO_ID_RE.fullmatch(video_id):
            return None
        return f"https://www.youtube.com/watch?v={video_id}"
    except (ValueError, TypeError):
        return None


def extract_video_id(url: str) -> str | None:
    canonical = canonicalize_youtube_url(url)
    if not canonical:
        return None
    return parse_qs(urlsplit(canonical).query)["v"][0]


def get_video_info(url: str, retries: int = YOUTUBE_DOWNLOAD_RETRIES) -> dict[str, Any]:
    """Fetch video metadata, retrying transient network failures.

    This runs before the (much longer) download, so a blip here previously
    failed a job in the first few seconds -- cheap and worth retrying.
    """
    canonical_url = canonicalize_youtube_url(url)
    if not canonical_url:
        raise ValueError("Invalid YouTube URL. Use a standard youtube.com watch/shorts/embed or youtu.be URL.")
    url = canonical_url
    options = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}
    last_error: Exception | None = None
    for attempt in range(max(0, int(retries)) + 1):
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=False)
            return {
                "id": info.get("id"),
                "title": info.get("title") or "Unknown Title",
                "thumbnail": info.get("thumbnail"),
                "duration": int(info.get("duration") or 0),
                "uploader": info.get("uploader") or "Unknown",
                "view_count": int(info.get("view_count") or 0),
                "description": info.get("description") or "",
                "url": url,
            }
        except Exception as exc:
            last_error = exc
            if attempt >= retries or not _is_transient_download_error(exc):
                raise RuntimeError(f"Failed to fetch video info: {exc}") from exc
            time.sleep(YOUTUBE_RETRY_BASE_SECONDS * (2 ** attempt))
    raise RuntimeError(f"Failed to fetch video info after retries: {last_error}") from last_error


def _is_transient_download_error(exc: Exception) -> bool:
    """Classify a yt-dlp/network failure as retryable or permanent.

    Retrying a permanent failure (private video, removed video, geo-block,
    age gate, bad URL) just wastes the user's time and makes the batch CLI
    look hung, so those fail fast. Retrying a transient failure (a dropped
    connection, a 5xx, a rate-limit, a timeout) is the entire point --
    these are common on long unattended batch runs, where previously a
    single blip killed an otherwise-fine job.

    Permanent markers are checked FIRST: some permanent errors (e.g. a
    403 on a geo-blocked video) contain substrings that also appear in
    transient HTTP failures, so ordering matters here.
    """
    message = str(exc).lower()
    permanent_markers = (
        "private video", "video unavailable", "removed by the uploader",
        "members-only", "sign in to confirm your age", "age-restricted",
        "not available in your country", "geo", "copyright",
        "is not a valid url", "unsupported url", "incomplete youtube id",
        "this live event", "premieres in",
    )
    if any(marker in message for marker in permanent_markers):
        return False
    transient_markers = (
        "timed out", "timeout", "connection", "connection reset", "broken pipe",
        "temporarily", "try again", "429", "too many requests", "rate limit",
        "500", "502", "503", "504", "server error", "unable to download",
        "network", "ssl", "eof occurred", "handshake", "remote end closed",
    )
    return any(marker in message for marker in transient_markers)


def download_video(
    url: str,
    output_path: str | Path,
    progress_hook: Callable | None = None,
    retries: int = YOUTUBE_DOWNLOAD_RETRIES,
) -> str:
    """Download and normalize to an H.264/AAC MP4 for reliable downstream rendering.

    Transient network failures are retried with exponential backoff (see
    ``_is_transient_download_error``); permanent failures raise immediately.
    """
    last_error: Exception | None = None
    for attempt in range(max(0, int(retries)) + 1):
        try:
            return _download_video_once(url, output_path, progress_hook)
        except Exception as exc:
            last_error = exc
            if attempt >= retries or not _is_transient_download_error(exc):
                raise
            time.sleep(YOUTUBE_RETRY_BASE_SECONDS * (2 ** attempt))
    raise RuntimeError(f"Failed to download video after retries: {last_error}") from last_error


def _download_video_once(url: str, output_path: str | Path, progress_hook: Callable | None = None) -> str:
    canonical_url = canonicalize_youtube_url(url)
    if not canonical_url:
        raise ValueError("Invalid YouTube URL. Use a standard youtube.com watch/shorts/embed or youtu.be URL.")
    url = canonical_url
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found. Restart PowerShell and verify with: ffmpeg -version")

    options = {
        # Prefer YouTube AVC/H.264 to avoid AV1 decoder issues in downstream tooling.
        "format": (
            "bv*[vcodec^=avc1][height<=1080][ext=mp4]+ba[acodec^=mp4a]/"
            "b[vcodec^=avc1][height<=1080][ext=mp4]/"
            "bv*[height<=1080]+ba/"
            "b[height<=1080]/best"
        ),
        "outtmpl": str(output),
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "ffmpeg_location": str(Path(ffmpeg).parent),
    }
    if progress_hook:
        options["progress_hooks"] = [progress_hook]

    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            ydl.download([url])

        # Locate the actual output; yt-dlp may append/adjust the extension.
        candidates = [output, output.with_suffix(".mp4")]
        candidates.extend(sorted(output.parent.glob(output.stem + "*")))
        actual: Path | None = None
        actual_metadata: dict[str, Any] | None = None
        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                try:
                    actual_metadata = validate_media_file(candidate)
                    actual = candidate
                    break
                except RuntimeError:
                    continue
        if actual is None or actual_metadata is None:
            raise RuntimeError("yt-dlp finished, but no downloaded file passed FFmpeg validation.")

        normalized = ensure_h264_mp4(actual)
        # Preserve the source's audio contract: an audio-less video is valid,
        # but a source that had audio must not silently lose its audio stream.
        validate_media_file(
            normalized,
            require_audio=bool(actual_metadata.get("has_audio", False)),
        )
        return normalized
    except Exception as exc:
        raise RuntimeError(f"Failed to download video: {exc}") from exc


def _raw_entries(fetched: Any) -> list[dict[str, Any]]:
    if hasattr(fetched, "to_raw_data"):
        return fetched.to_raw_data()
    entries: list[dict[str, Any]] = []
    for item in fetched:
        if isinstance(item, dict):
            entries.append(item)
        else:
            entries.append({
                "text": getattr(item, "text", ""),
                "start": getattr(item, "start", 0.0),
                "duration": getattr(item, "duration", 0.0),
            })
    return entries


def get_transcript(video_id: str, preferred_languages: tuple[str, ...] = ("en", "ar")) -> list[dict[str, Any]]:
    if YouTubeTranscriptApi is None:
        raise RuntimeError(
            "YouTube transcript support requires youtube-transcript-api. Install declared dependencies with `pip install -r requirements.txt`."
        )
    api = YouTubeTranscriptApi()
    try:
        transcript_list = api.list(video_id)

        # Prefer manual captions in requested languages.
        try:
            manual = transcript_list.find_manually_created_transcript(list(preferred_languages))
            return _raw_entries(manual.fetch())
        except Exception:
            pass

        # Then generated captions in requested languages.
        try:
            generated = transcript_list.find_generated_transcript(list(preferred_languages))
            return _raw_entries(generated.fetch())
        except Exception:
            pass

        # Exact language lookup as a compatibility fallback.
        for language in preferred_languages:
            try:
                transcript = transcript_list.find_transcript([language])
                return _raw_entries(transcript.fetch())
            except Exception:
                continue

        # Last resort: first available track.
        for transcript in transcript_list:
            return _raw_entries(transcript.fetch())
    except (TranscriptsDisabled, NoTranscriptFound):
        raise RuntimeError("This video does not expose a usable transcript.")
    except Exception as exc:
        raise RuntimeError(f"Could not retrieve transcript: {exc}") from exc

    raise RuntimeError("No transcript available for this video.")


def format_transcript_for_ai(transcript_data: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for entry in transcript_data:
        start = max(0.0, float(entry.get("start", 0.0)))
        minutes = int(start // 60)
        seconds = int(start % 60)
        text = re.sub(r"\s+", " ", str(entry.get("text", ""))).strip()
        if text:
            lines.append(f"[{minutes:02d}:{seconds:02d}] {text}")
    return "\n".join(lines)
