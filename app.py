"""Streamlit dashboard for the YouTube → TikTok Viral Clip Studio."""
from __future__ import annotations

import os
import uuid
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import streamlit as st

from config import (
    CAPTIONS_ENABLED_BY_DEFAULT,
    CLEAN_AUDIO_BY_DEFAULT,
    GEMINI_AGENTIC_VIDEO_ENABLED_DEFAULT,
    DEFAULT_GEMINI_MODEL,
    EXPORT_SUBTITLES_BY_DEFAULT,
    EXPORT_THUMBNAIL_BY_DEFAULT,
    MAX_CLIPS_TO_GENERATE,
    MAX_UPLOAD_SIZE_MB,
    NORMALIZE_LOUDNESS_BY_DEFAULT,
    TIGHTEN_PACING_BY_DEFAULT,
    OUTPUT_DIR,
    PAGE_ICON,
    PAGE_TITLE,
    TEMP_DIR,
)
from modules.platforms import PLATFORM_PROFILES, get_platform_profile
from modules.utils import format_duration, get_score_color, get_score_emoji, safe_html
from modules.captions import (
    THEMES as CAPTION_THEMES,
    LAYOUT_CENTERED_WORD_POP, LAYOUT_HIGHLIGHT_PHRASE, LAYOUT_ROLLING_WORDS, LAYOUT_SINGLE_WORD,
    LAYOUT_STATIC_SENTENCE,
)
from modules.observability import configure_logging, log_event
from modules.pipeline import (
    PipelineError, PipelineOptions, PreparedJob, create_candidate_preview,
    prepare_upload, prepare_youtube, render_prepared,
)
from modules.project_store import ProjectStore
from modules.workspace import create_workspace, remove_workspace
from modules.transcript_edits import (
    apply_cue_text_corrections,
    cues_for_interval,
    cues_overlapping_ranges,
    group_transcript_cues,
    subtract_intervals_from_ranges,
)
from modules.waveform import WaveformError, extract_waveform_envelope
from modules.timeline_component import accept_component_ranges, multitrack_timeline, register_streamlit_media_url
from modules.candidate_review import filter_sort_review_candidates
from modules.timeline_editor import (
    default_ranges, delete_piece, is_default_ranges, move_piece, serializable_ranges,
    split_piece, trim_piece, validate_ranges,
)


PROJECT_STORE = ProjectStore()


@st.cache_data(show_spinner=False, ttl=900, max_entries=24)
def _cached_waveform(source_path: str, source_mtime_ns: int, start_time: float, end_time: float):
    """Cache bounded waveform envelopes by source version and selected interval."""
    # source_mtime_ns intentionally participates in Streamlit's cache key so a
    # replaced local source does not display stale waveform samples.
    _ = source_mtime_ns
    return extract_waveform_envelope(source_path, start_time, end_time)


def _restore_project_draft(project_id: str) -> tuple[PreparedJob, dict]:
    """Rehydrate a saved draft and its export metadata in a fresh job workspace."""
    prepared, project = PROJECT_STORE.restore_prepared(project_id, workspace_root=TEMP_DIR)
    return prepared, project


def _remove_result_files(results: list[dict]) -> None:
    """Delete only artifacts referenced by this Streamlit session's results."""
    for item in results:
        for key in ("path", "srt_path", "vtt_path", "thumbnail_path", "edit_timeline_path"):
            value = item.get(key)
            if not value:
                continue
            try:
                path = Path(value).resolve()
                if path.parent == OUTPUT_DIR.resolve() and path.is_file():
                    path.unlink(missing_ok=True)
            except OSError:
                continue


def _editable_segment(segment, start: float, end: float, transcript_override=None, edit_ranges=None):
    updates = {"start_time": float(start), "end_time": float(end)}
    if transcript_override is not None:
        updates["transcript_override"] = [dict(cue) for cue in transcript_override]
    if edit_ranges is not None:
        updates["edit_ranges"] = serializable_ranges(edit_ranges)
    if hasattr(segment, "model_copy"):
        return segment.model_copy(update=updates)
    import copy
    updated = copy.copy(segment)
    updated.start_time = float(start)
    updated.end_time = float(end)
    if transcript_override is not None:
        updated.transcript_override = [dict(cue) for cue in transcript_override]
    if edit_ranges is not None:
        updated.edit_ranges = serializable_ranges(edit_ranges)
    return updated


def _commit_timeline_ranges(ranges_key: str, history_prefix: str, new_ranges) -> None:
    """Commit one non-destructive edit and push the previous state onto undo."""
    import copy
    undo_key = f"{history_prefix}_undo"
    redo_key = f"{history_prefix}_redo"
    undo_history = list(st.session_state.get(undo_key, []))
    undo_history.append(copy.deepcopy(st.session_state.get(ranges_key, [])))
    st.session_state[undo_key] = undo_history[-50:]
    st.session_state[redo_key] = []
    st.session_state[ranges_key] = serializable_ranges(new_ranges)
    revision_key = f"{history_prefix}_revision"
    st.session_state[revision_key] = int(st.session_state.get(revision_key, 0)) + 1
    # Widget state is reset at the top of the next rerun, before those widgets
    # are instantiated again (Streamlit disallows changing instantiated widgets).


def _results_to_ui(result):
    ui_results = []
    for clip in result.clips:
        segment = clip.segment
        ui_results.append({
            "job_id": result.job_id,
            "segment": segment,
            "path": clip.path,
            "media_meta": clip.media_meta,
            "srt_path": clip.srt_path,
            "vtt_path": clip.vtt_path,
            "thumbnail_path": clip.thumbnail_path,
            "edit_timeline_path": clip.edit_timeline_path,
            "jump_cuts_applied": clip.jump_cuts_applied,
            "seconds_removed_by_pacing": clip.seconds_removed_by_pacing,
            "shot_count": max(1, len([b for b in result.shot_boundaries if segment.start_time <= b <= segment.end_time]) - 1),
        })
    return ui_results

configure_logging()
st.set_page_config(page_title=PAGE_TITLE, page_icon=PAGE_ICON, layout="wide")

st.markdown(
    """
    <style>
      .stApp { background: radial-gradient(circle at top, #181334 0%, #0e0c1d 45%, #08070f 100%); }
      .hero { padding: 28px 0 14px; text-align:center; }
      .hero h1 { font-size: 3.1rem; margin-bottom: .35rem; font-weight: 850; }
      .hero p { color:#aaa6c3; font-size:1.05rem; }
      .card { background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.09); border-radius:20px; padding:18px; margin-bottom:16px; }
      .score { font-weight:800; border-radius:999px; padding:7px 13px; color:#fff; display:inline-block; }
      .metric-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-top:8px; }
      .metric { background:rgba(255,255,255,.04); border-radius:12px; padding:10px; text-align:center; }
      .metric b { display:block; font-size:1.15rem; }
      .muted { color:#a5a1bc; font-size:.88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="hero"><h1>🎬 YouTube + Local → Short-Form Studio</h1><p>AI candidate discovery, critique, smart reframing, audio cleanup, and platform-aware exports.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Settings")
    default_key = st.session_state.get("api_key", "") or os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input("Gemini API Key", type="password", value=default_key)
    st.session_state.api_key = api_key
    model_name = st.text_input("Gemini model ID", value=DEFAULT_GEMINI_MODEL, help="Uses the configured Gemini model ID; availability depends on your API project.")
    max_clips = st.slider("Max clips", 1, MAX_CLIPS_TO_GENERATE, min(MAX_CLIPS_TO_GENERATE, 6))
    platform_options = list(PLATFORM_PROFILES.keys())
    platform_labels = {key: profile.label for key, profile in PLATFORM_PROFILES.items()}
    platform = st.selectbox(
        "Target platform",
        options=platform_options,
        format_func=lambda key: platform_labels[key],
        index=0,
        help="The export resolution, 9:16 framing target, and caption safe-zone settings are selected for the chosen platform.",
    )
    platform_profile = get_platform_profile(platform)
    st.caption(f"{platform_profile.description} · {platform_profile.width}×{platform_profile.height}")
    st.info("AI packaging is platform-aware: hooks, captions, CTAs, keywords, and hashtags are generated for the selected platform.")
    add_captions = st.checkbox("Burn in captions", value=CAPTIONS_ENABLED_BY_DEFAULT)
    caption_preset_labels = {
        "auto": "AI Auto 🤖",
        "subtitle": "Normal",
        "viral": "Viral",
        "clean": "Clean",
        "podcast": "Podcast",
        "cinematic": "Cinematic",
        "high_energy": "High Energy",
    }
    caption_preset = st.selectbox(
        "Caption preset", list(caption_preset_labels),
        disabled=not add_captions, index=0,
        format_func=lambda value: caption_preset_labels[value],
        help="AI Auto lets Gemini choose the caption style and layout per clip based on content, pacing, tone, and visuals. "
             "Normal is a plain, classic-subtitle look: the full sentence on screen at once, no per-word color or pop effects.",
    )
    with st.expander("Advanced caption options", expanded=False):
        theme_choice = st.selectbox(
            "Color theme", ["(preset default)"] + list(CAPTION_THEMES), disabled=not add_captions
        )
        caption_theme = None if theme_choice == "(preset default)" else theme_choice
        layout_labels = {
            "auto": "AI/default",
            LAYOUT_STATIC_SENTENCE: "Normal (no effects)",
            LAYOUT_HIGHLIGHT_PHRASE: "Highlight phrase",
            LAYOUT_ROLLING_WORDS: "Rolling words",
            LAYOUT_CENTERED_WORD_POP: "Centered word pop",
            LAYOUT_SINGLE_WORD: "Single active word",
        }
        caption_layout = st.selectbox(
            "Caption layout", list(layout_labels), disabled=not add_captions, index=0,
            format_func=lambda value: layout_labels[value],
        )
        caption_debug = st.checkbox(
            "Caption debug overlay", value=False, disabled=not add_captions,
            help="Show word timing diagnostics in the rendered caption layer.",
        )
        caption_language = st.selectbox(
            "Caption language", ["auto", "en", "ar", "fr", "es", "de", "it"],
            disabled=not add_captions, index=0,
        )
    reframing_options = {
        "auto": "Auto (AI + Shots) ⭐",
        "center": "Center",
        "smooth_face": "Smooth Face",
        "dynamic_face": "Dynamic Face",
        "hybrid": "Hybrid",
    }
    reframing_override = st.selectbox(
        "Reframing strategy",
        options=list(reframing_options),
        format_func=lambda key: reframing_options[key],
        index=0,
        help="Auto lets Gemini choose per clip. Manual modes override the AI choice for every rendered clip.",
    )
    with st.expander("Audio & extras (v28)", expanded=False):
        audio_event_analysis_enabled = st.checkbox(
            "Use local audio-event signals for discovery", value=True,
            help="Adds a cached, CPU-first pass for timestamped energy spikes, energy drops, and sustained near-silence. These are acoustic heuristics only—not automatic laughter, cheering, or emotion detection. Turn off to skip the extra audio pass.",
        )
        speaker_intelligence_enabled = st.checkbox(
            "Local Speaker Intelligence (experimental)", value=False,
            help="Runs optional local pyannote diarization once per source and uses synchronized mouth motion to guide AUTO reframing. Requires the optional dependency set and a Hugging Face token for Community-1.",
        )
        if speaker_intelligence_enabled:
            if not (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")):
                st.warning("Speaker Intelligence is enabled, but HF_TOKEN is missing. Rendering will continue with the existing framing fallback.")
            st.caption("Audio inference runs locally. Accept the gated model terms and install requirements-speaker-intelligence.txt before use.")
        visual_motion_analysis_enabled = st.checkbox(
            "Analyze sparse visual motion (experimental)", value=False,
            help="Decodes sparse 1 FPS grayscale frames at 160×90 and measures optical-flow changes. This is only a motion-intensity heuristic, not action/reaction understanding, and adds CPU time. Off by default.",
        )
        normalize_loudness = st.checkbox(
            "Normalize loudness", value=NORMALIZE_LOUDNESS_BY_DEFAULT,
            help="Levels each clip to a consistent streaming loudness target (-14 LUFS) so quiet and loud "
                 "source clips don't sound wildly different back to back.",
        )
        tighten_pacing = st.checkbox(
            "Tighten pacing (remove dead air)", value=TIGHTEN_PACING_BY_DEFAULT,
            help="Automatically cuts long internal silences/pauses (>1.2s) from the middle of a clip. "
                 "Off by default since it's an opinionated edit — try it on talky podcast/interview clips.",
        )
        clean_audio = st.checkbox(
            "Clean up audio (denoise + remove rumble)", value=CLEAN_AUDIO_BY_DEFAULT,
            help="Removes low-end rumble/hum and steady background noise. Off by default: unlike simple "
                 "loudness leveling, denoising is more aggressive and can add artifacts to audio that was "
                 "already clean. Best for noisy room/mic recordings.",
        )
        export_subtitles = st.checkbox(
            "Export SRT/VTT sidecar files", value=EXPORT_SUBTITLES_BY_DEFAULT,
            help="Also writes standard caption files next to each MP4, for platforms that want a separate "
                 "caption track instead of (or in addition to) burned-in captions.",
        )
        export_thumbnail = st.checkbox(
            "Auto-pick a cover frame", value=EXPORT_THUMBNAIL_BY_DEFAULT,
            help="Samples a few frames from early in the clip and exports the sharpest, most face-forward one "
                 "as a JPG you can upload as a manual thumbnail/cover.",
        )
    st.caption("AI discovers, scores, critiques, refines boundaries, chooses a reframing strategy per clip, then renders platform-ready exports.")
    if st.button("🧹 Clear this session's clips", use_container_width=True):
        _remove_result_files(st.session_state.get("results", []))
        old_draft = st.session_state.pop("prepared_job", None)
        if old_draft is not None:
            remove_workspace(old_draft.workspace)
        for key in ("results", "video_info", "video_id", "platform", "shot_boundaries"):
            st.session_state.pop(key, None)
        st.rerun()

    st.divider()
    st.subheader("📁 Saved projects")
    try:
        saved_projects = PROJECT_STORE.list_projects(limit=15)
    except Exception as store_exc:
        saved_projects = []
        st.warning(f"Project history is unavailable: {store_exc}")
    if saved_projects:
        project_by_id = {item["id"]: item for item in saved_projects}
        active_project_id = getattr(st.session_state.get("prepared_job"), "project_id", None)
        default_index = next((i for i, item in enumerate(saved_projects) if item["id"] == active_project_id), 0)
        selected_project_id = st.selectbox(
            "Open or resume",
            options=[item["id"] for item in saved_projects],
            index=default_index,
            format_func=lambda pid: (
                f"{project_by_id[pid]['name']} · {project_by_id[pid]['status']} · "
                f"{project_by_id[pid]['candidate_count']} candidates"
            ),
            key="saved_project_selector",
        )
        selected_project = project_by_id[selected_project_id]
        st.caption(
            f"Updated: {selected_project['updated_at'][:19].replace('T', ' ')} · "
            f"{selected_project['artifact_count']} saved export files"
        )
        if st.button("Open / resume selected project", use_container_width=True, key="resume_saved_project"):
            try:
                old_draft_to_close = st.session_state.get("prepared_job")
                if old_draft_to_close is not None:
                    remove_workspace(old_draft_to_close.workspace)
                restored, saved_data = _restore_project_draft(selected_project_id)
                st.session_state.prepared_job = restored
                st.session_state.active_project_id = selected_project_id
                st.session_state.video_info = restored.info
                st.session_state.video_id = restored.source_id
                st.session_state.platform = restored.options.platform
                st.session_state.shot_boundaries = restored.shot_boundaries
                st.session_state.creator_brief = dict(restored.options.creator_brief or {})
                st.session_state.saved_project_artifacts = saved_data.get("artifacts", [])
                st.session_state.candidate_preview_errors = {}
                PROJECT_STORE.set_status(selected_project_id, "review_pending")
                st.rerun()
            except Exception as restore_exc:
                st.error(f"Could not resume this project: {restore_exc}")
        confirm_delete = st.checkbox(
            "Confirm deletion of saved project and its private source copy",
            value=False,
            key="confirm_delete_saved_project",
        )
        if st.button(
            "Delete saved project",
            use_container_width=True,
            disabled=not confirm_delete,
            key="delete_saved_project",
        ):
            try:
                open_draft = st.session_state.get("prepared_job")
                if open_draft is not None and getattr(open_draft, "project_id", None) == selected_project_id:
                    remove_workspace(open_draft.workspace)
                    st.session_state.pop("prepared_job", None)
                PROJECT_STORE.delete_project(selected_project_id)
                st.session_state.pop("saved_project_selector", None)
                st.session_state.pop("confirm_delete_saved_project", None)
                st.session_state.pop("saved_project_artifacts", None)
                st.success("Saved project and its private source copy deleted. Existing rendered exports in output/ were not deleted.")
                st.rerun()
            except Exception as delete_exc:
                st.error(f"Could not delete saved project: {delete_exc}")
    else:
        st.caption("Analyzed projects are saved here so you can close and resume editing later.")

with st.expander("🎯 Optional creator brief — guide which moments the AI looks for", expanded=False):
    brief_col1, brief_col2 = st.columns(2)
    with brief_col1:
        creator_goal = st.selectbox(
            "Content goal",
            ["balanced/automatic", "funny moments", "strong opinions/debate", "practical lessons", "surprising facts", "emotional/storytelling", "reactions/gameplay", "interview highlights"],
            help="This guides ranking. Narrative completeness remains mandatory.",
        )
        creator_audience = st.text_input("Audience / subject", placeholder="e.g. Egyptian football fans, beginner developers")
        creator_language = st.selectbox("Language preference", ["auto", "Arabic", "Egyptian Arabic", "English", "bilingual", "other"])
        creator_audience_level = st.selectbox("Audience sophistication", ["general/unspecified", "beginner", "intermediate", "expert"])
        duration_min, duration_max = st.slider("Preferred clip duration (seconds)", min_value=10, max_value=90, value=(20, 75), step=5)
    with brief_col2:
        creator_tone = st.selectbox("Energy / tone", ["natural/balanced", "calm", "comedic", "high-energy", "cinematic", "educational", "debate/intense"])
        creator_topics_include = st.text_input("Topics to include (comma-separated)", placeholder="e.g. tactics, personal story, practical advice")
        creator_topics_avoid = st.text_input("Topics to avoid (comma-separated)", placeholder="e.g. intros, sponsor reads, off-topic banter")
        creator_instruction = st.text_area("Specific instruction", placeholder="Find the funniest unexpected moments, not the guest introductions.", height=75)
        creator_style_guide = st.text_area(
            "Optional creator style guide",
            placeholder="Preferred terms, brand vocabulary, CTA tone, subtitle style…",
            height=75,
            help="Guides generated titles, hooks, captions, CTA and suggested caption treatment. It never rewrites source speech.",
        )
        creator_profanity_policy = st.selectbox(
            "Profanity in generated packaging", ["unspecified", "avoid", "allowed"],
            help="Controls generated titles/captions; original speech and transcript text are not silently censored.",
        )

source_mode = st.radio("🎬 Video source", ["YouTube", "Upload video"], horizontal=True)
url = ""
uploaded_file = None
local_title = ""
local_language = "auto"
source_has_burned_captions = False
if source_mode == "YouTube":
    url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", label_visibility="visible")
else:
    uploaded_file = st.file_uploader(
        "Upload a video from your device",
        type=["mp4", "mov", "mkv", "webm", "avi", "m4v"],
        help=f"Maximum upload size: {MAX_UPLOAD_SIZE_MB} MB. Embedded subtitles are checked before local transcription.",
    )
    local_title = st.text_input("Video title (optional)", value="", placeholder="e.g. Full podcast episode")
    local_language = st.selectbox("Transcription language", ["auto", "en", "ar", "fr", "es", "de", "it"], index=0)
    source_has_burned_captions = st.checkbox(
        "Source already has captions burned into the video",
        value=False,
        help="Prevents duplicate captions when the uploaded video already contains visible subtitles/text."
    )
    if uploaded_file is not None and uploaded_file.size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        st.error(f"This upload is {uploaded_file.size / (1024 * 1024):.1f} MB. The configured limit is {MAX_UPLOAD_SIZE_MB} MB.")

retry_upload_path: Path | None = None
stored_upload_value = st.session_state.get("retry_upload_path")
if source_mode == "Upload video" and stored_upload_value:
    try:
        candidate_path = Path(str(stored_upload_value)).expanduser().resolve()
        incoming_root = (TEMP_DIR / "incoming").resolve()
        if candidate_path.is_relative_to(incoming_root) and candidate_path.is_file() and candidate_path.stat().st_size > 0:
            retry_upload_path = candidate_path
        else:
            st.session_state.pop("retry_upload_path", None)
            st.session_state.pop("retry_upload_name", None)
    except (OSError, ValueError):
        st.session_state.pop("retry_upload_path", None)
        st.session_state.pop("retry_upload_name", None)

if source_mode == "Upload video" and uploaded_file is None and retry_upload_path is not None:
    retained_name = st.session_state.get("retry_upload_name", retry_upload_path.name)
    st.info(
        f"تم الاحتفاظ بنسخة محلية من آخر فيديو ({retained_name}). "
        "تقدر تعيد المحاولة من غير ما ترفع الملف مرة تانية."
    )
    if st.button("Discard retained upload", key="discard_retry_upload"):
        retry_upload_path.unlink(missing_ok=True)
        st.session_state.pop("retry_upload_path", None)
        st.session_state.pop("retry_upload_name", None)
        st.rerun()

with st.expander("Privacy: what is sent to Gemini?", expanded=True):
    st.markdown(
        "When you analyze a video, this app sends transcript text and a limited set of sampled image frames "
        "to Google Gemini for candidate ranking/critique. Do not proceed with confidential or sensitive media "
        "unless you are authorized to share it with Google. Local processing/downloads may also create files "
        "in this app's temp and output folders. This app requests non-stored Gemini interactions where supported; "
        "provider-side handling can vary by API feature and account terms."
    )
    ai_consent = st.checkbox("I understand and consent to sending transcript text and sampled frames to Google Gemini for this analysis.", key="gemini_data_consent")
    agentic_video_enabled = st.checkbox(
        "Enable Agentic Video Understanding (optional)",
        value=GEMINI_AGENTIC_VIDEO_ENABLED_DEFAULT,
        help="For long-form sources only: uploads the complete source video, including audio, to Gemini. Sources under the configured minimum duration use standard analysis instead.",
    )
    agentic_video_consent = False
    if agentic_video_enabled:
        st.warning(
            "For eligible long-form sources, Agentic mode uploads the full video and its audio to Google Gemini. "
            "Sources below the configured minimum duration stay on standard analysis. "
            "Use it only for media you are authorized to share."
        )
        agentic_video_consent = st.checkbox(
            "I explicitly consent to uploading the full source video (including audio) to Google Gemini.",
            key="gemini_full_video_consent",
        )

upload_source_ready = bool(
    (uploaded_file is not None and uploaded_file.size <= MAX_UPLOAD_SIZE_MB * 1024 * 1024)
    or (uploaded_file is None and retry_upload_path is not None)
)
source_ready = bool(
    api_key and ai_consent
    and (not agentic_video_enabled or agentic_video_consent)
    and ((source_mode == "YouTube" and url) or (
        source_mode == "Upload video" and upload_source_ready
    ))
)
run = st.button("🔎 Analyze candidates", type="primary", disabled=not source_ready, use_container_width=True)

if run:
    old_draft = st.session_state.pop("prepared_job", None)
    if old_draft is not None:
        remove_workspace(old_draft.workspace)
    options = PipelineOptions(
        platform=platform,
        max_clips=max_clips,
        model_name=model_name,
        add_captions=add_captions,
        caption_preset=caption_preset,
        caption_theme=caption_theme,
        caption_layout=caption_layout,
        caption_language=caption_language,
        caption_debug=caption_debug,
        reframing_override=reframing_override,
        normalize_loudness=normalize_loudness,
        tighten_pacing=tighten_pacing,
        clean_audio=clean_audio,
        audio_event_analysis_enabled=audio_event_analysis_enabled,
        visual_motion_analysis_enabled=visual_motion_analysis_enabled,
        agentic_video_enabled=agentic_video_enabled,
        speaker_intelligence_enabled=speaker_intelligence_enabled,
        export_subtitles=export_subtitles,
        export_thumbnail=export_thumbnail,
        local_language=local_language,
        source_has_burned_captions=(source_mode == "Upload video" and source_has_burned_captions),
        title=local_title,
        creator_brief={
            "content_goal": creator_goal,
            "audience_subject": creator_audience,
            "language_preference": creator_language,
            "preferred_duration_min": duration_min,
            "preferred_duration_max": duration_max,
            "energy_tone": creator_tone,
            "audience_level": creator_audience_level,
            "creator_style_guide": creator_style_guide,
            "profanity_policy": creator_profanity_policy,
            "topics_include": [item.strip() for item in creator_topics_include.split(",") if item.strip()],
            "topics_avoid": [item.strip() for item in creator_topics_avoid.split(",") if item.strip()],
            "instruction": creator_instruction,
        },
    )
    progress = st.progress(0, text="Starting…")
    status = st.empty()

    def on_progress(pct: int, message: str) -> None:
        progress.progress(max(0, min(100, int(pct))), text=message)
        status.info(message)

    staged_upload: Path | None = None
    upload_analysis_succeeded = False
    try:
        if source_mode == "YouTube":
            status.info("Preparing YouTube video, transcript, and candidate moments…")
            prepared = prepare_youtube(url, api_key, options, on_progress=on_progress)
        else:
            incoming_dir = TEMP_DIR / "incoming"
            incoming_dir.mkdir(parents=True, exist_ok=True)
            if uploaded_file is not None:
                suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
                upload_buffer = uploaded_file.getbuffer()
                upload_digest = hashlib.sha1(upload_buffer).hexdigest()
                staged_upload = incoming_dir / f"upload_{upload_digest}{suffix}"
                if not staged_upload.is_file() or staged_upload.stat().st_size != len(upload_buffer):
                    staged_upload.write_bytes(upload_buffer)
                st.session_state.retry_upload_path = str(staged_upload)
                st.session_state.retry_upload_name = uploaded_file.name
            else:
                staged_upload = retry_upload_path
            if staged_upload is None or not staged_upload.is_file():
                raise PipelineError("The retained upload is no longer available. Please select the video again.")
            status.info("Validating upload, transcribing, and analyzing candidate moments…")
            prepared = prepare_upload(staged_upload, api_key, options, on_progress=on_progress)
            upload_analysis_succeeded = True
        try:
            prepared.project_id = PROJECT_STORE.save_prepared(prepared)
            PROJECT_STORE.set_status(prepared.project_id, "review_pending")
            st.session_state.active_project_id = prepared.project_id
            st.session_state.saved_project_artifacts = []
        except Exception as persist_exc:
            prepared.project_id = None
            st.warning(
                "Analysis succeeded, but the project could not be saved for restart/resume. "
                f"The current session can still be used. Persistence error: {persist_exc}"
            )
            log_event("project_persistence_failed", error=str(persist_exc)[:400])
        st.session_state.prepared_job = prepared
        st.session_state.creator_brief = dict(prepared.options.creator_brief or {})
        st.session_state.video_info = prepared.info
        st.session_state.video_id = prepared.source_id
        st.session_state.platform = prepared.options.platform
        st.session_state.shot_boundaries = prepared.shot_boundaries
        st.session_state.candidate_preview_errors = {}
        status.success(
            f"Analysis complete. Review {len(prepared.segments)} candidate moments below before rendering."
            + (" Project saved locally for later resume." if prepared.project_id else "")
        )
        progress.progress(100, text="Candidates ready for review")
    except Exception as exc:
        status.empty()
        progress.empty()
        message = str(exc)
        if "No module named" in message or "not installed" in message.lower():
            message += "\n\nCheck setup with `python check_environment.py` and install `pip install -r requirements-dev.txt`."
        st.error(message)
        if source_mode == "Upload video" and staged_upload is not None and staged_upload.is_file():
            st.info(
                "الفيديو محفوظ محليًا بعد الفشل. اضغط Analyze candidates مرة تانية؛ "
                "الـ transcript ونتائج Agentic والرanking والمراحل المكتملة هتتسحب من الـ cache بدل إعادتها."
            )
        log_event("job_failed", error=message, source_mode=source_mode)
    finally:
        if upload_analysis_succeeded and staged_upload is not None:
            staged_upload.unlink(missing_ok=True)
            st.session_state.pop("retry_upload_path", None)
            st.session_state.pop("retry_upload_name", None)

# Review is deliberately a separate step: candidate moments can be previewed,
# omitted, and time-adjusted before any full-resolution renders are started.
draft: PreparedJob | None = st.session_state.get("prepared_job")
if draft is not None and not draft._consumed:
    st.divider()
    st.subheader("🎬 Review candidate moments")
    st.caption(
        f"Source: {draft.info.get('title', 'Video')} · {len(draft.segments)} candidates · "
        f"target: {get_platform_profile(draft.options.platform).label}. "
        "Previews show the original source composition at low resolution; final clips apply your reframing settings."
    )
    st.caption("Editorial Potential and retention curves are uncalibrated model estimates, not probabilities or measured channel performance. Compare these as review aids, not ground truth.")
    selected_segments = []
    review_state_rows = []
    try:
        saved_candidate_states = PROJECT_STORE.candidate_states(draft.project_id) if draft.project_id else {}
    except Exception as state_exc:
        saved_candidate_states = {}
        st.warning(f"Saved review decisions could not be loaded; in-session edits still work: {state_exc}")
    draft_review_valid = True
    show_previews = st.checkbox("Generate candidate preview videos (uses extra processing time)", value=False, key=f"preview_toggle_{draft.job_id}")
    filter_cols = st.columns([1.2, 1.0, 1.0, 1.2])
    story_filter = filter_cols[0].selectbox(
        "Story / evidence",
        ["All candidates", "Likely complete story", "Needs story review", "Has editorial evidence", "Missing editorial evidence"],
        key=f"review_story_filter_{draft.job_id}",
    )
    duration_filter = filter_cols[1].selectbox(
        "Duration",
        ["All durations", "Under 15s", "15–30s", "30–60s", "60s or longer"],
        key=f"review_duration_filter_{draft.job_id}",
    )
    content_types = sorted({str(getattr(item, "content_type", "other") or "other") for item in draft.segments}, key=str.casefold)
    content_type_filter = filter_cols[2].selectbox(
        "Content type", ["All content types", *content_types],
        key=f"review_content_filter_{draft.job_id}",
    )
    sort_by = filter_cols[3].selectbox(
        "Sort by", ["Source order", "Highest editorial potential", "Longest first", "Earliest source time"],
        key=f"review_sort_{draft.job_id}",
    )
    selection_cols = st.columns([1, 1, 3])
    if selection_cols[0].button("Select all candidates", key=f"review_select_all_{draft.job_id}"):
        for candidate_index in range(1, len(draft.segments) + 1):
            st.session_state[f"review_{draft.job_id}_{candidate_index}_include"] = True
    if selection_cols[1].button("Deselect all", key=f"review_deselect_all_{draft.job_id}"):
        for candidate_index in range(1, len(draft.segments) + 1):
            st.session_state[f"review_{draft.job_id}_{candidate_index}_include"] = False
    review_rows = filter_sort_review_candidates(
        draft.segments,
        story_filter=story_filter,
        duration_filter=duration_filter,
        content_type_filter=content_type_filter,
        sort_by=sort_by,
    )
    st.caption(
        f"Showing {len(review_rows)} of {len(draft.segments)} candidates. "
        "Only checked candidates currently visible here are included in this render; filtered-out candidates will not be rendered."
    )
    for idx, segment in review_rows:
        key_base = f"review_{draft.job_id}_{idx}"
        with st.container(border=True):
            heading_cols = st.columns([3, 1])
            heading_cols[0].markdown(f"**#{idx} · {safe_html(segment.title)}**")
            heading_cols[1].markdown(f"**Editorial Potential: {segment.virality_score}/100 · uncalibrated**")
            st.caption(
                f"Source candidate ID: {getattr(segment, 'source_candidate_id', 0) or 'unverified'} · "
                f"Clip interval: {format_duration(segment.start_time)} → {format_duration(segment.end_time)} · "
                f"Story completeness: {segment.story_completeness_score}/100 · "
                f"Decision: {getattr(segment, 'editorial_decision', 'KEEP')} · "
                f"{'complete-story estimate' if segment.story_complete else 'AI flagged as possibly incomplete'}"
            )
            if getattr(segment, "editorial_decision", "KEEP") == "REVIEW":
                st.warning("This clip needs human review; verify story context and visual evidence before export.")
            integrity_decision = getattr(segment, "story_integrity_decision", "REVIEW")
            integrity_issues = getattr(segment, "story_integrity_issues", []) or []
            repair_actions = getattr(segment, "boundary_repair_actions", []) or []
            original_start = getattr(segment, "original_start_time", None)
            original_end = getattr(segment, "original_end_time", None)
            with st.expander("Story integrity & automatic boundary repairs", expanded=bool(integrity_issues or repair_actions)):
                st.caption(f"Deterministic boundary-check result: {integrity_decision}. Semantic completeness remains an AI estimate, not a human-verified fact.")
                if integrity_issues:
                    st.warning("Review flags: " + "; ".join(str(value).replace("_", " ") for value in integrity_issues))
                else:
                    st.caption("No deterministic boundary warnings were raised from the available evidence.")
                if repair_actions:
                    st.markdown("**Automatic repairs applied**")
                    for action in repair_actions:
                        st.write(f"- {action}")
                if original_start is not None and original_end is not None:
                    st.caption(f"Original AI boundaries: {float(original_start):.2f}s → {float(original_end):.2f}s. Current boundaries can be edited below.")
                    if st.button("Restore original AI boundaries", key=f"{key_base}_restore_original"):
                        st.session_state[f"{key_base}_start"] = float(original_start)
                        st.session_state[f"{key_base}_end"] = float(original_end)
                        st.rerun()
            edit_cols = st.columns([1, 1, 1, 1])
            saved_state = saved_candidate_states.get(idx, {})
            included = edit_cols[0].checkbox(
                "Include", value=bool(saved_state.get("included", True)), key=f"{key_base}_include"
            )
            start_value = edit_cols[1].number_input(
                "Start (seconds)", min_value=0.0, max_value=float(draft.duration),
                value=float(segment.start_time), step=0.25, key=f"{key_base}_start",
            )
            end_value = edit_cols[2].number_input(
                "End (seconds)", min_value=0.0, max_value=float(draft.duration),
                value=float(segment.end_time), step=0.25, key=f"{key_base}_end",
            )
            edit_cols[3].metric("Duration", f"{max(0, end_value - start_value):.1f}s")

            # Timeline pieces keep original source timestamps and are assembled
            # into one export at render time. The original source is never modified.
            timeline_ui_start = min(float(start_value), float(end_value))
            timeline_ui_end = max(float(start_value), float(end_value))
            if timeline_ui_end - timeline_ui_start < 0.25:
                timeline_ui_end = min(float(draft.duration), timeline_ui_start + 0.25)
                if timeline_ui_end - timeline_ui_start < 0.25:
                    timeline_ui_start = max(0.0, timeline_ui_end - 0.25)
            history_prefix = f"{key_base}_timeline"
            ranges_key = f"{history_prefix}_ranges"
            bounds_key = f"{history_prefix}_bounds"
            outer_bounds = (round(float(timeline_ui_start), 3), round(float(timeline_ui_end), 3))
            if st.session_state.get(bounds_key) != outer_bounds or ranges_key not in st.session_state:
                restored_ranges = saved_state.get("edit_ranges") or getattr(segment, "edit_ranges", None) or []
                try:
                    if restored_ranges:
                        initial_ranges = validate_ranges(
                            restored_ranges, timeline_ui_start, timeline_ui_end, min_total_seconds=0.01,
                        )
                    else:
                        initial_ranges = default_ranges(timeline_ui_start, timeline_ui_end)
                except (TypeError, ValueError, IndexError):
                    initial_ranges = default_ranges(timeline_ui_start, timeline_ui_end)
                st.session_state[ranges_key] = initial_ranges
                st.session_state[bounds_key] = outer_bounds
                st.session_state[f"{history_prefix}_undo"] = []
                st.session_state[f"{history_prefix}_redo"] = []
                st.session_state[f"{history_prefix}_revision"] = int(st.session_state.get(f"{history_prefix}_revision", 0)) + 1

            with st.expander("🧭 Multi-segment timeline editor", expanded=bool(st.session_state.get(ranges_key) and len(st.session_state[ranges_key]) > 1)):
                st.caption(
                    "Split, trim, remove, and reorder source intervals without changing the original video. "
                    "Pieces are concatenated into one output; Arabic/English captions are remapped through the edit timeline."
                )
                revision_key = f"{history_prefix}_revision"
                seen_revision_key = f"{history_prefix}_widgets_revision"
                if st.session_state.get(seen_revision_key) != st.session_state.get(revision_key, 0):
                    for suffix in ("trim_start", "trim_end", "split_at", "active_piece", "last_active_piece"):
                        st.session_state.pop(f"{history_prefix}_{suffix}", None)
                    st.session_state[seen_revision_key] = st.session_state.get(revision_key, 0)
                try:
                    timeline_ranges = validate_ranges(
                        st.session_state[ranges_key], timeline_ui_start, timeline_ui_end, min_total_seconds=0.01,
                    )
                except (TypeError, ValueError, IndexError) as timeline_exc:
                    st.warning(f"Saved timeline needs repair: {timeline_exc}. Resetting to the full candidate interval.")
                    timeline_ranges = default_ranges(timeline_ui_start, timeline_ui_end)
                    st.session_state[ranges_key] = timeline_ranges

                st.markdown("**Output order**")
                st.caption("  →  ".join(
                    f"{i + 1}. {float(item['start']):.2f}–{float(item['end']):.2f}s"
                    for i, item in enumerate(timeline_ranges)
                ))
                source_order = [float(item["start"]) for item in timeline_ranges]
                if any(a > b for a, b in zip(source_order, source_order[1:])):
                    st.warning("This output order differs from the source chronology. Preview carefully to ensure the story remains understandable and not misleading.")
                retained_seconds = sum(float(item["end"]) - float(item["start"]) for item in timeline_ranges)
                st.caption(f"Retained material: {retained_seconds:.2f}s · pieces: {len(timeline_ranges)} · export requires 8–90 seconds before final pacing.")

                active_piece = st.selectbox(
                    "Piece to edit",
                    options=list(range(len(timeline_ranges))),
                    format_func=lambda value: (
                        f"Piece {value + 1}: {timeline_ranges[value]['start']:.2f}–{timeline_ranges[value]['end']:.2f}s"
                    ),
                    key=f"{history_prefix}_active_piece",
                )
                piece_start = float(timeline_ranges[active_piece]["start"])
                piece_end = float(timeline_ranges[active_piece]["end"])
                if st.session_state.get(f"{history_prefix}_last_active_piece") != active_piece:
                    st.session_state[f"{history_prefix}_last_active_piece"] = active_piece
                    st.session_state[f"{history_prefix}_trim_start"] = piece_start
                    st.session_state[f"{history_prefix}_trim_end"] = piece_end
                    st.session_state[f"{history_prefix}_split_at"] = (piece_start + piece_end) / 2
                trim_cols = st.columns(2)
                trim_start = trim_cols[0].number_input(
                    "Piece start (source seconds)", min_value=float(timeline_ui_start), max_value=float(timeline_ui_end),
                    value=piece_start, step=0.1, key=f"{history_prefix}_trim_start",
                )
                trim_end = trim_cols[1].number_input(
                    "Piece end (source seconds)", min_value=float(timeline_ui_start), max_value=float(timeline_ui_end),
                    value=piece_end, step=0.1, key=f"{history_prefix}_trim_end",
                )
                split_at = st.number_input(
                    "Split at source second", min_value=float(timeline_ui_start), max_value=float(timeline_ui_end),
                    value=float((piece_start + piece_end) / 2), step=0.1, key=f"{history_prefix}_split_at",
                )
                tool_cols = st.columns(4)
                if tool_cols[0].button("Apply trim", key=f"{history_prefix}_apply_trim"):
                    try:
                        updated = trim_piece(timeline_ranges, active_piece, trim_start, trim_end, timeline_ui_start, timeline_ui_end)
                        _commit_timeline_ranges(ranges_key, history_prefix, updated)
                        st.rerun()
                    except (ValueError, IndexError) as timeline_exc:
                        st.error(str(timeline_exc))
                if tool_cols[1].button("Split piece", key=f"{history_prefix}_split"):
                    try:
                        updated = split_piece(timeline_ranges, active_piece, split_at)
                        _commit_timeline_ranges(ranges_key, history_prefix, updated)
                        st.rerun()
                    except (ValueError, IndexError) as timeline_exc:
                        st.error(str(timeline_exc))
                if tool_cols[2].button("Remove piece", key=f"{history_prefix}_delete"):
                    try:
                        updated = delete_piece(timeline_ranges, active_piece, timeline_ui_start, timeline_ui_end)
                        _commit_timeline_ranges(ranges_key, history_prefix, updated)
                        st.rerun()
                    except (ValueError, IndexError) as timeline_exc:
                        st.error(str(timeline_exc))
                if tool_cols[3].button("Move later", key=f"{history_prefix}_move_down", disabled=active_piece >= len(timeline_ranges) - 1):
                    updated = move_piece(timeline_ranges, active_piece, 1)
                    _commit_timeline_ranges(ranges_key, history_prefix, updated)
                    st.rerun()
                history_cols = st.columns(4)
                if history_cols[0].button("Move earlier", key=f"{history_prefix}_move_up", disabled=active_piece <= 0):
                    updated = move_piece(timeline_ranges, active_piece, -1)
                    _commit_timeline_ranges(ranges_key, history_prefix, updated)
                    st.rerun()
                undo_key = f"{history_prefix}_undo"
                redo_key = f"{history_prefix}_redo"
                if history_cols[1].button("Undo", key=f"{history_prefix}_undo_button", disabled=not st.session_state.get(undo_key)):
                    import copy
                    previous = list(st.session_state.get(undo_key, []))
                    current = copy.deepcopy(timeline_ranges)
                    st.session_state[redo_key] = [*st.session_state.get(redo_key, []), current][-50:]
                    st.session_state[ranges_key] = previous.pop()
                    st.session_state[undo_key] = previous
                    revision_key = f"{history_prefix}_revision"
                    st.session_state[revision_key] = int(st.session_state.get(revision_key, 0)) + 1
                    st.rerun()
                if history_cols[2].button("Redo", key=f"{history_prefix}_redo_button", disabled=not st.session_state.get(redo_key)):
                    import copy
                    following = list(st.session_state.get(redo_key, []))
                    current = copy.deepcopy(timeline_ranges)
                    st.session_state[undo_key] = [*st.session_state.get(undo_key, []), current][-50:]
                    st.session_state[ranges_key] = following.pop()
                    st.session_state[redo_key] = following
                    revision_key = f"{history_prefix}_revision"
                    st.session_state[revision_key] = int(st.session_state.get(revision_key, 0)) + 1
                    st.rerun()
                if history_cols[3].button("Reset to full clip", key=f"{history_prefix}_reset"):
                    _commit_timeline_ranges(ranges_key, history_prefix, default_ranges(timeline_ui_start, timeline_ui_end))
                    st.rerun()

            try:
                timeline_ranges = validate_ranges(
                    st.session_state[ranges_key], timeline_ui_start, timeline_ui_end, min_total_seconds=0.01,
                )
                edit_ranges_to_render = [] if is_default_ranges(timeline_ranges, start_value, end_value) else timeline_ranges
                if sum(float(item["end"]) - float(item["start"]) for item in timeline_ranges) < 8.0:
                    st.warning("The current timeline retains less than 8 seconds. Add/restore material before rendering this candidate.")
                    if included:
                        draft_review_valid = False
            except (TypeError, ValueError, IndexError) as timeline_exc:
                st.warning(f"Timeline is invalid: {timeline_exc}")
                edit_ranges_to_render = []
                if included:
                    draft_review_valid = False
            if end_value <= start_value:
                edit_ranges_to_render = []

            transcript_override = getattr(segment, "transcript_override", None)
            if end_value <= start_value:
                st.warning("End must be later than start; this candidate will not render until corrected.")
                if included:
                    draft_review_valid = False
                edited_segment = _editable_segment(segment, start_value, end_value, edit_ranges=edit_ranges_to_render)
            else:
                edited_segment = _editable_segment(segment, start_value, end_value, edit_ranges=edit_ranges_to_render)
                preview_path = None
                timeline_preview_sig = hashlib.sha1(
                    json.dumps(edit_ranges_to_render, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:8]
                preview_key = f"{key_base}_preview_path_{int(start_value * 1000)}_{int(end_value * 1000)}_{timeline_preview_sig}"
                if show_previews:
                    cached_preview = st.session_state.get(preview_key)
                    if cached_preview and Path(cached_preview).is_file():
                        preview_path = cached_preview
                    else:
                        try:
                            preview_path = create_candidate_preview(draft, idx, edited_segment)
                            st.session_state[preview_key] = preview_path
                        except Exception as preview_exc:
                            st.warning(f"Candidate preview unavailable: {preview_exc}")
                    if preview_path:
                        st.video(preview_path)
                transcript_source = draft.caption_transcript or draft.transcript
                candidate_cues = cues_for_interval(transcript_source, start_value, end_value)
                with st.expander("Waveform & caption track", expanded=False):
                    st.caption(
                        "The waveform is a relative audio-energy visualization only. It does not identify speech, emotion, or meaning. "
                        "The caption track below uses source timestamps and marks cues omitted by the current timeline."
                    )
                    waveform_rows = []
                    try:
                        source_stat = Path(draft.actual_video_path).stat()
                        if not draft.has_audio:
                            st.info("This source has no audio stream. The caption track is available, but a waveform cannot be shown.")
                        else:
                            waveform_rows = _cached_waveform(
                                str(Path(draft.actual_video_path).resolve()),
                                int(source_stat.st_mtime_ns),
                                round(float(start_value), 3),
                                round(float(end_value), 3),
                            )
                            if waveform_rows:
                                st.line_chart(waveform_rows, x="source_time", y="relative_rms")
                                st.caption(f"{len(waveform_rows)} waveform bins · source {format_duration(start_value)}–{format_duration(end_value)}")
                            else:
                                st.info("No waveform samples were available for this interval.")
                    except (OSError, WaveformError, ValueError) as waveform_exc:
                        st.warning(f"Waveform preview unavailable: {waveform_exc}")

                    st.markdown("**Interactive multitrack editor**")
                    st.caption(
                        "Drag a kept segment edge to trim it, drag the segment body to shift it within a free source-time gap, "
                        "or drag a block in Output order to reorder retained pieces. Edits remain source-relative and are saved through the normal timeline history."
                    )
                    # The preview is a low-resolution proxy built only when asked (or
                    # reused from the ordinary candidate preview). Its ordered piece
                    # durations mirror the timeline, allowing browser-side playback
                    # to map output time back to immutable source time without reruns.
                    timeline_preview_signature = hashlib.sha1(
                        json.dumps({
                            "bounds": [round(float(timeline_ui_start), 4), round(float(timeline_ui_end), 4)],
                            "ranges": timeline_ranges,
                        }, sort_keys=True, ensure_ascii=False).encode("utf-8")
                    ).hexdigest()[:12]
                    sync_preview_path_key = f"{history_prefix}_sync_preview_path"
                    sync_preview_sig_key = f"{history_prefix}_sync_preview_signature"
                    if st.session_state.get(sync_preview_sig_key) != timeline_preview_signature:
                        st.session_state.pop(sync_preview_path_key, None)
                        st.session_state[sync_preview_sig_key] = timeline_preview_signature
                    # Reuse a preview already generated by the standard preview toggle.
                    if preview_path and Path(preview_path).is_file():
                        st.session_state.setdefault(sync_preview_path_key, preview_path)
                    preview_button_cols = st.columns([1, 2])
                    if preview_button_cols[0].button(
                        "Build synchronized preview",
                        key=f"{history_prefix}_build_sync_preview_{timeline_preview_signature}",
                        help="Create a low-resolution playback proxy for this exact edit order.",
                    ):
                        try:
                            with st.spinner("Building synchronized timeline preview…"):
                                preview_segment = _editable_segment(
                                    segment, float(start_value), float(end_value), edit_ranges=edit_ranges_to_render,
                                )
                                built_preview = create_candidate_preview(draft, idx, preview_segment)
                            st.session_state[sync_preview_path_key] = built_preview
                            st.session_state[sync_preview_sig_key] = timeline_preview_signature
                            st.rerun()
                        except Exception as preview_exc:
                            st.warning(f"Synchronized preview could not be built: {preview_exc}")
                    sync_preview_path = st.session_state.get(sync_preview_path_key)
                    if sync_preview_path and Path(sync_preview_path).is_file():
                        sync_preview_url = register_streamlit_media_url(
                            sync_preview_path,
                            coordinates=f"shortform-timeline-preview:{history_prefix}:{timeline_preview_signature}",
                            mimetype="video/mp4",
                        )
                        if not sync_preview_url:
                            preview_button_cols[1].caption(
                                "Preview file is ready, but the local Streamlit media URL is unavailable in this runtime. "
                                "The rest of the editor remains usable."
                            )
                    else:
                        sync_preview_url = None
                        preview_button_cols[1].caption(
                            "Build a preview to enable synchronized playback and click-to-seek on the timeline."
                        )
                    try:
                        component_value = multitrack_timeline(
                            ranges=timeline_ranges,
                            clip_start=float(timeline_ui_start),
                            clip_end=float(timeline_ui_end),
                            waveform=waveform_rows,
                            captions=candidate_cues,
                            revision=int(st.session_state.get(revision_key, 0)),
                            preview_url=sync_preview_url,
                            preview_signature=timeline_preview_signature,
                            key=f"{history_prefix}_multitrack_component",
                        )
                        accepted_ranges = accept_component_ranges(
                            component_value,
                            current_revision=int(st.session_state.get(revision_key, 0)),
                            current_ranges=timeline_ranges,
                            clip_start=float(timeline_ui_start),
                            clip_end=float(timeline_ui_end),
                        )
                        if accepted_ranges is not None:
                            _commit_timeline_ranges(ranges_key, history_prefix, accepted_ranges)
                            action = str(component_value.get("action", "edit")) if isinstance(component_value, dict) else "edit"
                            log_event(
                                "visual_timeline_edit", candidate_index=idx, action=action,
                                pieces_before=len(timeline_ranges), pieces_after=len(accepted_ranges),
                            )
                            st.rerun()
                    except Exception as component_exc:
                        st.warning(f"Interactive timeline unavailable; numeric timeline controls remain usable. {component_exc}")

                    retained_cue_rows = []
                    for cue in candidate_cues:
                        try:
                            cue_start = float(cue.get("start", 0.0))
                            cue_end = cue_start + max(0.0, float(cue.get("duration", 0.0)))
                        except (TypeError, ValueError):
                            continue
                        retained = any(
                            cue_end > float(piece["start"]) and cue_start < float(piece["end"])
                            for piece in timeline_ranges
                        )
                        retained_cue_rows.append({
                            "Source start": format_duration(cue_start),
                            "Source end": format_duration(cue_end),
                            "Timeline": "Kept" if retained else "Removed",
                            "Caption cue": str(cue.get("text", "") or ""),
                        })
                    if retained_cue_rows:
                        st.dataframe(retained_cue_rows, hide_index=True, use_container_width=True, height=240)
                    else:
                        st.info("No timed captions overlap the selected candidate interval.")

                with st.expander("Transcript editing: correct words or remove phrases", expanded=False):
                    if not candidate_cues:
                        st.info("No transcript cues overlap this interval; caption text editing is unavailable here.")
                    else:
                        # Phrase removal is a real non-destructive edit: selected
                        # source intervals are subtracted from the current EDL,
                        # removing both picture and audio during the next render.
                        active_cues = cues_overlapping_ranges(candidate_cues, timeline_ranges)
                        phrase_groups = group_transcript_cues(active_cues)
                        range_fingerprint = hashlib.sha1(
                            json.dumps(timeline_ranges, sort_keys=True, ensure_ascii=False).encode("utf-8")
                        ).hexdigest()[:8]
                        phrase_labels: list[str] = []
                        phrase_by_label: dict[str, dict] = {}
                        for phrase_index, phrase in enumerate(phrase_groups, start=1):
                            snippet = " ".join(str(phrase.get("text", "")).split())
                            if len(snippet) > 92:
                                snippet = snippet[:89].rstrip() + "…"
                            label = (
                                f"{phrase_index:02d} · {format_duration(phrase['start'])}–"
                                f"{format_duration(phrase['end'])} · {snippet}"
                            )
                            phrase_labels.append(label)
                            phrase_by_label[label] = phrase

                        st.markdown("**Remove words or phrases from the actual video and audio**")
                        st.caption(
                            "Select one or more timed phrases. The editor cuts the source intervals, with a small safety pad, "
                            "from the current timeline. Use the timeline Undo button or Reset to full clip to restore them. "
                            "Short leftovers under 0.25 seconds are discarded to avoid tiny fragments."
                        )
                        if phrase_labels:
                            selected_phrase_labels = st.multiselect(
                                "Phrases to remove",
                                options=phrase_labels,
                                key=f"{key_base}_phrase_remove_{range_fingerprint}",
                                placeholder="Choose the phrase(s) to remove…",
                            )
                            if st.button(
                                "Cut selected phrase(s) from video + audio",
                                key=f"{key_base}_apply_phrase_remove_{range_fingerprint}",
                                disabled=not selected_phrase_labels,
                            ):
                                try:
                                    cut_ranges = [
                                        (float(phrase_by_label[label]["start"]), float(phrase_by_label[label]["end"]))
                                        for label in selected_phrase_labels
                                    ]
                                    updated_ranges = subtract_intervals_from_ranges(timeline_ranges, cut_ranges)
                                    _commit_timeline_ranges(ranges_key, history_prefix, updated_ranges)
                                    log_event(
                                        "transcript_phrase_cut", candidate_index=idx,
                                        phrase_count=len(cut_ranges), pieces_before=len(timeline_ranges),
                                        pieces_after=len(updated_ranges),
                                    )
                                    st.rerun()
                                except (ValueError, TypeError, KeyError) as cut_exc:
                                    st.error(f"Phrase removal was not applied: {cut_exc}")
                        else:
                            st.info("No remaining timed phrases are available to remove. Undo or reset the timeline to restore source material.")

                        first_time = float(candidate_cues[0].get("start", 0.0))
                        last_cue = candidate_cues[-1]
                        last_time = float(last_cue.get("start", 0.0)) + max(0.0, float(last_cue.get("duration", 0.0)))
                        st.caption(
                            f"{len(candidate_cues)} timed cues · {format_duration(first_time)}–{format_duration(last_time)}. "
                            "Correct recognized words below. Text corrections preserve each source cue's timing; the original transcript remains unchanged."
                        )
                        transcript_key = f"{key_base}_transcript_text"
                        bounds_key = f"{key_base}_transcript_bounds"
                        current_bounds = (round(float(start_value), 2), round(float(end_value), 2))
                        previous_bounds = st.session_state.get(bounds_key)
                        if previous_bounds is not None and tuple(previous_bounds) != current_bounds:
                            # Boundary changes can change the cue list, so do not
                            # silently apply old line edits to different timings.
                            st.session_state.pop(transcript_key, None)
                        st.session_state[bounds_key] = current_bounds
                        original_lines = "\n".join(str(cue.get("text", "") or "") for cue in candidate_cues)
                        saved_override = getattr(segment, "transcript_override", None)
                        restored_lines = original_lines
                        if isinstance(saved_override, list) and len(saved_override) == len(candidate_cues):
                            timing_matches = all(
                                abs(float(saved.get("start", -999)) - float(original.get("start", 0))) < 0.02
                                and abs(float(saved.get("duration", -999)) - float(original.get("duration", 0))) < 0.02
                                for saved, original in zip(saved_override, candidate_cues)
                            )
                            if timing_matches:
                                restored_lines = "\n".join(str(cue.get("text", "") or "") for cue in saved_override)
                        edited_lines = st.text_area(
                            "Timed transcript cues",
                            value=restored_lines,
                            key=transcript_key,
                            height=170,
                            help="Do not add/remove lines: each line is tied to an existing source cue timestamp.",
                        )
                        if edited_lines != original_lines:
                            try:
                                transcript_override = apply_cue_text_corrections(candidate_cues, edited_lines)
                                st.caption("Corrections will apply only to this candidate's burned-in captions and SRT/VTT sidecars.")
                            except ValueError as transcript_exc:
                                st.warning(f"Transcript correction not applied: {transcript_exc} The original cue text will be used.")
                edited_segment = _editable_segment(segment, start_value, end_value, transcript_override=transcript_override, edit_ranges=edit_ranges_to_render)
            review_state_rows.append({
                "index": idx,
                "segment": segment,
                "included": bool(included),
                "start_time": float(start_value),
                "end_time": float(end_value),
                "transcript_override": transcript_override,
                "edit_ranges": edit_ranges_to_render,
                "decision": "KEEP" if included and end_value > start_value else ("REJECT" if not included else "REVIEW"),
            })
            st.markdown(f"**Hook:** {safe_html(segment.hook)}")
            st.caption(segment.reason)
            with st.expander("Editorial evidence (AI assessment; verify before publishing)", expanded=False):
                st.caption(f"Hook type: {safe_html(getattr(segment, 'hook_type', 'unknown'))} · Opening source time: {format_duration(segment.start_time)}")
                st.markdown(f"**Opening evidence:** {safe_html(getattr(segment, 'opening_evidence', 'Not provided'))}")
                st.markdown(f"**Setup/context:** {safe_html(getattr(segment, 'setup_evidence', 'Not provided'))}")
                st.markdown(f"**Payoff/conclusion:** {safe_html(getattr(segment, 'payoff_evidence', 'Not provided'))}")
                st.warning(safe_html(getattr(segment, 'uncertainty_note', 'Review context and source before publishing.')))
            if included and end_value > start_value:
                selected_segments.append(edited_segment)
    if draft.project_id and review_state_rows:
        try:
            PROJECT_STORE.save_candidate_review_states(draft.project_id, review_state_rows)
            PROJECT_STORE.set_status(draft.project_id, "review_pending")
        except Exception as state_save_exc:
            st.warning(f"Review changes are active in this session but could not be persisted: {state_save_exc}")
            log_event("project_review_save_failed", project_id=draft.project_id, error=str(state_save_exc)[:400])
    saved_artifact_rows = [
        item for item in st.session_state.get("saved_project_artifacts", [])
        if item.get("kind") == "mp4" and Path(item.get("path", "")).is_file()
    ]
    if saved_artifact_rows:
        with st.expander(f"Previously rendered exports for this project ({len(saved_artifact_rows)})", expanded=False):
            for artifact in saved_artifact_rows:
                st.caption(Path(artifact["path"]).name)
                st.code(artifact["path"], language=None)
    action_cols = st.columns([1, 1, 2])
    render_clicked = action_cols[0].button(
        f"🚀 Render {len(selected_segments)} selected clip(s)",
        type="primary", disabled=not selected_segments or not draft_review_valid,
        key=f"render_selected_{draft.job_id}",
    )
    close_label = "Save & close project" if draft.project_id else "Discard analysis"
    cancel_clicked = action_cols[1].button(close_label, key=f"discard_{draft.job_id}")
    action_cols[2].caption("AI estimates are advisory. Exported files are not automatically published to TikTok, YouTube, or other platforms.")
    if cancel_clicked:
        if draft.project_id:
            try:
                PROJECT_STORE.set_status(draft.project_id, "closed")
            except Exception as close_exc:
                st.warning(f"Project decisions are saved, but the close status could not be updated: {close_exc}")
        remove_workspace(draft.workspace)
        st.session_state.pop("prepared_job", None)
        st.rerun()
    if render_clicked:
        render_progress = st.progress(0, text="Starting final rendering…")
        render_status = st.empty()

        def render_progress_callback(pct: int, message: str) -> None:
            render_progress.progress(max(0, min(100, int(pct))), text=message)
            render_status.info(message)

        try:
            if draft.project_id:
                PROJECT_STORE.set_status(draft.project_id, "rendering")
            rendered = render_prepared(draft, selected_segments, on_progress=render_progress_callback)
            new_results = _results_to_ui(rendered)
            if draft.project_id:
                PROJECT_STORE.record_render_results(draft.project_id, new_results)
                st.session_state.saved_project_artifacts = PROJECT_STORE.load_project(draft.project_id).get("artifacts", [])
            existing_results = list(st.session_state.get("results", []))
            existing_results.extend(new_results)
            st.session_state.results = existing_results
            st.session_state.video_info = rendered.info
            st.session_state.video_id = rendered.source_id
            st.session_state.platform = rendered.platform
            st.session_state.shot_boundaries = rendered.shot_boundaries
            st.session_state.pop("prepared_job", None)
            st.success(f"Rendered {len(rendered.clips)} clip(s); {len(rendered.render_failures)} candidate(s) did not produce an export.")
            speaker_report = rendered.speaker_intelligence or {}
            if speaker_report.get("enabled") and speaker_report.get("status") == "ready":
                st.success(
                    f"Speaker Intelligence: {speaker_report.get('speaker_count', 0)} speakers, "
                    f"{speaker_report.get('turn_count', 0)} turns · "
                    f"{'cache hit' if speaker_report.get('cache_hit') else 'locally analyzed'}."
                )
            elif speaker_report.get("enabled") and speaker_report.get("status") == "fallback":
                st.warning(
                    "Speaker Intelligence could not be applied; existing framing was kept. "
                    + str(speaker_report.get("reason", "No additional details were reported."))
                )
            elif speaker_report.get("enabled") and speaker_report.get("status") == "skipped":
                st.info(str(speaker_report.get("reason", "Speaker-guided framing was skipped.")))
            if rendered.render_failures:
                st.error("Render / hard-quality failures (these candidates were not exported):\n" + "\n".join(rendered.render_failures))
        except Exception as render_exc:
            st.error(str(render_exc))
            if draft.project_id:
                try:
                    PROJECT_STORE.set_status(draft.project_id, "render_failed")
                    # render_prepared cleans its temporary workspace even on failure.
                    # Recreate the review draft from the durable source and saved decisions.
                    restored, saved_data = _restore_project_draft(draft.project_id)
                    st.session_state.prepared_job = restored
                    st.session_state.saved_project_artifacts = saved_data.get("artifacts", [])
                except Exception as restore_exc:
                    st.error(f"The render failed and the saved draft could not be reloaded: {restore_exc}")
        finally:
            render_progress.empty()

results = st.session_state.get("results", [])
info = st.session_state.get("video_info")
if info:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    with c1:
        if info.get("thumbnail"):
            st.image(info["thumbnail"], use_container_width=True)
    with c2:
        st.subheader(info.get("title", "Video"))
        st.write(f"**Channel:** {info.get('uploader', 'Unknown')}  ·  **Duration:** {format_duration(info.get('duration', 0))}  ·  **Views:** {int(info.get('view_count', 0) or 0):,}")
        detected = max(1, len(st.session_state.get("shot_boundaries", [])) - 1)
        st.caption(f"🎞️ Shot-aware pipeline: {detected} source shots detected")
    st.markdown('</div>', unsafe_allow_html=True)

if results:
    selected_platform = get_platform_profile(st.session_state.get("platform", "tiktok"))
    st.subheader(f"🏆 Ranked clips · {selected_platform.label}")
    st.caption("Exports are local files only. Direct publishing or scheduling is not implemented by this project.")
    existing_clip_paths = [Path(item["path"]) for item in results if item.get("path") and Path(item["path"]).is_file()]
    if existing_clip_paths:
        if st.button(f"📦 Prepare ZIP export ({len(existing_clip_paths)} successful clip(s) + assets)", key="prepare_clips_zip"):
            export_dir = TEMP_DIR / "exports"
            export_dir.mkdir(parents=True, exist_ok=True)
            zip_path = export_dir / f"clips_{uuid.uuid4().hex}.zip"
            try:
                source_info = st.session_state.get("video_info") or {}
                manifest_clips = []
                with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
                    seen_names = set()
                    for idx, item in enumerate(results, start=1):
                        segment = item.get("segment")
                        if segment is None:
                            continue
                        output_path = Path(item.get("path", ""))
                        meta = item.get("media_meta", {}) or {}
                        qc = meta.get("qc", {}) if isinstance(meta.get("qc", {}), dict) else {}
                        artifact_names = {}
                        for key in ("path", "srt_path", "vtt_path", "thumbnail_path", "edit_timeline_path"):
                            file_value = item.get(key)
                            if file_value:
                                artifact = Path(file_value)
                                if artifact.is_file():
                                    name = artifact.name
                                    if name in seen_names:
                                        name = f"{len(seen_names)+1}_{name}"
                                    seen_names.add(name)
                                    archive.write(artifact, arcname=name)
                                    artifact_names[key] = name
                        manifest_clips.append({
                            "clip_id": output_path.stem,
                            "source_candidate_id": getattr(segment, "source_candidate_id", None),
                            "output_filename": artifact_names.get("path", output_path.name),
                            "source_id": st.session_state.get("video_id"),
                            "source_url": source_info.get("url") or source_info.get("webpage_url"),
                            "source_title": source_info.get("title"),
                            "platform": st.session_state.get("platform", "tiktok"),
                            "source_start_seconds": float(segment.start_time),
                            "source_end_seconds": float(segment.end_time),
                            "duration_seconds": meta.get("duration"),
                            "title": getattr(segment, "title", ""),
                            "hook": getattr(segment, "hook", ""),
                            "hook_type": getattr(segment, "hook_type", "unknown"),
                            "caption": getattr(segment, "caption", ""),
                            "cta": getattr(segment, "cta", ""),
                            "hashtags": getattr(segment, "hashtags", []),
                            "keywords": getattr(segment, "keywords", []),
                            "content_type": getattr(segment, "content_type", "other"),
                            "editorial_reason": getattr(segment, "reason", ""),
                            "opening_evidence": getattr(segment, "opening_evidence", "Not provided"),
                            "setup_evidence": getattr(segment, "setup_evidence", "Not provided"),
                            "payoff_evidence": getattr(segment, "payoff_evidence", "Not provided"),
                            "uncertainty_note": getattr(segment, "uncertainty_note", "Review before publishing."),
                            "ai_editorial_estimate": getattr(segment, "virality_score", None),
                            "story_completeness_score": getattr(segment, "story_completeness_score", None),
                            "story_complete_estimate": getattr(segment, "story_complete", None),
                            "reframing_strategy": getattr(segment, "reframing_strategy", "smooth_face"),
                            "caption_preset": getattr(segment, "caption_preset", "viral"),
                            "qc_status": qc.get("status", "unavailable"),
                            "qc_hard_failures": qc.get("hard_failures", []),
                            "qc_repair_suggestions": qc.get("repair_suggestions", []),
                            "qc_human_review_warnings": qc.get("human_review_warnings", qc.get("warnings", [])),
                            "qc_warnings": qc.get("warnings", []),
                            "srt_filename": artifact_names.get("srt_path"),
                            "vtt_filename": artifact_names.get("vtt_path"),
                            "thumbnail_filename": artifact_names.get("thumbnail_path"),
                            "edit_timeline_filename": artifact_names.get("edit_timeline_path"),
                            "editorial_decision": getattr(segment, "editorial_decision", "KEEP"),
                            "story_integrity_decision": getattr(segment, "story_integrity_decision", "REVIEW"),
                            "story_integrity_issues": getattr(segment, "story_integrity_issues", []),
                            "boundary_repair_actions": getattr(segment, "boundary_repair_actions", []),
                            "original_start_seconds": getattr(segment, "original_start_time", None),
                            "original_end_seconds": getattr(segment, "original_end_time", None),
                        })
                    manifest = {
                        "manifest_version": 3,
                        "creator_brief": st.session_state.get("creator_brief", {}),
                        "source_id": st.session_state.get("video_id"),
                        "source_title": source_info.get("title"),
                        "source_url": source_info.get("url") or source_info.get("webpage_url"),
                        "platform": st.session_state.get("platform", "tiktok"),
                        "clips": manifest_clips,
                        "interpretation_note": "Editorial Potential and semantic story completeness are uncalibrated AI estimates, not measured performance probabilities. Story boundary checks are deterministic heuristics and may require review. QC warnings are heuristics. Original AI boundaries and repair actions are retained for reversal. Confirm story, captions, rights and the final edit before publishing.",
                    }
                    archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
                    csv_buffer = io.StringIO(newline="")
                    csv_fields = [
                        "clip_id", "source_candidate_id", "output_filename", "source_id", "source_url", "source_title", "platform",
                        "source_start_seconds", "source_end_seconds", "duration_seconds", "title", "hook", "hook_type",
                        "caption", "cta", "hashtags", "keywords", "content_type", "editorial_reason",
                        "opening_evidence", "setup_evidence", "payoff_evidence", "uncertainty_note",
                        "ai_editorial_estimate", "story_completeness_score", "story_complete_estimate",
                        "reframing_strategy", "caption_preset", "qc_status", "qc_hard_failures",
                        "qc_repair_suggestions", "qc_human_review_warnings", "qc_warnings",
                        "srt_filename", "vtt_filename", "thumbnail_filename", "edit_timeline_filename", "editorial_decision",
                        "story_integrity_decision", "story_integrity_issues", "boundary_repair_actions",
                        "original_start_seconds", "original_end_seconds",
                    ]
                    writer = csv.DictWriter(csv_buffer, fieldnames=csv_fields, extrasaction="ignore")
                    writer.writeheader()
                    for record in manifest_clips:
                        flat_record = dict(record)
                        for key in ("hashtags", "keywords", "qc_hard_failures", "qc_repair_suggestions", "qc_human_review_warnings", "qc_warnings", "story_integrity_issues", "boundary_repair_actions"):
                            flat_record[key] = "; ".join(map(str, flat_record.get(key) or []))
                        writer.writerow(flat_record)
                    archive.writestr("manifest.csv", csv_buffer.getvalue())
                st.session_state["prepared_zip_path"] = str(zip_path)
            except OSError as exc:
                st.error(f"Could not prepare ZIP export: {exc}")
        zip_path = Path(st.session_state.get("prepared_zip_path", ""))
        if zip_path.is_file():
            with zip_path.open("rb") as zip_file:
                st.download_button(
                    "Download prepared ZIP",
                    data=zip_file,
                    file_name=f"short_form_clips_{st.session_state.get('video_id', 'export')}.zip",
                    mime="application/zip",
                    key="download_all_clips_zip",
                    use_container_width=True,
                )
    for idx, item in enumerate(results, start=1):
        segment = item["segment"]
        path = Path(item["path"])
        if not path.exists():
            continue
        color = get_score_color(segment.virality_score)
        st.markdown(f'<div class="card"><div style="display:flex;justify-content:space-between;align-items:center;"><div><h3 style="margin:0">#{idx} · {safe_html(segment.title)}</h3><div class="muted">{format_duration(segment.start_time)} → {format_duration(segment.end_time)} · {format_duration(segment.end_time-segment.start_time)}</div></div><span class="score" style="background:{color}">{get_score_emoji(segment.virality_score)} Editorial Potential {segment.virality_score}/100</span></div></div>', unsafe_allow_html=True)
        st.video(str(path))
        qc = item.get("media_meta", {}).get("qc", {})
        if isinstance(qc, dict):
            hard_qc_failures = qc.get("hard_failures", []) or []
            repair_suggestions = qc.get("repair_suggestions", []) or []
            human_review_warnings = qc.get("human_review_warnings", qc.get("warnings", [])) or []
            if hard_qc_failures:
                st.error("Hard quality failures: " + " · ".join(safe_html(w) for w in hard_qc_failures))
            if repair_suggestions:
                st.info("Repair suggestions (not applied automatically): " + " · ".join(safe_html(w) for w in repair_suggestions))
            if human_review_warnings:
                st.warning("Human review warnings (heuristic): " + " · ".join(safe_html(w) for w in human_review_warnings))
            elif qc.get("status") == "passed_or_no_signal":
                st.caption("No advisory QC issue was detected by the limited checks; this is not proof of story, caption, or visual correctness.")
        score_cols = st.columns(5)
        score_cols[0].metric("Hook clarity", f"{segment.hook_score}/100")
        score_cols[1].metric("Context", f"{segment.context_score}/100")
        score_cols[2].metric("Story completeness", f"{segment.story_completeness_score}/100")
        score_cols[3].metric("Payoff", f"{segment.payoff_score}/100")
        score_cols[4].metric("Useful / entertaining", f"{max(segment.value_score, segment.entertainment_score)}/100")
        st.caption("These are uncalibrated editorial judgements. A high score cannot repair missing context, weak audio, or a flawed render.")
        with st.expander("Advanced scoring diagnostics (uncalibrated)", expanded=False):
            st.markdown(
                f'''<div class="metric-grid">
                    <div class="metric"><span class="muted">Viewing-continuity hypothesis</span><b>{segment.retention_score}</b></div>
                    <div class="metric"><span class="muted">Curiosity</span><b>{segment.curiosity_score}</b></div>
                    <div class="metric"><span class="muted">Emotion</span><b>{segment.emotional_score}</b></div>
                    <div class="metric"><span class="muted">Entertainment</span><b>{segment.entertainment_score}</b></div>
                    <div class="metric"><span class="muted">Shareability</span><b>{segment.shareability_score}</b></div>
                    <div class="metric"><span class="muted">Comments</span><b>{segment.comment_potential_score}</b></div>
                    <div class="metric"><span class="muted">Rewatch</span><b>{segment.rewatch_score}</b></div>
                    <div class="metric"><span class="muted">Narrative</span><b>{segment.narrative_score}</b></div>
                    <div class="metric"><span class="muted">Value</span><b>{segment.value_score}</b></div>
                    <div class="metric"><span class="muted">Visual (see evidence note)</span><b>{segment.visual_score}</b></div>
                    <div class="metric"><span class="muted">Novelty</span><b>{segment.novelty_score}</b></div>
                    <div class="metric"><span class="muted">Audio</span><b>{segment.audio_score}</b></div>
                </div>''',
                unsafe_allow_html=True,
            )
        st.caption(
            f"Content type: **{safe_html(getattr(segment, 'content_type', 'other'))}**"
            + (f" · Topics: {safe_html(', '.join(segment.topics))}" if getattr(segment, "topics", None) else "")
        )
        curve = getattr(segment, "retention_curve", None) or []
        if curve:
            curve_text = " → ".join(
                f"{float(point.get('t', 0)):.0f}s: {float(point.get('r', 0))*100:.0f}%"
                for point in curve[:12]
            )
            st.caption(f"📉 Hypothetical viewing-continuity curve — uncalibrated and not measured on your audience: {curve_text}")
        strategy_label = {
            "center": "Center",
            "smooth_face": "Smooth Face",
            "dynamic_face": "Dynamic Face",
            "hybrid": "Hybrid",
        }.get(getattr(segment, "reframing_strategy", "smooth_face"), "Smooth Face")
        st.caption(f"🎯 Reframing: **{strategy_label}** · {safe_html(getattr(segment, 'reframing_reason', 'Adaptive subject-aware framing.'))}")
        if caption_preset == "auto":
            ai_preset = getattr(segment, "caption_preset", "viral")
            ai_layout = getattr(segment, "caption_layout", "highlight_phrase")
            ai_reason = getattr(segment, "caption_reason", "Selected to match the clip content and delivery.")
            st.caption(f"🤖 AI Caption: **{safe_html(ai_preset.replace('_', ' ').title())}** · Layout: **{safe_html(ai_layout.replace('_', ' ').title())}** · Why: {safe_html(ai_reason)}")
        st.markdown(f"**Hook:** {safe_html(segment.hook)}", unsafe_allow_html=True)
        st.markdown(f"**Caption:** {safe_html(segment.caption)}", unsafe_allow_html=True)
        st.markdown(f"**CTA:** {safe_html(segment.cta)}", unsafe_allow_html=True)
        if getattr(segment, "hashtags", None):
            st.markdown(f"**Hashtags:** {safe_html(' '.join(segment.hashtags))}", unsafe_allow_html=True)
        if getattr(segment, "keywords", None):
            st.markdown(f"**Keywords:** {safe_html(', '.join(segment.keywords))}", unsafe_allow_html=True)
        st.caption(segment.reason)
        st.caption(f"📖 Story completeness: **{segment.story_completeness_score}/100** · {'Complete story/idea' if segment.story_complete else 'Rejected as incomplete'}")
        st.caption(f"Export profile: {selected_platform.label} · {selected_platform.width}×{selected_platform.height} · 9:16")
        if item.get("jump_cuts_applied"):
            st.caption(f"✂️ Pacing tightened: removed ~{item.get('seconds_removed_by_pacing', 0):.1f}s of dead air")
        with open(path, "rb") as file:
            st.download_button("⬇️ Download MP4", data=file.read(), file_name=path.name, mime="video/mp4", key=f"download_{idx}", use_container_width=True)
        extra_cols = st.columns(4)
        if item.get("srt_path") and Path(item["srt_path"]).exists():
            with extra_cols[0]:
                with open(item["srt_path"], "rb") as f:
                    st.download_button("📝 SRT", data=f.read(), file_name=Path(item["srt_path"]).name, key=f"srt_{idx}", use_container_width=True)
        if item.get("vtt_path") and Path(item["vtt_path"]).exists():
            with extra_cols[1]:
                with open(item["vtt_path"], "rb") as f:
                    st.download_button("📝 VTT", data=f.read(), file_name=Path(item["vtt_path"]).name, key=f"vtt_{idx}", use_container_width=True)
        if item.get("thumbnail_path") and Path(item["thumbnail_path"]).exists():
            with extra_cols[2]:
                with open(item["thumbnail_path"], "rb") as f:
                    st.download_button("🖼️ Cover", data=f.read(), file_name=Path(item["thumbnail_path"]).name, key=f"cover_{idx}", use_container_width=True)
        if item.get("edit_timeline_path") and Path(item["edit_timeline_path"]).exists():
            with extra_cols[3]:
                with open(item["edit_timeline_path"], "rb") as f:
                    st.download_button("🧭 Edit timeline", data=f.read(), file_name=Path(item["edit_timeline_path"]).name, mime="application/json", key=f"edl_{idx}", use_container_width=True)
        st.divider()
