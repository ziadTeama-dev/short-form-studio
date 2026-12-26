"""Streamlit dashboard for the YouTube → TikTok Viral Clip Studio."""
from __future__ import annotations

import os
import uuid
import csv
import io
import json
import zipfile
from pathlib import Path

import streamlit as st

from config import (
    CAPTIONS_ENABLED_BY_DEFAULT,
    CLEAN_AUDIO_BY_DEFAULT,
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
from modules.workspace import remove_workspace
from modules.transcript_edits import apply_cue_text_corrections, cues_for_interval
from modules.candidate_review import filter_sort_review_candidates


def _remove_result_files(results: list[dict]) -> None:
    """Delete only artifacts referenced by this Streamlit session's results."""
    for item in results:
        for key in ("path", "srt_path", "vtt_path", "thumbnail_path"):
            value = item.get(key)
            if not value:
                continue
            try:
                path = Path(value).resolve()
                if path.parent == OUTPUT_DIR.resolve() and path.is_file():
                    path.unlink(missing_ok=True)
            except OSError:
                continue


def _editable_segment(segment, start: float, end: float, transcript_override=None):
    updates = {"start_time": float(start), "end_time": float(end)}
    if transcript_override is not None:
        updates["transcript_override"] = [dict(cue) for cue in transcript_override]
    if hasattr(segment, "model_copy"):
        return segment.model_copy(update=updates)
    import copy
    updated = copy.copy(segment)
    updated.start_time = float(start)
    updated.end_time = float(end)
    if transcript_override is not None:
        updated.transcript_override = [dict(cue) for cue in transcript_override]
    return updated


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

with st.expander("Privacy: what is sent to Gemini?", expanded=True):
    st.markdown(
        "When you analyze a video, this app sends transcript text and a limited set of sampled image frames "
        "to Google Gemini for candidate ranking/critique. Do not proceed with confidential or sensitive media "
        "unless you are authorized to share it with Google. Local processing/downloads may also create files "
        "in this app's temp and output folders. This app requests non-stored Gemini interactions where supported; "
        "provider-side handling can vary by API feature and account terms."
    )
    ai_consent = st.checkbox("I understand and consent to sending transcript text and sampled frames to Google Gemini for this analysis.", key="gemini_data_consent")

source_ready = bool(
    api_key and ai_consent
    and ((source_mode == "YouTube" and url) or (
        source_mode == "Upload video" and uploaded_file
        and uploaded_file.size <= MAX_UPLOAD_SIZE_MB * 1024 * 1024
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
    try:
        if source_mode == "YouTube":
            status.info("Preparing YouTube video, transcript, and candidate moments…")
            prepared = prepare_youtube(url, api_key, options, on_progress=on_progress)
        else:
            incoming_dir = TEMP_DIR / "incoming"
            incoming_dir.mkdir(parents=True, exist_ok=True)
            suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
            staged_upload = incoming_dir / f"upload_{uuid.uuid4().hex}{suffix}"
            staged_upload.write_bytes(uploaded_file.getbuffer())
            status.info("Validating upload, transcribing, and analyzing candidate moments…")
            prepared = prepare_upload(staged_upload, api_key, options, on_progress=on_progress)
        st.session_state.prepared_job = prepared
        st.session_state.creator_brief = dict(prepared.options.creator_brief or {})
        st.session_state.video_info = prepared.info
        st.session_state.video_id = prepared.source_id
        st.session_state.platform = prepared.options.platform
        st.session_state.shot_boundaries = prepared.shot_boundaries
        st.session_state.candidate_preview_errors = {}
        status.success(f"Analysis complete. Review {len(prepared.segments)} candidate moments below before rendering.")
        progress.progress(100, text="Candidates ready for review")
    except Exception as exc:
        status.empty()
        progress.empty()
        message = str(exc)
        if "No module named" in message or "not installed" in message.lower():
            message += "\n\nCheck setup with `python check_environment.py` and install `pip install -r requirements-dev.txt`."
        st.error(message)
        log_event("job_failed", error=message, source_mode=source_mode)
    finally:
        if staged_upload is not None:
            staged_upload.unlink(missing_ok=True)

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
                f"{'complete-story estimate' if segment.story_complete else 'AI flagged as possibly incomplete'}"
            )
            edit_cols = st.columns([1, 1, 1, 1])
            included = edit_cols[0].checkbox("Include", value=True, key=f"{key_base}_include")
            start_value = edit_cols[1].number_input(
                "Start (seconds)", min_value=0.0, max_value=float(draft.duration),
                value=float(segment.start_time), step=0.25, key=f"{key_base}_start",
            )
            end_value = edit_cols[2].number_input(
                "End (seconds)", min_value=0.0, max_value=float(draft.duration),
                value=float(segment.end_time), step=0.25, key=f"{key_base}_end",
            )
            edit_cols[3].metric("Duration", f"{max(0, end_value - start_value):.1f}s")
            if end_value <= start_value:
                st.warning("End must be later than start; this candidate will not render until corrected.")
                if included:
                    draft_review_valid = False
                edited_segment = _editable_segment(segment, start_value, end_value)
            else:
                edited_segment = _editable_segment(segment, start_value, end_value)
                preview_path = None
                preview_key = f"{key_base}_preview_path_{int(start_value * 1000)}_{int(end_value * 1000)}"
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
                transcript_override = None
                with st.expander("Transcript & caption word corrections", expanded=False):
                    if not candidate_cues:
                        st.info("No transcript cues overlap this interval; caption text editing is unavailable here.")
                    else:
                        first_time = float(candidate_cues[0].get("start", 0.0))
                        last_cue = candidate_cues[-1]
                        last_time = float(last_cue.get("start", 0.0)) + max(0.0, float(last_cue.get("duration", 0.0)))
                        st.caption(
                            f"{len(candidate_cues)} timed cues · {format_duration(first_time)}–{format_duration(last_time)}. "
                            "Edit words only, one line per cue. Source timing and order stay fixed; the original transcript is preserved."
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
                        edited_lines = st.text_area(
                            "Timed transcript cues",
                            value=original_lines,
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
                edited_segment = _editable_segment(segment, start_value, end_value, transcript_override=transcript_override)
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
    action_cols = st.columns([1, 1, 2])
    render_clicked = action_cols[0].button(
        f"🚀 Render {len(selected_segments)} selected clip(s)",
        type="primary", disabled=not selected_segments or not draft_review_valid,
        key=f"render_selected_{draft.job_id}",
    )
    cancel_clicked = action_cols[1].button("Discard analysis", key=f"discard_{draft.job_id}")
    action_cols[2].caption("AI estimates are advisory. Exported files are not automatically published to TikTok, YouTube, or other platforms.")
    if cancel_clicked:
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
            rendered = render_prepared(draft, selected_segments, on_progress=render_progress_callback)
            new_results = _results_to_ui(rendered)
            existing_results = list(st.session_state.get("results", []))
            existing_results.extend(new_results)
            st.session_state.results = existing_results
            st.session_state.video_info = rendered.info
            st.session_state.video_id = rendered.source_id
            st.session_state.platform = rendered.platform
            st.session_state.shot_boundaries = rendered.shot_boundaries
            st.session_state.pop("prepared_job", None)
            st.success(f"Rendered {len(rendered.clips)} clip(s); {len(rendered.render_failures)} candidate(s) did not produce an export.")
            if rendered.render_failures:
                st.error("Render / hard-quality failures (these candidates were not exported):\n" + "\n".join(rendered.render_failures))
        except Exception as render_exc:
            st.error(str(render_exc))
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
                        for key in ("path", "srt_path", "vtt_path", "thumbnail_path"):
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
                        })
                    manifest = {
                        "manifest_version": 3,
                        "creator_brief": st.session_state.get("creator_brief", {}),
                        "source_id": st.session_state.get("video_id"),
                        "source_title": source_info.get("title"),
                        "source_url": source_info.get("url") or source_info.get("webpage_url"),
                        "platform": st.session_state.get("platform", "tiktok"),
                        "clips": manifest_clips,
                        "interpretation_note": "Editorial Potential and evidence summaries are uncalibrated AI estimates, not measured performance probabilities. QC warnings are heuristics. Confirm story, captions, rights and the final edit before publishing.",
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
                        "srt_filename", "vtt_filename", "thumbnail_filename",
                    ]
                    writer = csv.DictWriter(csv_buffer, fieldnames=csv_fields, extrasaction="ignore")
                    writer.writeheader()
                    for record in manifest_clips:
                        flat_record = dict(record)
                        for key in ("hashtags", "keywords", "qc_hard_failures", "qc_repair_suggestions", "qc_human_review_warnings", "qc_warnings"):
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
        extra_cols = st.columns(3)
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
        st.divider()
