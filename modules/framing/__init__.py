"""Content-aware framing decision layer.

Pipeline position::

    targets → tracking → decision → candidates → validation → camera path

Every module here is pure Python + numpy over normalized geometry: no OpenCV,
no ffmpeg, no file I/O. Perception (which *does* need OpenCV) stays in
``modules.reframing`` / ``modules.subject_detection`` and feeds this layer.
That separation is what makes the framing logic testable without rendering a
single frame of video.
"""
from .camera import (
    CameraMotionConfig,
    build_predictive_path,
    edge_violations,
    predict_position,
    step_camera,
)
from .optimizer import OptimizationResult, RepairAttempt, optimize_framing
from .relationships import (
    HysteresisSelector,
    RelationshipEvidence,
    SubjectSelection,
    group_by_relationship,
    relationship_score,
)
from .shots import (
    ClipFramingPlan,
    ShotPlan,
    plan_shot,
    split_into_shots,
    stitch_camera_path,
)
from .candidates import (
    FramingCandidate,
    generate_candidates,
    score_candidate,
    select_best_candidate,
)
from .composition import (
    composition_score,
    headroom_score,
    lead_room_score,
    thirds_score,
)
from .decision import (
    FramingAction,
    PaddingStyle,
    choose_padding_style,
    FramingDecision,
    GroupRegion,
    crop_necessity,
    decide_framing,
    enclosing_region,
    group_subjects,
    max_crop_width,
)
from .targets import (
    PRESERVE_CATEGORIES,
    SUBJECT_CATEGORIES,
    TargetCategory,
    TargetTracker,
    TrackedTarget,
    TrackState,
    iou,
)
from .validation import (
    FramingIssue,
    IssueSeverity,
    ValidationReport,
    validate_camera_path,
    validate_framing,
)

__all__ = [
    "FramingAction", "FramingDecision", "GroupRegion", "PaddingStyle", "choose_padding_style",
    "crop_necessity", "decide_framing", "enclosing_region", "group_subjects", "max_crop_width",
    "TargetCategory", "TargetTracker", "TrackedTarget", "TrackState", "iou",
    "SUBJECT_CATEGORIES", "PRESERVE_CATEGORIES",
    "FramingCandidate", "generate_candidates", "score_candidate", "select_best_candidate",
    "composition_score", "headroom_score", "lead_room_score", "thirds_score",
    "FramingIssue", "IssueSeverity", "ValidationReport", "validate_framing", "validate_camera_path",
    "CameraMotionConfig", "build_predictive_path", "edge_violations", "predict_position", "step_camera",
    "OptimizationResult", "RepairAttempt", "optimize_framing",
    "HysteresisSelector", "RelationshipEvidence", "SubjectSelection",
    "group_by_relationship", "relationship_score",
    "ClipFramingPlan", "ShotPlan", "plan_shot", "split_into_shots", "stitch_camera_path",
]
