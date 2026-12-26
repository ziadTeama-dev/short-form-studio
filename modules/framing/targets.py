"""Unified target representation and persistent-identity tracking.

Replaces the previous approach in ``reframing.estimate_camera_path``, which
matched each frame's targets to the *nearest target of the same category* in
the previous frame and hardcoded ``persistence = 0.75``. That has three
concrete failure modes this module fixes:

  * **Identity switching.** Two people crossing paths swap identities, because
    "nearest same-category" has no memory of which track was which.
  * **No lost/reacquired state.** A subject briefly leaving frame (or a missed
    detection on one sampled frame) destroyed the track entirely, so velocity
    and persistence reset to zero and the camera lurched.
  * **Fake persistence.** Every matched target reported the same 0.75, so
    persistence carried no information and couldn't distinguish a rock-solid
    subject from a one-frame flicker.

Matching is greedy over a combined IoU + centre-distance + size-similarity
affinity. Greedy (rather than optimal Hungarian assignment) is a deliberate
cost choice: target counts per frame are small (<10 here), the affinity gate
rejects implausible pairings outright, and this runs over sampled frames
rather than every frame. Optimal assignment would add a dependency and
measurable cost for a difference that does not show up at this scale.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TargetCategory(str, Enum):
    """Kinds of evidence the perception layer can produce.

    Deliberately kept as a string enum so existing code comparing
    ``target.category == "face"`` keeps working unchanged.
    """
    FACE = "face"
    PERSON = "person"
    OBJECT = "object"
    TEXT = "text"
    SCREEN = "screen"
    SALIENT = "salient"
    MOTION = "motion"


# Categories that represent "a thing the viewer is watching" as opposed to
# regions that merely must not be destroyed (text/screen) or weak evidence
# (motion/saliency).
SUBJECT_CATEGORIES = frozenset({TargetCategory.FACE.value, TargetCategory.PERSON.value})
# Categories whose content is information the viewer would *lose* if cropped
# away -- these become preservation constraints, not attraction targets.
PRESERVE_CATEGORIES = frozenset({TargetCategory.TEXT.value, TargetCategory.SCREEN.value})


class TrackState(str, Enum):
    """Target lifecycle: NEW -> CONFIRMED -> UNCERTAIN -> LOST -> REACQUIRED.

    ``CONFIRMED`` is the spec's "TRACKED" state; the name is kept because
    existing callers and tests already compare against it, and renaming it
    would be a gratuitous compatibility break.

    ``UNCERTAIN`` is the state that prevents camera thrashing: a track that
    just missed a frame is not yet lost, and the camera must not hand
    attention to a different subject on the strength of one bad detection.
    """
    NEW = "tentative"          # seen too few times to trust yet (legacy value)
    TENTATIVE = "tentative"    # backwards-compatible alias for NEW
    CONFIRMED = "confirmed"    # stable, trustworthy identity ("TRACKED")
    UNCERTAIN = "uncertain"    # recently missed; still believed present
    LOST = "lost"              # gone long enough to stop trusting position
    REACQUIRED = "reacquired"  # came back after being UNCERTAIN/LOST


@dataclass
class TrackedTarget:
    """A target with identity maintained across sampled frames.

    Normalized coordinates (0..1) throughout, so a track stays meaningful
    across frames extracted at different analysis widths.
    """
    track_id: int
    category: str
    # Normalized bbox: (x, y, w, h) with origin top-left.
    bbox: tuple[float, float, float, float]
    confidence: float = 0.5
    importance: float = 0.5
    velocity: tuple[float, float] = (0.0, 0.0)
    state: str = TrackState.TENTATIVE.value
    hits: int = 1               # total frames matched
    age: int = 1                # total frames since created
    misses: int = 0             # consecutive frames missed
    last_seen_index: int = 0
    reacquisitions: int = 0
    # Hysteresis accumulator: how long this track has been the camera's chosen
    # subject. A challenger must out-score an incumbent for several
    # consecutive frames before the camera switches -- see `TargetTracker`.
    selection_streak: int = 0
    semantic_score: float = 0.0
    action_score: float = 0.0
    speaker_score: float = 0.0
    text_score: float = 0.0
    source: str = "vision"
    history: list[tuple[float, float]] = field(default_factory=list)

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2.0, y + h / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.bbox[2]) * max(0.0, self.bbox[3])

    @property
    def persistence(self) -> float:
        """How trustworthy this identity is, from actual match history.

        Unlike the old hardcoded 0.75, this genuinely distinguishes a subject
        present in every sampled frame from a one-frame detector flicker.
        """
        if self.age <= 0:
            return 0.0
        ratio = self.hits / float(self.age)
        # A long-lived track that has been matched most frames is the most
        # trustworthy; cap the length bonus so a very long clip doesn't make
        # every surviving track look equally perfect.
        length_bonus = min(1.0, self.hits / 6.0)
        return float(max(0.0, min(1.0, 0.45 * ratio + 0.55 * ratio * length_bonus)))

    @property
    def edge_proximity(self) -> float:
        """0 at frame centre, 1 when the box touches a frame edge."""
        x, y, w, h = self.bbox
        return float(max(0.0, min(1.0, max(
            0.0 - x, 0.0 - y, (x + w) - 1.0, (y + h) - 1.0,
            # distance-to-edge form: how close the nearest edge of the box is
            1.0 - min(x, y, 1.0 - (x + w), 1.0 - (y + h)) * 4.0,
        ))))

    @property
    def is_reliable(self) -> bool:
        """Trustworthy enough to base a camera decision on."""
        return self.state in {
            TrackState.CONFIRMED.value, TrackState.REACQUIRED.value,
            TrackState.UNCERTAIN.value,
        }

    def is_subject(self) -> bool:
        return self.category in SUBJECT_CATEGORIES

    def is_preserve_region(self) -> bool:
        return self.category in PRESERVE_CATEGORIES


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = max(1e-9, aw * ah + bw * bh - inter)
    return float(inter / union)


def _affinity(track: TrackedTarget, det_bbox: tuple[float, float, float, float]) -> float:
    """Combined IoU / distance / size affinity in [0, 1]; higher is a better match.

    Distance is measured against the track's *predicted* next position rather
    than its last observed one, so a subject moving steadily across frame is
    still matched correctly instead of being handed to a closer stationary
    track -- the exact situation that causes identity swaps when two people
    cross paths.
    """
    overlap = iou(track.bbox, det_bbox)

    pcx = track.center[0] + track.velocity[0]
    pcy = track.center[1] + track.velocity[1]
    dcx, dcy = det_bbox[0] + det_bbox[2] / 2.0, det_bbox[1] + det_bbox[3] / 2.0
    distance = ((pcx - dcx) ** 2 + (pcy - dcy) ** 2) ** 0.5
    closeness = max(0.0, 1.0 - distance / 0.35)

    track_area, det_area = track.area, max(1e-9, det_bbox[2] * det_bbox[3])
    size_ratio = min(track_area, det_area) / max(1e-9, max(track_area, det_area))

    return float(0.45 * overlap + 0.40 * closeness + 0.15 * size_ratio)


class TargetTracker:
    """Greedy multi-object tracker maintaining persistent IDs across frames."""

    def __init__(
        self,
        *,
        min_affinity: float = 0.22,
        max_misses: int = 3,
        confirm_hits: int = 2,
        velocity_smoothing: float = 0.6,
    ) -> None:
        self.min_affinity = float(min_affinity)
        self.max_misses = int(max_misses)
        self.confirm_hits = int(confirm_hits)
        self.velocity_smoothing = float(velocity_smoothing)
        self._next_id = 1
        self.tracks: list[TrackedTarget] = []
        self._frame_index = 0

    def reset(self) -> None:
        """Drop all identities -- call at a hard shot boundary.

        Across a cut, pixel-space continuity is meaningless: matching a face
        in shot B to a face in shot A would be inventing an identity
        relationship that doesn't exist.
        """
        self.tracks = []

    def update(self, detections: list[dict]) -> list[TrackedTarget]:
        """Advance one sampled frame.

        ``detections``: dicts with at least ``category`` and normalized
        ``bbox``; optional ``confidence`` and per-category scores. Returns the
        currently visible (non-lost) tracks.
        """
        self._frame_index += 1
        for track in self.tracks:
            track.age += 1

        unmatched = list(range(len(detections)))
        pairs: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self.tracks):
            for di in unmatched:
                det = detections[di]
                # Never match across categories: a "face" track must not be
                # continued by a "screen" detection just because they overlap.
                if det.get("category") != track.category:
                    continue
                score = _affinity(track, tuple(det["bbox"]))
                if score >= self.min_affinity:
                    pairs.append((score, ti, di))

        pairs.sort(reverse=True)
        used_tracks: set[int] = set()
        used_dets: set[int] = set()
        for score, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            used_tracks.add(ti)
            used_dets.add(di)
            self._apply_match(self.tracks[ti], detections[di])

        for di, det in enumerate(detections):
            if di not in used_dets:
                self.tracks.append(self._create_track(det))

        for ti, track in enumerate(self.tracks):
            if ti in used_tracks or track.last_seen_index == self._frame_index:
                continue
            track.misses += 1
            track.selection_streak = 0
            if track.misses > self.max_misses:
                track.state = TrackState.LOST.value
            else:
                # One missed detection is not evidence the subject left. Mark
                # UNCERTAIN and keep coasting so the camera doesn't abandon
                # them (or jump to someone else) over a single detector blink.
                if track.state != TrackState.NEW.value:
                    track.state = TrackState.UNCERTAIN.value
                # Coast on last known velocity so a one-frame detector miss
                # doesn't reset the camera's idea of where the subject is.
                cx, cy = track.center
                w, h = track.bbox[2], track.bbox[3]
                ncx, ncy = cx + track.velocity[0], cy + track.velocity[1]
                track.bbox = (ncx - w / 2.0, ncy - h / 2.0, w, h)

        self.tracks = [
            t for t in self.tracks
            if not (t.state == TrackState.LOST.value and t.misses > self.max_misses * 2)
        ]
        return [t for t in self.tracks if t.state != TrackState.LOST.value]

    def _create_track(self, det: dict) -> TrackedTarget:
        track = TrackedTarget(
            track_id=self._next_id,
            category=str(det.get("category", "object")),
            bbox=tuple(det["bbox"]),
            confidence=float(det.get("confidence", 0.5)),
            importance=float(det.get("importance", det.get("confidence", 0.5))),
            semantic_score=float(det.get("semantic_score", 0.0)),
            action_score=float(det.get("action_score", 0.0)),
            speaker_score=float(det.get("speaker_score", 0.0)),
            text_score=float(det.get("text_score", 0.0)),
            source=str(det.get("source", "vision")),
            last_seen_index=self._frame_index,
        )
        track.history.append(track.center)
        self._next_id += 1
        return track

    def _apply_match(self, track: TrackedTarget, det: dict) -> None:
        was_missing = track.misses > 0 or track.state in {
            TrackState.UNCERTAIN.value, TrackState.LOST.value,
        }
        old_cx, old_cy = track.center
        new_bbox = tuple(det["bbox"])
        new_cx = new_bbox[0] + new_bbox[2] / 2.0
        new_cy = new_bbox[1] + new_bbox[3] / 2.0

        raw_vx, raw_vy = new_cx - old_cx, new_cy - old_cy
        a = self.velocity_smoothing
        track.velocity = (
            a * track.velocity[0] + (1.0 - a) * raw_vx,
            a * track.velocity[1] + (1.0 - a) * raw_vy,
        )
        track.bbox = new_bbox
        track.confidence = float(det.get("confidence", track.confidence))
        track.importance = float(det.get("importance", track.importance))
        track.semantic_score = float(det.get("semantic_score", track.semantic_score))
        track.action_score = float(det.get("action_score", track.action_score))
        track.speaker_score = float(det.get("speaker_score", track.speaker_score))
        track.text_score = float(det.get("text_score", track.text_score))
        track.hits += 1
        track.misses = 0
        track.last_seen_index = self._frame_index
        track.history.append((new_cx, new_cy))
        if was_missing:
            track.reacquisitions += 1
            track.state = TrackState.REACQUIRED.value
        elif track.state in {TrackState.NEW.value, TrackState.REACQUIRED.value} and track.hits >= self.confirm_hits:
            track.state = TrackState.CONFIRMED.value
        elif track.state == TrackState.UNCERTAIN.value:
            track.state = TrackState.CONFIRMED.value

    def predict(self, track: TrackedTarget, horizon_frames: float = 1.0) -> tuple[float, float]:
        """Predicted centre ``horizon_frames`` sampled-frames ahead."""
        cx, cy = track.center
        return cx + track.velocity[0] * horizon_frames, cy + track.velocity[1] * horizon_frames
