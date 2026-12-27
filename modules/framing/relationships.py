"""Relationship analysis and thrash-resistant subject selection.

Two distinct problems live here, both about *which targets the camera should
care about* rather than where to put the crop.

**1. Grouping by evidence, not proximity.** ``decision.group_subjects``
clusters purely on horizontal gap. That answers "which targets happen to be
near each other?" when the question that actually matters is "which targets
need to coexist in the final composition?" Two people facing each other at a
table belong together; a presenter and an unrelated object that drifted into
the neighbouring pixels do not. This module scores a *relationship* from
several independent signals so a single one (distance) can't dominate.

**2. Hysteresis.** Without it, whichever target scores highest on a given
sampled frame wins the camera. One noisy detection then yanks attention to a
different person and back again — the "nervous editor" failure. A challenger
here must beat the incumbent by a margin *and* sustain it across consecutive
frames before the camera commits.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .targets import SUBJECT_CATEGORIES, TrackedTarget, TrackState


@dataclass
class RelationshipEvidence:
    """Why (or why not) two targets were judged to belong in one composition."""
    proximity: float = 0.0        # how close they are, normalized
    scale_similarity: float = 0.0  # similar apparent size => similar depth
    co_occurrence: float = 0.0     # how often both were present together
    motion_similarity: float = 0.0  # moving together vs independently
    vertical_alignment: float = 0.0  # sitting on a common eyeline
    total: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "proximity": round(self.proximity, 3),
            "scale_similarity": round(self.scale_similarity, 3),
            "co_occurrence": round(self.co_occurrence, 3),
            "motion_similarity": round(self.motion_similarity, 3),
            "vertical_alignment": round(self.vertical_alignment, 3),
            "total": round(self.total, 3),
        }


def relationship_score(a: TrackedTarget, b: TrackedTarget) -> RelationshipEvidence:
    """Score how strongly two targets belong in one composition, in [0, 1].

    Deliberately multi-signal: distance alone happily groups a speaker with a
    bystander who walked past, and separates two people in a wide two-shot.
    """
    ev = RelationshipEvidence()

    # --- Proximity (edge-to-edge horizontal gap) ---------------------------
    left, right = (a, b) if a.center[0] <= b.center[0] else (b, a)
    gap = max(0.0, right.bbox[0] - (left.bbox[0] + left.bbox[2]))
    ev.proximity = float(max(0.0, 1.0 - gap / 0.45))

    # --- Relative scale: similar size suggests the same plane/shot ---------
    area_a, area_b = max(1e-9, a.area), max(1e-9, b.area)
    ratio = min(area_a, area_b) / max(area_a, area_b)
    ev.scale_similarity = float(ratio)

    # --- Temporal co-occurrence: consistently on screen together? ----------
    # Approximated from persistence: two targets that have each been present
    # for most of the window were, necessarily, present together.
    ev.co_occurrence = float(min(a.persistence, b.persistence))

    # --- Motion similarity: performers moving together vs independently ----
    va, vb = a.velocity, b.velocity
    speed_a = (va[0] ** 2 + va[1] ** 2) ** 0.5
    speed_b = (vb[0] ** 2 + vb[1] ** 2) ** 0.5
    if speed_a < 0.004 and speed_b < 0.004:
        # Both essentially static: motion carries no information either way,
        # so stay neutral rather than inventing agreement.
        ev.motion_similarity = 0.5
    else:
        diff = ((va[0] - vb[0]) ** 2 + (va[1] - vb[1]) ** 2) ** 0.5
        ev.motion_similarity = float(max(0.0, 1.0 - diff / 0.09))

    # --- Vertical alignment: a shared eyeline implies a shared setup -------
    dy = abs(a.center[1] - b.center[1])
    ev.vertical_alignment = float(max(0.0, 1.0 - dy / 0.30))

    # Proximity gates the result rather than merely contributing to it. Two
    # people at opposite ends of a wide frame are not in one composition no
    # matter how alike they look -- and without this gate they score well,
    # because identical size, eyeline, persistence and (static) motion make
    # every other signal read as perfect agreement.
    supporting = float(
        0.28 * ev.scale_similarity
        + 0.24 * ev.co_occurrence
        + 0.20 * ev.motion_similarity
        + 0.28 * ev.vertical_alignment
    )
    ev.total = float(ev.proximity * (0.45 + 0.55 * supporting))
    return ev


def group_by_relationship(
    targets: list[TrackedTarget],
    *,
    threshold: float = 0.52,
    min_importance: float = 0.18,
) -> list[list[TrackedTarget]]:
    """Cluster subjects by relationship strength (single-linkage).

    Single-linkage is intentional: in a row of three people, A relates to B
    and B to C, and all three belong in one composition even though A and C
    may be far enough apart to score below threshold directly.
    """
    subjects = [
        t for t in targets
        if t.category in SUBJECT_CATEGORIES and t.importance >= min_importance
    ]
    if not subjects:
        return []
    subjects = sorted(subjects, key=lambda t: t.center[0])

    parent = list(range(len(subjects)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for i in range(len(subjects)):
        for j in range(i + 1, len(subjects)):
            if relationship_score(subjects[i], subjects[j]).total >= threshold:
                union(i, j)

    clusters: dict[int, list[TrackedTarget]] = {}
    for idx, target in enumerate(subjects):
        clusters.setdefault(find(idx), []).append(target)
    return [
        sorted(group, key=lambda t: t.center[0])
        for _root, group in sorted(clusters.items())
    ]


@dataclass
class SubjectSelection:
    """The camera's chosen subject group plus why it was (or wasn't) switched."""
    primary: TrackedTarget | None
    group: list[TrackedTarget] = field(default_factory=list)
    switched: bool = False
    reason: str = ""


class HysteresisSelector:
    """Picks the camera's subject group, resisting single-frame flips.

    ``switch_margin`` is how much better a challenger must score, and
    ``switch_frames`` is how many consecutive sampled frames it must sustain
    that lead. Both are required: a margin alone still flips on a sustained
    scoring tie, and a frame count alone flips on noise that happens to
    persist for two frames.
    """

    def __init__(self, *, switch_margin: float = 0.12, switch_frames: int = 2) -> None:
        self.switch_margin = float(switch_margin)
        self.switch_frames = int(switch_frames)
        self._incumbent_id: int | None = None
        self._challenger_id: int | None = None
        self._challenger_streak = 0
        self._primary_id: int | None = None
        self._primary_challenger_id: int | None = None
        self._primary_challenger_streak = 0

    def reset(self) -> None:
        """Clear group and primary incumbency at a hard cut."""
        self._incumbent_id = None
        self._challenger_id = None
        self._challenger_streak = 0
        self._primary_id = None
        self._primary_challenger_id = None
        self._primary_challenger_streak = 0

    def select(
        self,
        targets: list[TrackedTarget],
        *,
        score_fn=None,
    ) -> SubjectSelection:
        groups = group_by_relationship(targets)
        if not groups:
            self.reset()
            return SubjectSelection(None, [], False, "no subjects")

        def default_score(group: list[TrackedTarget]) -> float:
            # Importance and track trust remain the base. A diarization-linked
            # speaker gets a bounded bonus so the camera can prefer the person
            # actually speaking over a static listener.
            return sum(
                max(0.05, t.importance) * (0.5 + 0.5 * t.persistence)
                + 0.36 * max(0.0, min(1.0, float(t.speaker_score)))
                for t in group
            )

        def choose_primary(group: list[TrackedTarget]) -> TrackedTarget:
            # Apply a second hysteresis inside a relationship group. Without
            # this, two people in one two-shot can swap the primary crop on a
            # single noisy mouth-motion sample even though group selection is
            # stable. Audio can still move the camera to the speaker, but only
            # after the same margin + consecutive-frame checks.
            def primary_value(target: TrackedTarget) -> float:
                return (
                    max(0.05, float(target.importance))
                    + 0.85 * max(0.0, min(1.0, float(target.speaker_score)))
                )

            best_primary = max(group, key=primary_value)
            incumbent_primary = next(
                (target for target in group if target.track_id == self._primary_id),
                None,
            )
            if incumbent_primary is None:
                self._primary_id = best_primary.track_id
                self._primary_challenger_id = None
                self._primary_challenger_streak = 0
                return best_primary

            if best_primary.track_id == self._primary_id:
                self._primary_challenger_id = None
                self._primary_challenger_streak = 0
                return incumbent_primary

            if primary_value(best_primary) < primary_value(incumbent_primary) + self.switch_margin:
                self._primary_challenger_id = None
                self._primary_challenger_streak = 0
                return incumbent_primary

            if self._primary_challenger_id == best_primary.track_id:
                self._primary_challenger_streak += 1
            else:
                self._primary_challenger_id = best_primary.track_id
                self._primary_challenger_streak = 1

            if self._primary_challenger_streak >= self.switch_frames:
                self._primary_id = best_primary.track_id
                self._primary_challenger_id = None
                self._primary_challenger_streak = 0
                return best_primary
            return incumbent_primary

        scorer = score_fn or default_score
        scored = sorted(((scorer(g), g) for g in groups), key=lambda z: z[0], reverse=True)
        best_score, best_group = scored[0]
        best_id = best_group[0].track_id

        incumbent = None
        incumbent_score = 0.0
        for score, group in scored:
            if any(t.track_id == self._incumbent_id for t in group):
                incumbent, incumbent_score = group, score
                break

        if incumbent is None:
            # No incumbent still on screen -- adopt the best group outright.
            self._incumbent_id = best_id
            self._challenger_id = None
            self._challenger_streak = 0
            return SubjectSelection(
                choose_primary(best_group), best_group, True,
                "no incumbent on screen",
            )

        if best_id == self._incumbent_id or best_group is incumbent:
            self._challenger_id = None
            self._challenger_streak = 0
            return SubjectSelection(
                choose_primary(incumbent), incumbent, False,
                "incumbent retained",
            )

        if best_score < incumbent_score + self.switch_margin:
            self._challenger_streak = 0
            self._challenger_id = None
            return SubjectSelection(
                choose_primary(incumbent), incumbent, False,
                f"challenger lead {best_score - incumbent_score:.3f} below margin",
            )

        if self._challenger_id == best_id:
            self._challenger_streak += 1
        else:
            self._challenger_id = best_id
            self._challenger_streak = 1

        if self._challenger_streak >= self.switch_frames:
            self._incumbent_id = best_id
            self._challenger_id = None
            self._challenger_streak = 0
            return SubjectSelection(
                choose_primary(best_group), best_group, True,
                "challenger sustained a clear lead",
            )

        return SubjectSelection(
            choose_primary(incumbent), incumbent, False,
            f"challenger leading for {self._challenger_streak}/{self.switch_frames} frames",
        )
