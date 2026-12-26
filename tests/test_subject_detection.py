import unittest
from unittest.mock import patch

import numpy as np

import modules.subject_detection as sd
import modules.video_processor as vp
from modules.reframing import perceive


def _blank_frame(w=640, h=360):
    return np.zeros((h, w, 3), dtype=np.uint8)


class TestSubjectDetectionSmoke(unittest.TestCase):
    """Blank frames won't trigger any Haar cascade -- these just confirm the
    full detection stack (frontal -> upscale retry -> profile -> mirrored
    profile -> body cascades -> HOG) runs end-to-end without raising, since
    that fallback chain is exactly what changed.
    """

    def test_detect_faces_does_not_crash_and_returns_list(self):
        self.assertEqual(sd.detect_faces(_blank_frame()), [])

    def test_detect_people_does_not_crash_and_returns_list(self):
        self.assertEqual(sd.detect_people(_blank_frame()), [])

    def test_subject_candidates_does_not_crash(self):
        self.assertEqual(sd.subject_candidates(_blank_frame()), [])

    def test_detect_subject_center_is_none_with_no_faces(self):
        self.assertIsNone(sd.detect_subject_center(_blank_frame()))


class TestVideoProcessorReExportsMatchSubjectDetection(unittest.TestCase):
    """video_processor.py used to define these itself; after the extraction
    to modules/subject_detection.py it re-exports them under their old
    private names so existing internal call sites and
    tests/test_video_engine.py's import keep working unchanged.
    """

    def test_detect_faces_is_the_same_function(self):
        self.assertIs(vp._detect_faces, sd.detect_faces)

    def test_detect_people_is_the_same_function(self):
        self.assertIs(vp._detect_people, sd.detect_people)

    def test_subject_candidates_is_the_same_function(self):
        self.assertIs(vp._subject_candidates, sd.subject_candidates)

    def test_detect_subject_center_is_the_same_function(self):
        self.assertIs(vp._detect_subject_center, sd.detect_subject_center)


class TestPerceivePersonFallback(unittest.TestCase):
    """reframing.perceive() previously only ever emitted "face" targets; it
    now also emits "person" targets from the body-fallback detector when
    fewer than 2 faces are found -- this is the piece that lets
    non-face-on / turned-away subjects still register as something the
    camera can track.
    """

    def test_person_target_added_when_no_faces_found(self):
        with patch("modules.reframing.detect_faces", return_value=[]), \
             patch("modules.reframing.detect_people", return_value=[(100, 50, 80, 200)]):
            targets = perceive(_blank_frame(), None)
        person_targets = [t for t in targets if t.category == "person"]
        self.assertEqual(len(person_targets), 1)
        self.assertEqual(person_targets[0].bbox, (100, 50, 80, 200))

    def test_person_target_added_when_one_face_found(self):
        with patch("modules.reframing.detect_faces", return_value=[(10, 10, 40, 40)]), \
             patch("modules.reframing.detect_people", return_value=[(300, 50, 80, 200)]):
            targets = perceive(_blank_frame(), None)
        self.assertEqual(len([t for t in targets if t.category == "face"]), 1)
        self.assertEqual(len([t for t in targets if t.category == "person"]), 1)

    def test_body_fallback_skipped_when_two_or_more_faces_found(self):
        with patch("modules.reframing.detect_faces", return_value=[(10, 10, 40, 40), (200, 10, 40, 40)]), \
             patch("modules.reframing.detect_people") as detect_people_mock:
            targets = perceive(_blank_frame(), None)
        detect_people_mock.assert_not_called()
        self.assertEqual(len([t for t in targets if t.category == "person"]), 0)

    def test_person_overlapping_an_existing_face_is_not_duplicated(self):
        # A body box roughly centered on the same spot as the detected face
        # (the face detector's own subject) should be deduplicated away,
        # not added as a second, redundant target.
        with patch("modules.reframing.detect_faces", return_value=[(100, 50, 60, 60)]), \
             patch("modules.reframing.detect_people", return_value=[(90, 40, 80, 220)]):
            targets = perceive(_blank_frame(), None)
        self.assertEqual(len([t for t in targets if t.category == "person"]), 0)

    def test_no_faces_no_bodies_yields_no_face_or_person_targets(self):
        with patch("modules.reframing.detect_faces", return_value=[]), \
             patch("modules.reframing.detect_people", return_value=[]):
            targets = perceive(_blank_frame(), None)
        self.assertEqual([t for t in targets if t.category in ("face", "person")], [])


if __name__ == "__main__":
    unittest.main()
