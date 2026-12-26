from modules.candidate_engine import _ends_sentence, build_units


def _cues(texts, *, duration=0.7, spacing=0.8):
    return [
        {"start": index * spacing, "duration": duration, "text": text}
        for index, text in enumerate(texts)
    ]


def test_arabic_question_mark_separates_short_sentences():
    units = build_units(_cues([
        "إيه اللي حصل هنا؟",
        "ده كان غريب جدًا.",
        "وبعدين مشينا.",
    ]))
    assert len(units) == 3
    assert units[0][2].endswith("؟")
    assert units[1][2].endswith(".")


def test_mixed_arabic_english_and_unicode_terminal_punctuation():
    units = build_units(_cues([
        "ده كان different جدًا؟",
        "وبعدين حصل كده۔",
        "Then we left after that.",
    ]))
    assert len(units) == 3
    assert units[0][2].endswith("؟")
    assert units[1][2].endswith("۔")
    assert "different" in units[0][2]


def test_english_sentence_behavior_and_closing_quotes_remain_stable():
    units = build_units(_cues([
        'We need to talk about this now.',
        'She said "that was the right answer!"',
    ]))
    assert len(units) == 2
    assert units[0][2] == "We need to talk about this now."
    assert units[1][2].endswith('!"')


def test_abbreviations_initials_and_decimal_context_do_not_split_early():
    assert not _ends_sentence("Dr.", "Ahmed explained the details.")
    assert not _ends_sentence("J.R.", "Smith said it was useful.")
    assert not _ends_sentence("The measured value is 3.", "14 units were recorded.")
    units = build_units(_cues([
        "Dr.",
        "Ahmed explained the full result to everyone today.",
        "The next sentence is separate and fully complete.",
    ]))
    assert len(units) == 2
    assert units[0][2].startswith("Dr. Ahmed")


def test_punctuation_poor_asr_still_flushes_at_duration_safety_boundary():
    texts = ["we", "were", "talking", "about", "the", "whole", "thing", "with", "no", "punctuation", "after", "that"]
    units = build_units(_cues(texts, duration=0.6, spacing=0.8))
    assert len(units) >= 2
    assert "punctuation" in " ".join(unit[2] for unit in units)
    assert all(end > start for start, end, _text in units)


def test_candidate_dedup_requires_temporal_and_textual_similarity():
    from modules.candidate_engine import Candidate, _is_duplicate_candidate_pair
    from modules.embeddings import HashEmbeddingProvider

    provider = HashEmbeddingProvider(dimensions=192)
    distinct_a = Candidate(1, 0.0, 20.0, "The train arrived at the station before sunrise.", 0.1, 0.4, ("train", "station", "sunrise"))
    distinct_b = Candidate(2, 0.0, 20.0, "The football team celebrated a late winning goal.", 0.1, 0.4, ("football", "team", "winning", "goal"))
    repeated = Candidate(3, 0.0, 20.0, "The train arrived at the station before sunrise.", 0.1, 0.4, ("train", "station", "sunrise"))
    non_overlapping_repeat = Candidate(4, 30.0, 50.0, "The train arrived at the station before sunrise.", 0.1, 0.4, ("train", "station", "sunrise"))
    vectors = provider.embed([distinct_a.text, distinct_b.text, repeated.text, non_overlapping_repeat.text])

    assert not _is_duplicate_candidate_pair(distinct_a, distinct_b, vectors[0], vectors[1])
    assert _is_duplicate_candidate_pair(distinct_a, repeated, vectors[0], vectors[2])
    assert not _is_duplicate_candidate_pair(distinct_a, non_overlapping_repeat, vectors[0], vectors[3])


def test_topic_level_similarity_without_distinctive_word_overlap_is_not_enough():
    from modules.candidate_engine import Candidate, _is_duplicate_candidate_pair

    generic_a = Candidate(1, 0.0, 20.0, "I don't know what happened but the train stopped.", 0.1, 0.4)
    generic_b = Candidate(2, 0.0, 20.0, "I don't know what happened but the football team scored.", 0.1, 0.4)
    # Simulate high topic-level cosine similarity from an optional semantic model.
    vector_a = [1.0, 0.0]
    vector_b = [0.95, 0.3122498999]
    assert not _is_duplicate_candidate_pair(generic_a, generic_b, vector_a, vector_b)


def test_arabic_duplicate_text_and_mixed_language_duplicates_are_recognized():
    from modules.candidate_engine import Candidate, _is_duplicate_candidate_pair
    from modules.embeddings import HashEmbeddingProvider

    provider = HashEmbeddingProvider(dimensions=192)
    pairs = [
        ("ده كان رائع جدًا واتفقنا نرجع بكرة", "دَه كان رائع جداً واتفقنا نرجع بكرة"),
        ("The final goal changed كل شيء في المباراة", "the final goal changed كل شيء في المباراة"),
    ]
    texts = [text for pair in pairs for text in pair]
    vectors = provider.embed(texts)
    for idx in (0, 2):
        left = Candidate(idx + 1, 0.0, 18.0, texts[idx], 0.1, 0.4)
        right = Candidate(idx + 2, 1.0, 19.0, texts[idx + 1], 0.1, 0.4)
        assert _is_duplicate_candidate_pair(left, right, vectors[idx], vectors[idx + 1])


def test_short_arabic_two_word_question_is_not_merged_with_next_sentence():
    units = build_units(_cues(["ليه كده؟", "خلينا نبدأ من جديد."]))
    assert len(units) == 2
    assert units[0][2] == "ليه كده؟"
    assert units[1][2] == "خلينا نبدأ من جديد."


def test_english_near_duplicate_with_same_content_words_is_detected():
    from modules.candidate_engine import Candidate, _is_duplicate_candidate_pair
    from modules.embeddings import HashEmbeddingProvider

    left = Candidate(1, 10.0, 25.0, "The final goal changed everything in the match.", 0.1, 0.4)
    right = Candidate(2, 11.0, 26.0, "The final goal changed everything in this match!", 0.1, 0.4)
    vectors = HashEmbeddingProvider(dimensions=192).embed([left.text, right.text])
    assert _is_duplicate_candidate_pair(left, right, vectors[0], vectors[1])
