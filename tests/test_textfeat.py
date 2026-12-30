import pytest

from ragmon import textfeat


def test_words_drops_stopwords_and_single_characters():
    assert textfeat.words("How many marks for a condonation?") == ["marks", "condonation"]


def test_words_keeps_numbers():
    assert "2.0" in textfeat.words("The minimum GPA is 2.0")


def test_hash_is_stable_across_processes():
    # Python's built-in hash is salted; this one must not be, or two reports
    # from the same log would disagree.
    assert textfeat.hash_token("condonation") == textfeat.hash_token("condonation")
    assert textfeat.hash_token("a") != textfeat.hash_token("b")


def test_identical_text_is_perfectly_similar():
    v = textfeat.hashed_vector("hostel fee refund")
    assert textfeat.cosine(v, v) == pytest.approx(1.0)


def test_unrelated_text_has_low_similarity():
    a = textfeat.hashed_vector("hostel fee refund")
    b = textfeat.hashed_vector("plagiarism code of conduct")
    assert textfeat.cosine(a, b) < 0.2


def test_empty_text_is_a_zero_vector():
    assert textfeat.cosine(textfeat.hashed_vector(""), textfeat.hashed_vector("anything")) == 0.0


def test_centroid_of_nothing_is_a_zero_vector():
    assert sum(textfeat.centroid([])) == 0.0


def test_centroid_points_at_the_shared_vocabulary():
    a = textfeat.hashed_vector("hostel fee")
    b = textfeat.hashed_vector("hostel fee refund")
    c = textfeat.centroid([a, b])
    assert textfeat.cosine(c, a) > textfeat.cosine(c, textfeat.hashed_vector("plagiarism"))


def test_novelty_rate_counts_words_the_baseline_never_had():
    base = ["what gpa is good standing", "how do i withdraw from a class"]
    assert textfeat.novelty_rate(["what gpa is good standing"], base) == 0.0
    assert textfeat.novelty_rate(["hostel mess fee"], base) == 1.0
    mixed = textfeat.novelty_rate(["what is the gpa and the hostel fee"], base)
    assert 0 < mixed < 1


def test_novelty_rate_of_empty_traffic_is_zero():
    assert textfeat.novelty_rate([], ["anything"]) == 0.0


def test_idf_downweights_common_words():
    idf = textfeat.build_idf(["exam hall rule", "exam hall fee", "hostel rule"])
    assert idf["exam"] < idf["hostel"]


def test_length_stats_counts_content_words():
    assert textfeat.length_stats(["what is the gpa rule", "plagiarism"]) == [2, 1]
