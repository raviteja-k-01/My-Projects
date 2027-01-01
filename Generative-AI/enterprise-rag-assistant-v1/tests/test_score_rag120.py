import pytest

from scripts.score_rag120 import ANSWER_KEY, DATASET, RESULTS, load_rankings, read_jsonl, score


def _inputs():
    questions = {row["question_id"]: row["question"] for row in read_jsonl(DATASET)}
    return questions, read_jsonl(ANSWER_KEY), load_rankings(RESULTS, questions)


def test_answer_key_and_results_cover_every_question():
    questions, key, rankings = _inputs()
    assert {row["question_id"] for row in key} == set(questions) == set(rankings)
    assert all(bool(row["correct_passages"]) == (row["type"] != "unanswerable") for row in key)


def test_published_numbers_match_the_committed_files():
    _, key, rankings = _inputs()
    overall, held_out = score(key, rankings), score(key, rankings, "test")
    assert (overall["hits"][10], overall["questions"]) == (101, 108)
    assert round(overall["mrr"], 2) == 0.70
    assert (held_out["hits"][10], held_out["questions"]) == (35, 36)
    assert (overall["multi_fact_found"], overall["multi_fact"]) == (7, 21)


def test_score_on_a_small_known_case():
    key = [
        {"question_id": "a", "split": "dev", "type": "answerable", "correct_passages": [["x", "y"]]},
        {"question_id": "b", "split": "dev", "type": "answerable", "correct_passages": [["p"], ["q"]]},
        {"question_id": "c", "split": "dev", "type": "unanswerable", "correct_passages": []},
    ]
    result = score(key, {"a": ["n", "y"], "b": ["p"], "c": ["p"]})
    assert result["questions"] == 2
    assert result["hits"] == {1: 1, 3: 2, 5: 2, 10: 2}
    assert result["mrr"] == pytest.approx(0.75)
    assert (result["multi_fact_found"], result["multi_fact"]) == (0, 1)


def test_changed_question_text_is_rejected():
    questions, _, _ = _inputs()
    questions["E001"] += " changed"
    with pytest.raises(ValueError, match="E001"):
        load_rankings(RESULTS, questions)
