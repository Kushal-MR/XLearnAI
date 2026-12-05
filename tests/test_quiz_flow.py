"""
End-to-end tests for the quiz flow, using Streamlit's built-in AppTest
(runs app.py headless, no browser needed).

Run from the XLearnAI folder:
    python -m pytest tests -v

What is covered (from the PR #2 review):
  * submitting an answer opens the review screen and logs the answer once
  * the logged response time is measured at submit, not after AI processing
  * a timeout ends the question, logs answered=False and the time limit
  * if the AI fails, the answer is kept, the quiz is not stuck, retry works,
    and the student can carry on without the AI
"""
import json
import os
import sys
import time

import pytest
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import feedback  # noqa: E402  (the app's own logger; we point it at a temp folder)


# ------------------------------------------------------------------ helpers
@pytest.fixture
def app(tmp_path, monkeypatch):
    """A fresh app at the 'Question 1' screen, logging to a temporary folder."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(feedback, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(feedback, "EVENTS_CSV", str(tmp_path / "events.csv"))
    monkeypatch.setattr(feedback, "FEEDBACK_CSV", str(tmp_path / "feedback.csv"))
    monkeypatch.delenv("XLEARN_TEST_AI_DELAY", raising=False)
    monkeypatch.delenv("XLEARN_TEST_AI_FAIL", raising=False)

    import streamlit as st
    st.cache_data.clear()                     # AI results are cached per image

    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180)
    at.run()
    click(at, "Quiz Mode")
    click(at, "Start quiz")
    assert "Question 1 of 5" in page_text(at)
    at.tmp_path = tmp_path
    return at


def click(at, label):
    buttons = [b for b in at.button if b.label == label]
    assert buttons, f"no button labelled {label!r}; buttons: {[b.label for b in at.button]}"
    buttons[0].click().run()
    assert not at.exception, at.exception


def page_text(at):
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += [w.value for w in at.warning] + [i.value for i in at.info]
    return "\n".join(str(p) for p in parts)


def answer(at, choice, confidence=None):
    radio = [r for r in at.radio if r.label == "Is there a fracture in this X-ray?"][0]
    radio.set_value(choice).run()
    if confidence is not None:
        at.select_slider[0].set_value(confidence).run()


def answers_logged(at):
    path = at.tmp_path / "events.csv"
    if not path.exists():
        return []
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["event"] == "quiz_answer"]
    return [json.loads(r["detail"]) for r in rows]


# ------------------------------------------------------------------ tests
def test_submit_opens_review_and_logs_once(app):
    answer(app, "Fractured", confidence=4)
    click(app, "Check answer")

    assert app.session_state.quiz_phase == "review"
    text = page_text(app)
    assert "Correct answer:" in text
    assert "AI's opinion" in text

    logged = answers_logged(app)
    assert len(logged) == 1
    assert logged[0]["answered"] is True and logged[0]["confidence"] == 4
    assert "ai_correct" in logged[0] and "ai_error" not in logged[0]

    # extra reruns on the review screen must not log or score the answer again
    app.run()
    app.run()
    assert len(answers_logged(app)) == 1
    assert len(app.session_state.history) == 1


def test_response_time_excludes_ai_processing(app, monkeypatch):
    monkeypatch.setenv("XLEARN_TEST_AI_DELAY", "4")
    answer(app, "Normal", confidence=2)
    time.sleep(1.0)                                   # the student "thinks" ~1 s

    started = time.time()
    click(app, "Check answer")
    took = time.time() - started

    logged = answers_logged(app)[0]
    assert took >= 4, "the simulated AI delay should have happened"
    assert logged["seconds"] < 3.5, f"logged {logged['seconds']} s, AI time leaked into it"


def test_timeout_ends_question(app):
    limit = 30                                         # EASY
    app.session_state.question_start_time = time.time() - (limit + 1)
    app.run()
    assert not app.exception, app.exception

    assert app.session_state.quiz_phase == "review"
    assert "Time's up" in page_text(app)
    logged = answers_logged(app)
    assert len(logged) == 1
    assert logged[0]["answered"] is False
    assert logged[0]["seconds"] == limit
    assert app.session_state.history[-1]["answer"] == "Time ran out"


def test_ai_failure_keeps_answer_and_retry_works(app, monkeypatch):
    monkeypatch.setenv("XLEARN_TEST_AI_FAIL", "1")    # first AI call fails
    answer(app, "Fractured", confidence=5)
    score_before = app.session_state.score
    click(app, "Check answer")

    # answer kept and logged, quiz not stuck
    assert app.session_state.quiz_phase == "review"
    assert app.session_state.answer_submitted is True
    assert "couldn't analyse" in page_text(app)
    logged = answers_logged(app)
    assert len(logged) == 1 and "ai_error" in logged[0]
    assert logged[0]["confidence"] == 5
    assert app.session_state.score == score_before + (1 if logged[0]["correct"] else 0)

    # retry succeeds and shows the AI's opinion; nothing is logged twice
    click(app, "Try the AI again")
    assert "AI's opinion" in page_text(app)
    assert len(answers_logged(app)) == 1


def test_ai_failure_student_can_continue(app, monkeypatch):
    monkeypatch.setenv("XLEARN_TEST_AI_FAIL", "99")   # AI keeps failing
    answer(app, "Not sure")
    click(app, "Check answer")
    assert "couldn't analyse" in page_text(app)

    click(app, "Next question")
    assert "Question 2 of 5" in page_text(app)
    assert app.session_state.quiz_phase == "question"
    assert app.session_state.answer_submitted is False
