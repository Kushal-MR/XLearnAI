import streamlit as st
from tensorflow.keras.models import load_model
import hashlib
from pathlib import Path
from PIL import Image
import random
import os
import time
import math

from gradcam import assess_views, overlay_heatmap, fracture_probability
from localization import WEIGHTS as locator_path, locate
from xray_images import pixels
from feedback import log_event, feedback_form, admin_panel

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="X-LEARN AI",
    page_icon="X",
    layout="centered"
)

# =========================================
# MODEL LOAD (cached so it runs only once)
# =========================================

@st.cache_resource
def load_fracture_model(path, modified_ns):
    return load_model(path, compile=False)

# Model is active
checkpoint = Path(__file__).with_name("fracture_grouped.keras")
model = load_fracture_model(checkpoint, checkpoint.stat().st_mtime_ns)

# =========================================
# DIFFICULTY SETTINGS
# =========================================

DIFFICULTY_SETTINGS = {
    "EASY":   {"total_questions": 5, "timer": 30},
    "MEDIUM": {"total_questions": 5, "timer": 20},
    "HARD":   {"total_questions": 5, "timer": 10},
}

DATASET_PATHS = {
    "fractured":     "dataset/test/fractured",
    "not_fractured": "dataset/test/not_fractured",
}

CLASS_MAP = {"Fractured": "fractured", "Normal": "not_fractured"}
LABELS    = {"fractured": "Fractured", "not_fractured": "Normal"}

HEATMAP_NOTE = (
    "Educational use only, not for diagnosis. The heatmap shows where the AI "
    "looked, not a verified fracture location."
)

# =========================================
# SESSION STATE INITIALISATION
# =========================================

DEFAULTS = {
    "page":                "home",
    "score":               0,
    "question_number":     1,
    "quiz_started":        False,
    "quiz_finished":       False,
    "current_image":       None,        # Path string or None
    "actual_class":        None,        # "fractured" | "not_fractured"
    "question_start_time": None,        # float (time.time())
    "answer_submitted":    False,       # Blocks duplicate submits
    "difficulty":          "EASY",      # Persisted across reruns
    "used_images":         [],          # Avoid repeating images
    "quiz_phase":          "question",  # "question" | "review"
    "review":              None,        # What the review screen shows
    "history":             [],          # One entry per answered question
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# =========================================
# HELPERS
# =========================================

def pick_random_image(used: list) -> tuple[str, str, str]:
    """Return (image_path, actual_class, filename) avoiding recently used images."""
    actual_class = random.choice(["fractured", "not_fractured"])
    folder = DATASET_PATHS[actual_class]

    try:
        all_images = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
    except FileNotFoundError:
        st.error(f"Dataset folder not found: {folder}")
        st.stop()

    if not all_images:
        st.error(f"No images found in: {folder}")
        st.stop()

    available = [img for img in all_images if img not in used]
    if not available:
        available = all_images

    chosen = random.choice(available)
    return os.path.join(folder, chosen), actual_class, chosen


def load_next_question():
    """Populate session state with a new random question."""
    path, cls, name = pick_random_image(st.session_state.used_images)
    st.session_state.current_image       = path
    st.session_state.actual_class        = cls
    st.session_state.question_start_time = time.time()
    st.session_state.answer_submitted    = False
    st.session_state.quiz_phase          = "question"
    st.session_state.review              = None

    st.session_state.used_images.append(name)
    if len(st.session_state.used_images) > 10:
        st.session_state.used_images.pop(0)


def reset_quiz():
    """Reset all quiz-related state without touching page."""
    st.session_state.score            = 0
    st.session_state.question_number  = 1
    st.session_state.quiz_started     = False
    st.session_state.quiz_finished    = False
    st.session_state.current_image    = None
    st.session_state.actual_class     = None
    st.session_state.question_start_time = None
    st.session_state.answer_submitted = False
    st.session_state.used_images      = []
    st.session_state.quiz_phase       = "question"
    st.session_state.review           = None
    st.session_state.history          = []


def get_remaining_time(timer_seconds: int) -> float:
    """Return seconds remaining for the current question."""
    if st.session_state.question_start_time is None:
        return timer_seconds
    elapsed = time.time() - st.session_state.question_start_time
    return max(0.0, timer_seconds - elapsed)


def record_answer(user_answer, confidence, seconds, review=None, ai_error=None):
    """Log one answered question. user_answer is "Fractured", "Normal", "Not sure", or None
    on timeout; seconds is the student's response time, measured when they submitted
    (it never includes AI processing). Returns True if the answer is correct."""
    correct = user_answer in CLASS_MAP and CLASS_MAP[user_answer] == st.session_state.actual_class

    detail = dict(
        difficulty=st.session_state.difficulty,
        question=st.session_state.question_number,
        answered=user_answer is not None,
        not_sure=user_answer == "Not sure",
        confidence=confidence,
        correct=correct,
        seconds=seconds,
    )
    if review is not None:
        ai = ai_says_fracture(review)
        truth = st.session_state.actual_class == "fractured"
        detail["ai_correct"] = None if ai is None else ai == truth
        if user_answer in CLASS_MAP and ai is not None:
            detail["ai_agreed"] = (CLASS_MAP[user_answer] == "fractured") == ai
    if ai_error:
        detail["ai_error"] = ai_error
    log_event("quiz_answer", **detail)
    return correct


# =========================================
# QUIZ: TIMER, AI REVIEW AND FEEDBACK SCREEN
# =========================================

ANSWER_OPTIONS = ["Fractured", "Normal", "Not sure"]
CONFIDENCE_LABELS = {1: "1 · Guessing", 2: "2", 3: "3 · Fairly sure", 4: "4", 5: "5 · Certain"}

LOOK_FOR = {
    "fractured": (
        "**What to look for:** follow the outer edge of each bone. A fracture shows up as a "
        "break or step in that edge, a dark line running across the bone, or a bone that is "
        "bent or out of line. Small bones near the wrist and ankle hide fractures easily, so "
        "check them one by one."
    ),
    "not_fractured": (
        "**Why it's normal:** the outer edge of every bone is smooth and unbroken, there is no "
        "dark line crossing a bone, and the joints line up. Growth plates in young patients "
        "and overlapping bones can look like breaks; compare both sides of the joint."
    ),
}


def get_locator():
    """Fracture-outline model (cached). None if the checkpoint is missing."""
    if not locator_path.exists():
        return None
    return load_fracture_model(locator_path, locator_path.stat().st_mtime_ns)


@st.cache_data(show_spinner=False, max_entries=64)
def ai_review(image_path, model_version):
    """Everything the review screen shows about one quiz X-ray. Cached per image."""
    delay = float(os.environ.get("XLEARN_TEST_AI_DELAY", "0") or 0)   # test hook, see run_ai
    if delay:
        time.sleep(delay)
    img = Image.open(image_path).convert("RGB")
    prob, cam, result, score_range = assess_views(model, img)
    locator = get_locator()
    return {
        "p_fracture": fracture_probability(prob),
        "result": result,
        "range": score_range,
        "heat": overlay_heatmap(img, cam, 0.8),
        "outline": locate(locator, img) if locator is not None else None,
    }


def run_ai(image_path):
    """ai_review() that never raises. Returns (review, None) or (None, short error text).

    Test hooks (environment variables, unset in normal use):
      XLEARN_TEST_AI_DELAY=8   add an 8-second delay whenever the AI actually runs
      XLEARN_TEST_AI_FAIL=2    make the first 2 AI calls of this session fail
    """
    try:
        fails = int(os.environ.get("XLEARN_TEST_AI_FAIL", "0") or 0)
        if fails:
            done = st.session_state.get("_test_ai_failures", 0)
            if done < fails:
                st.session_state._test_ai_failures = done + 1
                raise RuntimeError("simulated AI failure (XLEARN_TEST_AI_FAIL)")
        return ai_review(image_path, checkpoint.stat().st_mtime_ns), None
    except Exception as e:                      # model, file or memory problem
        return None, f"{type(e).__name__}: {e}"[:200]


def ai_says_fracture(review):
    if review["result"].startswith("Fracture suspected"):
        return True
    if review["result"].startswith("No fracture"):
        return False
    return None   # inconclusive


def finish_question(user_answer, confidence, seconds):
    """End the current question. user_answer None means time ran out.

    The answer is scored and saved BEFORE the AI runs, so a slow or failing AI can
    never lose the answer or leave the quiz stuck; the review screen offers a retry."""
    if st.session_state.answer_submitted:
        return
    correct = user_answer in CLASS_MAP and CLASS_MAP[user_answer] == st.session_state.actual_class
    if correct:
        st.session_state.score += 1
    st.session_state.review = {
        "image": st.session_state.current_image,
        "actual": st.session_state.actual_class,
        "answer": user_answer,
        "confidence": confidence,
        "correct": correct,
        "seconds": seconds,
        "ai_error": None,
    }
    st.session_state.history.append({
        "answer": user_answer or "Time ran out",
        "confidence": confidence,
        "correct": correct,
    })
    st.session_state.answer_submitted = True
    st.session_state.quiz_phase = "review"

    with st.spinner("Checking the X-ray with the AI..."):
        review, error = run_ai(st.session_state.current_image)
    st.session_state.review["ai_error"] = error
    record_answer(user_answer, confidence, seconds, review=review, ai_error=error)


def next_question(total_questions):
    if st.session_state.question_number < total_questions:
        st.session_state.question_number += 1
        load_next_question()
    else:
        st.session_state.quiz_finished = True
        log_event("quiz_complete", difficulty=st.session_state.difficulty,
                  score=st.session_state.score, total=total_questions)


def timer_display(timer_seconds):
    """Countdown drawn by the browser itself, so it ticks smoothly every second no matter
    how busy the server is. The deadline is fixed per question, so the box isn't reset
    when the page refreshes (for example when an answer is picked)."""
    deadline_ms = int((st.session_state.question_start_time + timer_seconds) * 1000)
    st.components.v1.html(f"""
    <div id="t" style="background:#17181a;padding:10px 0;border-radius:20px;text-align:center;
         font-family:-apple-system,Segoe UI,sans-serif;
         box-shadow:inset 5px 5px 10px #0f0f11,inset -5px -5px 10px #1f2123;">
      <div style="font-size:10px;color:#a3a5aa;letter-spacing:1px">TIME</div>
      <div id="v" style="font-size:26px;font-weight:600;line-height:1.1;font-variant-numeric:tabular-nums;color:#c49d6c">{timer_seconds}</div>
    </div>
    <script>
      const end = {deadline_ms}, v = document.getElementById("v");
      function tick() {{
        const left = Math.max(0, Math.ceil((end - Date.now()) / 1000));
        v.textContent = left;
        v.style.color = left > 5 ? "#c49d6c" : "#e0605a";
        if (left > 0) setTimeout(tick, 200);
      }}
      tick();
    </script>""", height=78)


@st.fragment(run_every=1)
def timeout_watch(timer_seconds):
    """Runs on its own every second (without reloading the page) and ends the question
    when time is up. Renders nothing."""
    if st.session_state.quiz_phase != "question" or st.session_state.answer_submitted:
        return
    if get_remaining_time(timer_seconds) <= 0:
        finish_question(None, None, float(timer_seconds))
        st.rerun()                       # whole page: show the review


def show_review(total_questions):
    r = st.session_state.review
    review = None
    if not r["ai_error"]:
        review, r["ai_error"] = run_ai(r["image"])
    actual = LABELS[r["actual"]]

    if r["answer"] is None:
        verdict, cls = "Time's up", "verdict-miss"
    elif r["answer"] == "Not sure":
        verdict, cls = "You weren't sure, and that's fine", "verdict-unsure"
    elif r["correct"]:
        verdict, cls = "Correct", "verdict-right"
    else:
        verdict, cls = "Not quite", "verdict-miss"

    yours = r["answer"] or "no answer"
    if r["confidence"]:
        yours += f" (sure: {r['confidence']}/5)"
    st.markdown(
        f"<div class='verdict {cls}'><div class='verdict-title'>{verdict}</div>"
        f"<div>Correct answer: <b>{actual}</b> · Your answer: {yours}</div></div>",
        unsafe_allow_html=True,
    )

    if review is None:
        st.warning(
            "The AI couldn't analyse this X-ray, so its opinion and the highlighted areas "
            "aren't available. Your answer is saved. You can try the AI again or carry on."
        )
        st.caption(f"Details: {r['ai_error']}")
        if st.button("Try the AI again", key=f"retry_ai_{st.session_state.question_number}"):
            with st.spinner("Checking the X-ray with the AI..."):
                review, error = run_ai(r["image"])
            r["ai_error"] = error
            st.rerun()
    else:
        ai = ai_says_fracture(review)
        ai_text = {True: "Fracture suspected", False: "No fracture found",
                   None: "Inconclusive (its views disagreed)"}[ai]
        agrees = ai is not None and ai == (r["actual"] == "fractured")
        st.markdown(
            f"**AI's opinion:** {ai_text} · fracture score {review['p_fracture']:.0%}"
            + (" · matches the answer key" if agrees else " · differs from the answer key" if ai is not None else "")
        )

        choices = []
        if review["outline"] is not None:
            choices.append("Likely fracture area")
        choices += ["Where the AI looked", "Original"]
        show = st.radio("Show", choices, horizontal=True,
                        key=f"review_view_{st.session_state.question_number}")
        img = Image.open(r["image"]).convert("RGB")
        picture = {"Likely fracture area": review["outline"],
                   "Where the AI looked": review["heat"],
                   "Original": img}[show]
        st.image(picture, width=460)
        captions = {
            "Likely fracture area": "Orange outline: area a second AI model, trained on doctors' fracture outlines, marks as likely broken. It can be wrong.",
            "Where the AI looked": "Warm colours: parts of the X-ray that pushed the AI towards 'fracture'.",
            "Original": "The X-ray as shown in the question.",
        }
        st.caption(captions[show])
        if review["outline"] is None and r["actual"] == "fractured":
            st.caption("The outline model didn't mark an area on this one; it finds about 4 in 10 fractures.")

    st.info(LOOK_FOR[r["actual"]])

    last = st.session_state.question_number >= total_questions
    if st.button("See my results" if last else "Next question", use_container_width=True):
        next_question(total_questions)
        st.rerun()

# =========================================
# CUSTOM CSS - NEUMORPHIC DARK & GOLD
# =========================================

st.markdown("""
<style>

/* ---------- APP HIDE ELEMENTS ---------- */
header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

/* ---------- BASE APP ---------- */
.stApp {
    background-color: #17181a; /* Matte dark grey/black */
    color: #8c8c8e; /* Muted subtext */
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    border: 4px solid #c49d6c; /* Elegant 4-sided gold border */
    box-sizing: border-box;
}

hr {
    border-color: #212225;
}

/* ---------- TYPOGRAPHY ---------- */
.main-title {
    text-align: center;
    font-size: 56px;
    font-weight: 700; 
    color: #c49d6c !important; 
    margin-top: 80px; /* Pushed down since the logo is removed */
    margin-bottom: 10px;
    letter-spacing: normal; 
    text-shadow: 2px 2px 4px rgba(0,0,0,0.4); 
}

.subtitle {
    text-align: center;
    font-size: 16px;
    color: #7b7d82;
    margin-bottom: 50px;
    font-weight: 300;
    letter-spacing: 1px;
}

/* ---------- BUTTONS (NEUMORPHIC) ---------- */
.stButton > button {
    height: 60px;
    font-size: 14px;
    font-weight: 500;
    border-radius: 30px !important; /* Soft pill shape */
    border: none !important;
    background-color: #17181a !important;
    color: #c49d6c !important;
    letter-spacing: 1.5px;
    transition: all 0.2s ease-in-out;
    /* Soft outset shadow for raised effect */
    box-shadow: 6px 6px 14px #0f0f11, -6px -6px 14px #1f2123 !important;
}

.stButton > button:hover, .stButton > button:active {
    /* Soft inset shadow for pressed effect */
    box-shadow: inset 6px 6px 14px #0f0f11, inset -6px -6px 14px #1f2123 !important;
    color: #dfb683 !important; /* Slightly brighter gold */
    transform: scale(0.98);
}

/* ---------- FEATURE CARDS (HOME PAGE) ---------- */
.feature-wrapper {
    display: flex;
    justify-content: space-between;
    gap: 20px;
    margin-top: 60px;
    margin-bottom: 40px;
}

.feature-card {
    background: #17181a;
    border-radius: 20px;
    padding: 30px 20px;
    text-align: center;
    flex: 1;
    /* Outset shadow matching the theme */
    box-shadow: 6px 6px 14px #0f0f11, -6px -6px 14px #1f2123;
    transition: transform 0.3s ease;
}

.feature-card:hover {
    transform: translateY(-5px);
}

.feature-icon {
    font-size: 24px;
    font-weight: 700;
    color: #c49d6c;
    margin-bottom: 15px;
    opacity: 0.9;
    letter-spacing: 2px;
}

.feature-title {
    font-size: 16px;
    font-weight: 500;
    color: #c49d6c; /* Gold */
    margin-bottom: 12px;
    letter-spacing: 1px;
}

.feature-text {
    font-size: 13px;
    color: #7b7d82;
    line-height: 1.6;
}

/* ---------- QUIZ SPECIFIC ---------- */
.quiz-heading {
    font-size: 32px;
    font-weight: 600;
    color: #c49d6c;
    letter-spacing: 1px;
}

.score-badge {
    display: inline-block;
    background: #17181a;
    color: #c49d6c;
    border-radius: 20px;
    padding: 8px 18px;
    font-size: 13px;
    font-weight: 500;
    letter-spacing: 1px;
    margin-bottom: 24px;
    /* Inset to look like a screen display */
    box-shadow: inset 4px 4px 8px #0f0f11, inset -4px -4px 8px #1f2123;
}

/* ---------- CARDS ---------- */
.final-card {
    background: #17181a;
    border-radius: 30px;
    padding: 50px;
    text-align: center;
    margin-top: 30px;
    margin-bottom: 40px;
    /* Outset card shadow */
    box-shadow: 8px 8px 20px #0f0f11, -8px -8px 20px #1f2123;
}

.final-score-number {
    font-size: 80px;
    font-weight: 500;
    color: #c49d6c;
    line-height: 1;
}

.final-score-label {
    font-size: 14px;
    color: #7b7d82;
    margin-top: 15px;
    letter-spacing: 1px;
}

.final-grade {
    font-size: 22px;
    font-weight: 500;
    color: #c49d6c;
    margin-top: 25px;
    letter-spacing: 1px;
}

/* ---------- IMAGE & INPUTS ---------- */
img {
    border-radius: 20px;
    /* Subtle framing */
    padding: 8px;
    background: #17181a;
    box-shadow: 5px 5px 12px #0f0f11, -5px -5px 12px #1f2123;
}

div[role="radiogroup"] {
    padding: 20px;
    background: #17181a;
    border-radius: 20px;
    margin-top: 10px;
    /* Inset well for radio buttons */
    box-shadow: inset 5px 5px 10px #0f0f11, inset -5px -5px 10px #1f2123;
}

/* Override radio text colors */
.stRadio > label {
    color: #7b7d82 !important;
    font-weight: 400;
}

/* ---------- READABLE TEXT ON THE DARK THEME ---------- */
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li, div[role="radiogroup"] label p {
    color: #d9d6d0 !important;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stImageCaption"] { color: #a3a5aa !important; }
.stApp h3, .stApp h4 { color: #e6e3dd !important; }

.subtitle { color: #b3b4b8 !important; }
.feature-text { color: #a3a5aa !important; }
.disclaimer {
    text-align: center; font-size: 13px; color: #a3a5aa; margin-top: -30px; margin-bottom: 30px;
}
.steps { display: flex; gap: 12px; margin-bottom: 30px; }
.step { flex: 1; background: #1c1d20; border-radius: 14px; padding: 14px 12px; font-size: 13px; color: #c9c7c2; line-height: 1.45; }
.step b { color: #c49d6c; display: block; margin-bottom: 4px; }
@media (max-width: 700px) { .steps, .feature-wrapper { flex-direction: column; } }

/* ---------- QUIZ: TIMER, VERDICT, HELP ---------- */
.question-title { color: #d9d6d0 !important; font-weight: 400; }
.timer-box {
    background: #17181a; padding: 10px 0; border-radius: 20px; text-align: center;
    box-shadow: inset 5px 5px 10px #0f0f11, inset -5px -5px 10px #1f2123;
}
.timer-label { font-size: 10px; color: #a3a5aa; letter-spacing: 1px; }
.timer-value { font-size: 26px; font-weight: 600; line-height: 1.1; font-variant-numeric: tabular-nums; }
.verdict { border-radius: 16px; padding: 14px 18px; margin: 4px 0 16px; color: #e6e3dd; }
.verdict-title { font-size: 22px; font-weight: 600; margin-bottom: 2px; }
.verdict-right  { background: #1e3325; border-left: 5px solid #5fbf7a; }
.verdict-miss   { background: #3a2222; border-left: 5px solid #e0605a; }
.verdict-unsure { background: #33301e; border-left: 5px solid #d8b24a; }
.how-it-works { background: #1c1d20; border-radius: 14px; padding: 14px 16px; color: #c9c7c2; font-size: 14px; line-height: 1.6; }
.how-it-works b { color: #c49d6c; }
</style>
""", unsafe_allow_html=True)


# =========================================
# HOME PAGE
# =========================================

if st.session_state.page == "home":

    st.markdown('<div class="main-title">X-Learn AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Learn to read fracture X-rays, with an AI that shows its reasoning.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="disclaimer">A learning tool for medical students and junior doctors. Not for diagnosis.</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Doubt Solver", use_container_width=True):
            st.session_state.page = "doubt_solver"
            log_event("page_view", page="doubt_solver")
            st.rerun()

    with col2:
        if st.button("Quiz Mode", use_container_width=True):
            st.session_state.page = "quiz_mode"
            log_event("page_view", page="quiz_mode")
            st.rerun()

    if st.button("Give Feedback", use_container_width=True):
        st.session_state.page = "feedback"
        log_event("page_view", page="feedback")
        st.rerun()

    # --- FEATURE SECTION ---
    st.markdown("""
    <div class="feature-wrapper">
        <div class="feature-card">
            <div class="feature-icon"></div>
            <div class="feature-title">Doubt Solver</div>
            <div class="feature-text">Upload an X-ray you're unsure about. See the AI's opinion, where it looked, and the likely fracture area.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon"></div>
            <div class="feature-title">Honest about doubt</div>
            <div class="feature-text">The AI checks six rotated and flipped copies of each X-ray and says "inconclusive" when they disagree.</div>
        </div>
        <div class="feature-card">
            <div class="feature-icon"></div>
            <div class="feature-title">Learn from every answer</div>
            <div class="feature-text">Timed quizzes on real X-rays. After each answer, see the right answer, the fracture area and what to look for.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# =========================================
# FEEDBACK PAGE
# =========================================

elif st.session_state.page == "feedback":

    st.markdown("<h2 class='quiz-heading'>Feedback</h2>", unsafe_allow_html=True)
    st.write("")

    if st.button("Return"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown("---")
    feedback_form()

# =========================================
# DOUBT SOLVER
# =========================================

elif st.session_state.page == "doubt_solver":

    st.markdown("<h2 class='quiz-heading'>Doubt Solver</h2>", unsafe_allow_html=True)
    st.write("")

    if st.button("Return"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown("---")
    st.write("Upload an X-ray you want a second opinion on. The AI shows its answer and where it looked.")

    uploaded_file = st.file_uploader(
        "X-ray image (JPG or PNG)", type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        img = Image.open(uploaded_file).convert("RGB")

        # One forward/backward pass gives both the prediction and the heat map.
        # Cached per upload so the slider/toggle don't re-run the model.
        upload_key = ("six-views", checkpoint.stat().st_mtime_ns, hashlib.sha256(uploaded_file.getbuffer()).digest())
        if st.session_state.get("ds_key") != upload_key:
            prob, cam, result, score_range = assess_views(model, img)
            st.session_state.ds_result = result
            st.session_state.ds_range = score_range
            st.session_state.ds_key  = upload_key
            st.session_state.ds_prob = prob
            st.session_state.ds_cam  = cam
            log_event(
                "upload_prediction",
                p_fracture=round(fracture_probability(prob), 3),
                label=result,
            )
        prob = st.session_state.ds_prob
        cam  = st.session_state.ds_cam

        view = st.radio("Show", ["Original", "Likely fracture area (experimental)", "Where the AI looked"], horizontal=True)
        if view == "Original":
            st.image(img, caption="Original upload", use_container_width=True)
        elif view == "Where the AI looked":
            strength = st.slider("Heatmap intensity", 0.3, 1.0, 0.8, 0.05)
            c1, c2 = st.columns(2)
            c1.image(img, caption="Original", use_container_width=True)
            c2.image(overlay_heatmap(img, cam, strength), caption="Warm colours pushed the AI towards 'fracture'", use_container_width=True)
        elif locator_path.exists():
            locator_version = locator_path.stat().st_mtime_ns
            locator = load_fracture_model(locator_path, locator_version)
            loc_key = (upload_key, locator_version)
            if st.session_state.get("loc_key") != loc_key:
                st.session_state.loc_overlay = locate(locator, img)
                st.session_state.loc_key = loc_key
            overlay = st.session_state.loc_overlay
            if overlay is None:
                st.image(img, caption="Original", use_container_width=True)
                st.info("No region met the localization threshold. A fracture can still be present.")
            else:
                c1, c2 = st.columns(2)
                c1.image(img, caption="Original", use_container_width=True)
                c2.image(overlay, caption="Orange outline: likely fracture area", use_container_width=True)
            st.caption("An independent model trained on expert fracture outlines generates this overlay. It can miss breaks or mark healthy areas.")
        else:
            st.image(img, caption="Original", use_container_width=True)
            st.info("The localization checkpoint is unavailable.")

        st.markdown("---")

        st.subheader(st.session_state.ds_result)
        low, high = st.session_state.ds_range
        st.write(f"Fracture score: **{fracture_probability(prob):.0%}** · across 6 rotated and flipped copies: {low:.0%}–{high:.0%}")
        st.caption("If the copies disagree (some above 50%, some below), the result is shown as inconclusive.")
        if view == "Where the AI looked":
            st.caption(HEATMAP_NOTE)
        else:
            st.caption("Learning tool, not for diagnosis. The score comes from the whole-image model.")
        if st.checkbox("Show what the AI actually sees (labels removed, 128 × 128)"):
            st.image(pixels(img)[:, :, 0], caption="128 × 128 grayscale image used for prediction", width=256)

    st.markdown("---")
    with st.expander("Share feedback"):
        feedback_form()

# =========================================
# QUIZ MODE
# =========================================

elif st.session_state.page == "quiz_mode":

    # ---- Top bar ----
    col_back, col_title = st.columns([1, 4])

    with col_back:
        if st.button("Return"):
            reset_quiz()
            st.session_state.page = "home"
            st.rerun()

    with col_title:
        st.markdown(
            "<h1 class='quiz-heading' style='margin-top:-5px;'>Quiz Mode</h1>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ---- Set-up screen (quiz not running) ----
    if not st.session_state.quiz_started:

        difficulty = st.selectbox(
            "Difficulty",
            list(DIFFICULTY_SETTINGS.keys()),
            index=list(DIFFICULTY_SETTINGS.keys()).index(
                st.session_state.difficulty
            ),
            format_func=str.title,
        )
        st.session_state.difficulty = difficulty

        settings        = DIFFICULTY_SETTINGS[difficulty]
        total_questions = settings["total_questions"]
        timer_seconds   = settings["timer"]

        st.write(f"**{total_questions} questions** · **{timer_seconds} seconds** each")
        st.markdown(
            "<div class='how-it-works'>"
            "<b>How it works</b><br>"
            "1. Look at the X-ray and decide: fractured, normal, or not sure.<br>"
            "2. Say how sure you are.<br>"
            "3. After each answer you see the correct answer, where the AI looked, "
            "the likely fracture area and what to look for next time."
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Start quiz", use_container_width=True):
            reset_quiz()
            st.session_state.quiz_started  = True
            st.session_state.difficulty    = difficulty
            log_event("quiz_start", difficulty=difficulty)
            load_next_question()
            st.rerun()

    # ---- Quiz running ----
    elif st.session_state.quiz_started and not st.session_state.quiz_finished:

        settings        = DIFFICULTY_SETTINGS[st.session_state.difficulty]
        total_questions = settings["total_questions"]
        timer_seconds   = settings["timer"]

        st.markdown(
            f'<div class="score-badge">Score: {st.session_state.score} / {total_questions}</div>',
            unsafe_allow_html=True,
        )

        # ================= QUESTION =================
        if st.session_state.quiz_phase == "question":

            col_q, col_timer = st.columns([5, 2])
            with col_q:
                st.markdown(
                    f"<h3 class='question-title'>Question {st.session_state.question_number} of {total_questions}</h3>",
                    unsafe_allow_html=True,
                )
            with col_timer:
                timer_display(timer_seconds)
            timeout_watch(timer_seconds)

            try:
                quiz_img = Image.open(st.session_state.current_image).convert("RGB")
            except (FileNotFoundError, OSError) as e:
                st.error(f"Could not open this X-ray: {e}")
                load_next_question()
                st.rerun()

            st.image(quiz_img, width=380)

            user_answer = st.radio(
                "Is there a fracture in this X-ray?",
                ANSWER_OPTIONS,
                index=None,
                horizontal=True,
                key=f"answer_q{st.session_state.question_number}",
            )
            confidence = None
            if user_answer in ("Fractured", "Normal"):
                confidence = st.select_slider(
                    "How sure are you?",
                    options=[1, 2, 3, 4, 5],
                    value=3,
                    format_func=lambda v: CONFIDENCE_LABELS[v],
                    key=f"conf_q{st.session_state.question_number}",
                )

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button(
                "Check answer",
                use_container_width=True,
                disabled=user_answer is None or st.session_state.answer_submitted,
            ):
                seconds = round(time.time() - st.session_state.question_start_time, 1)
                finish_question(user_answer, confidence, seconds)
                st.rerun()

        # ================= REVIEW =================
        else:
            show_review(total_questions)

    # ---- Quiz finished ----
    elif st.session_state.quiz_finished:

        settings        = DIFFICULTY_SETTINGS[st.session_state.difficulty]
        total_questions = settings["total_questions"]
        score           = st.session_state.score
        pct             = score / total_questions if total_questions else 0

        if pct == 1.0:
            grade = "Excellent"
        elif pct >= 0.6:
            grade = "Good"
        elif pct >= 0.4:
            grade = "Getting there"
        else:
            grade = "Keep practising"

        st.markdown(
            f"""
            <div class="final-card">
                <div class="final-score-number">{score}</div>
                <div class="final-score-label">correct out of {total_questions}</div>
                <div class="final-grade">{grade}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        history = st.session_state.history
        sure = [h for h in history if h["confidence"] and h["confidence"] >= 4]
        unsure = [h for h in history if h["answer"] == "Not sure"]
        lines = []
        if sure:
            right = sum(h["correct"] for h in sure)
            lines.append(f"When you felt sure (4–5), you were right **{right} of {len(sure)}** times.")
        if unsure:
            lines.append(f"You chose **Not sure** {len(unsure)} time(s). Those cases are good ones to revise.")
        missed = [h for h in history if not h["correct"] and h["answer"] != "Not sure"]
        if missed:
            lines.append(f"You got **{len(missed)}** wrong. The 'What to look for' tips on those questions are worth a second read.")
        if lines:
            st.markdown("#### Your round in numbers")
            for line in lines:
                st.markdown(f"- {line}")

        st.markdown("---")
        feedback_form()
        st.markdown("---")

        col_restart, col_home = st.columns(2)

        with col_restart:
            if st.button("Play again", use_container_width=True):
                reset_quiz()
                st.rerun()

        with col_home:
            if st.button("Back to home", use_container_width=True):
                reset_quiz()
                st.session_state.page = "home"
                st.rerun()

# Team-only analytics: open the app with ?admin=1 (needs ADMIN_PASSWORD in secrets)
admin_panel()
