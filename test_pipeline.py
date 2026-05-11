"""Offline unit tests for VeriSpan — no API calls required.

Tests:
  - generate_data.py: JSON extraction, grounding text, serialization
  - reward_function.py: green/yellow/red tag scoring, RLVR reward logic
  - UI parser: fact tag rendering
"""
import os, sys, json

os.environ.update(DEEPSEEK_API_KEY="x", GEMINI_API_KEY="x", TAVILY_API_KEY="x")
sys.path.insert(0, ".")

from src.synthesis.generate_data import (
    ClaimRecord,
    PipelineRecord,
    _extract_json,
    _build_grounding_text,
    _serialise,
    CONFIDENCE_THRESHOLD,
)
from src.train.reward_function import (
    VeriSpanRewardFunction,
    SpanScores,
    VERIFIED_REWARD,
    UNCERTAIN_REWARD,
    HALLUCINATION_PENALTY,
)

# UI import is conditional — gradio may not be installed
try:
    from src.ui.app import parse_fact_xml
    _HAS_UI = True
except ImportError:
    _HAS_UI = False

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []


def check(name: str, condition: bool) -> None:
    tag = PASS if condition else FAIL
    print(f"  {tag}  {name}")
    results.append(condition)


# ══════════════════════════════════════════════════════════════════════════
# SYNTHESIS TESTS
# ══════════════════════════════════════════════════════════════════════════
print("\n-- Synthesis Pipeline " + "-" * 38)

# ── 1. _extract_json: plain JSON array ────────────────────────────────────
check("_extract_json plain array", _extract_json('["a", "b"]') == ["a", "b"])

# ── 2. _extract_json: markdown-fenced ─────────────────────────────────────
fenced = "```json\n[\"claim one\", \"claim two\"]\n```"
check("_extract_json fenced array", _extract_json(fenced) == ["claim one", "claim two"])

# ── 3. _extract_json: no fence ─────────────────────────────────────────────
fenced2 = "```\n{\"verdict\": \"SUPPORTS\"}\n```"
check("_extract_json fenced object", _extract_json(fenced2)["verdict"] == "SUPPORTS")

# ── 4. _extract_json: plain object ────────────────────────────────────────
obj = '{"verdict": "CONTRADICTS", "corrected_text": "Fixed."}'
parsed = _extract_json(obj)
check("_extract_json object verdict", parsed["verdict"] == "CONTRADICTS")
check("_extract_json object corrected_text", parsed["corrected_text"] == "Fixed.")

# ── 5. Grounding report text ──────────────────────────────────────────────
records = [
    ClaimRecord(
        "Paris is the capital of France.", 0.92,
        "https://en.wikipedia.org/wiki/Paris",
        "Paris is the capital and largest city of France.",
        "verified",
    ),
    ClaimRecord(
        "The Eiffel Tower is 500 m tall.", 0.88,
        "https://en.wikipedia.org/wiki/Eiffel_Tower",
        "The tower stands 330 m tall.",
        "corrected", "The Eiffel Tower is 330 m tall.",
    ),
    ClaimRecord("Dragons exist.", 0.0, None, None, "unverified"),
]
report = _build_grounding_text(records)
check("report contains [VERIFIED]",   "[VERIFIED]"   in report)
check("report contains [CORRECTED]",  "[CORRECTED]"  in report)
check("report contains [UNVERIFIED]", "[UNVERIFIED]" in report)
check("report contains correction",   "Correction:"  in report)
check("report contains source URL",   "wikipedia.org/wiki/Paris" in report)
print("\nGrounding report text:\n" + report)

# ── 6. JSONL serialise / roundtrip ────────────────────────────────────────
pr = PipelineRecord(
    id="test_001",
    question="Tell me about Paris.",
    system_prompt="You are a helpful assistant.",
    reference_response="Paris is the capital of France.",
    reasoning_trace="Step 1: Paris is the capital...",
    grounding_report=records,
    tagged_response="<fact color='green' url='https://en.wikipedia.org/wiki/Paris'>Paris is the capital of France.</fact>",
    processed_at="2026-04-26T00:00:00Z",
)
d = _serialise(pr)
line = json.dumps(d, ensure_ascii=False)
rt = json.loads(line)

check("roundtrip question",          rt["question"] == "Tell me about Paris.")
check("roundtrip reasoning_trace",   "Paris" in rt["reasoning_trace"])
check("roundtrip grounding length",  len(rt["grounding_report"]) == 3)
check("None fields stripped",        "tavily_url" not in rt["grounding_report"][2])
check("tagged_response present",     "color='green'" in rt["tagged_response"])
print("\nSample JSONL line (first 260 chars):\n" + line[:260] + "...")

# ── 7. Confidence threshold value ─────────────────────────────────────────
check("CONFIDENCE_THRESHOLD == 0.7", CONFIDENCE_THRESHOLD == 0.7)


# ══════════════════════════════════════════════════════════════════════════
# REWARD FUNCTION TESTS (PROJECT.md: +1 verified, -5 hallucination)
# ══════════════════════════════════════════════════════════════════════════
print("\n-- Reward Function (RLVR) " + "-" * 33)

rf = VeriSpanRewardFunction(similarity_threshold=0.55)

# ── 8. Reward weights match PROJECT.md ────────────────────────────────────
check("VERIFIED_REWARD == 1.0",       VERIFIED_REWARD == 1.0)
check("HALLUCINATION_PENALTY == 5.0", HALLUCINATION_PENALTY == 5.0)
check("UNCERTAIN_REWARD == 0.5",      UNCERTAIN_REWARD == 0.5)

# -- 9. Green span with matching snippet -> verified (+1) -----------------
completion_green = "<fact color='green' url='https://example.com'>Paris is the capital of France</fact>"
snippets_match = ["Paris is the capital and most populous city of France."]
scores_g = rf.score(completion_green, snippets_match)
check("green+snippet -> verified=1",    scores_g.green_verified == 1)
check("green+snippet -> reward=+1.0",   scores_g.reward == 1.0)

# -- 10. Green span without snippet -> hallucination (-5) -----------------
scores_no_snip = rf.score(completion_green, [])
check("green no snippet -> unsupported=1", scores_no_snip.green_unsupported == 1)
check("green no snippet -> reward=-5.0",   scores_no_snip.reward == -5.0)

# -- 11. Yellow span -> uncertainty (+0.5) ---------------------------------
completion_yellow = "<fact color='yellow'>This claim has partial evidence</fact>"
scores_y = rf.score(completion_yellow, [])
check("yellow -> uncertain=1",  scores_y.yellow_uncertain == 1)
check("yellow -> reward=+0.5",  scores_y.reward == 0.5)

# -- 12. Red span -> hallucination (-5) ------------------------------------
completion_red = "<fact color='red'>This is a hallucinated claim</fact>"
scores_r = rf.score(completion_red, [])
check("red -> hallucinated=1",  scores_r.red_hallucinated == 1)
check("red -> reward=-5.0",     scores_r.reward == -5.0)

# -- 13. Mixed completion - realistic scenario -----------------------------
completion_mixed = (
    "<fact color='green' url='https://example.com'>Verified fact A</fact> "
    "<fact color='yellow'>Uncertain claim B</fact> "
    "<fact color='red'>Hallucinated claim C</fact>"
)
scores_mixed = rf.score(completion_mixed, ["Verified fact A is well established"])
expected_reward = 1.0 + 0.5 - 5.0  # = -3.5
check("mixed -> reward=-3.5", abs(scores_mixed.reward - expected_reward) < 0.001)

# ── 14. Batch mode (GRPOTrainer compatible) ──────────────────────────────
batch_rewards = rf(
    prompts=["q1", "q2"],
    completions=[completion_green, completion_yellow],
    tavily_snippets=[snippets_match, []],
)
check("batch returns 2 rewards", len(batch_rewards) == 2)
check("batch[0] == +1.0",       batch_rewards[0] == 1.0)
check("batch[1] == +0.5",       batch_rewards[1] == 0.5)


# ══════════════════════════════════════════════════════════════════════════
# UI PARSER TESTS (green/yellow/red rendering)
# ══════════════════════════════════════════════════════════════════════════

if _HAS_UI:
    print("\n-- UI Parser " + "-" * 46)

    # ── 15. Green pill rendering ──────────────────────────────────────────────
    green_input = "<fact color='green' url='https://example.com'>Test claim</fact>"
    green_html = parse_fact_xml(green_input)
    check("green -> vs-green class",  "vs-green" in green_html)
    check("green -> tooltip URL",     "example.com" in green_html)
    check("green -> checkmark icon",  "\u2713" in green_html)

    # ── 16. Yellow pill rendering ─────────────────────────────────────────────
    yellow_input = "<fact color='yellow'>Uncertain claim</fact>"
    yellow_html = parse_fact_xml(yellow_input)
    check("yellow -> vs-yellow class", "vs-yellow" in yellow_html)
    check("yellow -> ? icon",          "?" in yellow_html)

    # ── 17. Red flagged rendering ─────────────────────────────────────────────
    red_input = "<fact color='red'>Bad claim</fact>"
    red_html = parse_fact_xml(red_input)
    check("red -> vs-flagged class",    "vs-flagged" in red_html)
    check("red -> strikethrough",       "flagged-strike" in red_html)
    check("red -> hallucination label", "hallucination" in red_html.lower())
else:
    print("\n-- UI Parser (SKIPPED -- gradio not installed) " + "-" * 12)


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
total = len(results)
passed = sum(results)
print(f"\n{'='*50}")
print(f"  {passed}/{total} tests passed")
if passed < total:
    print("  SOME TESTS FAILED")
    sys.exit(1)
else:
    print("  All tests passed.")
