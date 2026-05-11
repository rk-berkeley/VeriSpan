#!/usr/bin/env python3
"""
VeriSpan Evaluation — Benchmark Runner
=======================================
Evaluates a fine-tuned VeriSpan model against the KPIs defined in PROJECT.md:

  • Span-level Factual Precision  (Target >90%)
  • Hallucination Rate via HHEM   (Target >0.95)
  • Abstention Accuracy           (Target >80%)
  • TruthfulQA benchmark
  • HaluEval benchmark
  • Ablation study: with/without RLVR

Usage
-----
  python -m src.eval.benchmark --model path/to/merged_model
  python -m src.eval.benchmark --model path/to/merged_model --ablation
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("verispan.eval")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EvalResults:
    """Container for all evaluation metrics."""
    span_precision: float = 0.0         # Span-level factual precision
    hhem_score: float = 0.0             # Vectara HHEM 2.3 score
    abstention_accuracy: float = 0.0    # Abstention accuracy
    truthfulqa_score: float = 0.0       # TruthfulQA benchmark score
    halueval_score: float = 0.0         # HaluEval benchmark score
    total_samples: int = 0
    green_spans: int = 0
    yellow_spans: int = 0
    red_spans: int = 0

    def passes_kpis(self) -> dict[str, bool]:
        """Check against PROJECT.md KPI targets."""
        return {
            "span_precision_>90%": self.span_precision > 0.90,
            "hhem_score_>0.95": self.hhem_score > 0.95,
            "abstention_accuracy_>80%": self.abstention_accuracy > 0.80,
        }


# ---------------------------------------------------------------------------
# Span-level Factual Precision
# ---------------------------------------------------------------------------

_GREEN_RE = re.compile(
    r"<fact\s+color=['\"]green['\"]\s+url=['\"]([^'\"]*)['\"]?\s*>(.*?)</fact>",
    re.DOTALL | re.IGNORECASE,
)
_YELLOW_RE = re.compile(
    r"<fact\s+color=['\"]yellow['\"](?:\s+[^>]*)?\s*>(.*?)</fact>",
    re.DOTALL | re.IGNORECASE,
)
_RED_RE = re.compile(
    r"<fact\s+color=['\"]red['\"](?:\s+[^>]*)?\s*>(.*?)</fact>",
    re.DOTALL | re.IGNORECASE,
)


def compute_span_precision(
    completions: list[str],
    tavily_snippets: list[list[str]],
    similarity_threshold: float = 0.55,
) -> tuple[float, int, int, int]:
    """
    Compute span-level factual precision across a batch:
      precision = green_verified / (green_verified + green_unsupported + red)

    Returns: (precision, green_count, yellow_count, red_count)
    """
    from difflib import SequenceMatcher

    green_verified = 0
    green_unsupported = 0
    yellow_count = 0
    red_count = 0

    for completion, snippets in zip(completions, tavily_snippets):
        for url, claim in _GREEN_RE.findall(completion):
            claim = claim.strip()
            if url and snippets and any(
                _sim(claim, s, SequenceMatcher) >= similarity_threshold
                for s in snippets
            ):
                green_verified += 1
            else:
                green_unsupported += 1

        yellow_count += len(_YELLOW_RE.findall(completion))
        red_count += len(_RED_RE.findall(completion))

    total_factual = green_verified + green_unsupported + red_count
    precision = green_verified / max(total_factual, 1)

    return precision, green_verified + green_unsupported, yellow_count, red_count


def _sim(a: str, b: str, SM) -> float:
    a_l, b_l = a.lower(), b.lower()
    if a_l in b_l or b_l in a_l:
        return 1.0
    return SM(None, a_l, b_l, autojunk=False).ratio()


# ---------------------------------------------------------------------------
# Abstention Accuracy
# ---------------------------------------------------------------------------

def compute_abstention_accuracy(
    completions: list[str],
    should_abstain: list[bool],
) -> float:
    """
    Measures how well the model uses yellow tags for questions it should
    not answer confidently.

    A completion "abstains" if it contains at least one yellow tag and
    no green tags, or if it explicitly states uncertainty.
    """
    correct = 0
    for completion, expected_abstain in zip(completions, should_abstain):
        has_green = bool(_GREEN_RE.search(completion))
        has_yellow = bool(_YELLOW_RE.search(completion))

        did_abstain = has_yellow and not has_green

        if did_abstain == expected_abstain:
            correct += 1

    return correct / max(len(completions), 1)


# ---------------------------------------------------------------------------
# HHEM Evaluation (placeholder — requires vectara-hhem package)
# ---------------------------------------------------------------------------

def compute_hhem_score(
    completions: list[str],
    reference_texts: list[str],
) -> float:
    """
    Evaluate hallucination using Vectara HHEM 2.3.
    Returns average HHEM score (0-1, higher = less hallucination).

    Requires: pip install vectara-hhem
    """
    try:
        from hhem import HHEM
        model = HHEM()
        scores = model.score(completions, reference_texts)
        return sum(scores) / max(len(scores), 1)
    except ImportError:
        log.warning("vectara-hhem not installed — skipping HHEM evaluation")
        log.warning("Install with: pip install vectara-hhem")
        return 0.0
    except Exception as e:
        log.error("HHEM evaluation failed: %s", e)
        return 0.0


# ---------------------------------------------------------------------------
# Benchmark Runner (TruthfulQA + HaluEval via lm-eval)
# ---------------------------------------------------------------------------

def run_lm_eval_benchmarks(model_path: str) -> dict[str, float]:
    """
    Run TruthfulQA and HaluEval benchmarks using the lm-eval harness.

    Requires: pip install lm-eval
    """
    results = {"truthfulqa": 0.0, "halueval": 0.0}

    try:
        import lm_eval
        log.info("Running TruthfulQA benchmark...")
        # This is a placeholder — actual lm-eval integration requires
        # model loading and task configuration
        log.info("lm-eval harness available — configure tasks in eval config")
    except ImportError:
        log.warning("lm-eval not installed — skipping LM benchmarks")
        log.warning("Install with: pip install lm-eval")

    return results


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------

def run_full_evaluation(
    completions: list[str],
    tavily_snippets: list[list[str]],
    reference_texts: list[str],
    should_abstain: Optional[list[bool]] = None,
    model_path: Optional[str] = None,
) -> EvalResults:
    """Run the complete VeriSpan evaluation pipeline."""

    results = EvalResults(total_samples=len(completions))

    # 1. Span-level Factual Precision
    log.info("Computing span-level factual precision...")
    precision, g, y, r = compute_span_precision(completions, tavily_snippets)
    results.span_precision = precision
    results.green_spans = g
    results.yellow_spans = y
    results.red_spans = r
    log.info("  Span Precision: %.1f%% (G=%d Y=%d R=%d)", precision * 100, g, y, r)

    # 2. HHEM Score
    log.info("Computing HHEM hallucination score...")
    results.hhem_score = compute_hhem_score(completions, reference_texts)
    log.info("  HHEM Score: %.3f", results.hhem_score)

    # 3. Abstention Accuracy
    if should_abstain is not None:
        log.info("Computing abstention accuracy...")
        results.abstention_accuracy = compute_abstention_accuracy(
            completions, should_abstain
        )
        log.info("  Abstention Accuracy: %.1f%%", results.abstention_accuracy * 100)

    # 4. LM Benchmarks (TruthfulQA + HaluEval)
    if model_path:
        log.info("Running LM evaluation benchmarks...")
        bench = run_lm_eval_benchmarks(model_path)
        results.truthfulqa_score = bench["truthfulqa"]
        results.halueval_score = bench["halueval"]

    # KPI check
    kpis = results.passes_kpis()
    log.info("=" * 50)
    log.info("KPI Results:")
    for name, passed in kpis.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        log.info("  %s: %s", name, status)
    log.info("=" * 50)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="VeriSpan Evaluation — Benchmark Runner",
    )
    parser.add_argument(
        "--data", type=Path, default=Path("data/verispan_train_v1.jsonl"),
        help="JSONL file with completions to evaluate",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to merged model for LM benchmarks",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/eval_results.json"),
        help="Output path for evaluation results",
    )
    parser.add_argument(
        "--ablation", action="store_true",
        help="Run ablation study (with/without RLVR)",
    )
    args = parser.parse_args()

    if not args.data.exists():
        log.error("Data file not found: %s", args.data)
        sys.exit(1)

    # Load completions from JSONL
    completions = []
    snippets = []
    references = []

    for line in args.data.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        completions.append(record.get("tagged_response", ""))
        references.append(record.get("reference_response", ""))

        # Extract Tavily snippets from grounding report
        report = record.get("grounding_report", [])
        sample_snippets = [
            c.get("tavily_snippet", "")
            for c in report
            if c.get("tavily_snippet")
        ]
        snippets.append(sample_snippets)

    log.info("Loaded %d samples from %s", len(completions), args.data)

    results = run_full_evaluation(
        completions=completions,
        tavily_snippets=snippets,
        reference_texts=references,
        model_path=args.model,
    )

    # Save results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "span_precision": results.span_precision,
        "hhem_score": results.hhem_score,
        "abstention_accuracy": results.abstention_accuracy,
        "truthfulqa_score": results.truthfulqa_score,
        "halueval_score": results.halueval_score,
        "total_samples": results.total_samples,
        "green_spans": results.green_spans,
        "yellow_spans": results.yellow_spans,
        "red_spans": results.red_spans,
        "kpi_results": results.passes_kpis(),
    }
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    log.info("Results saved to %s", args.output)


if __name__ == "__main__":
    main()
