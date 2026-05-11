#!/usr/bin/env python3
"""
VeriSpan Seed Downloader
========================
Streams the Open-Orca dataset from HuggingFace, filters for fact-seeking
questions, and saves exactly 2,000 records to data/seeds.jsonl.

Usage
-----
  python -m src.synthesis.download_seeds          # default: 2000 seeds
  python -m src.synthesis.download_seeds --count 500
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("verispan.seeds")

# ---------------------------------------------------------------------------
# Fact-seeking heuristics
# ---------------------------------------------------------------------------

_FACT_PATTERNS = re.compile(
    r"\b(what|who|when|where|why|how|which|explain|describe|define|"
    r"is it true|does|did|was|were|can you tell|summarize|outline)\b",
    re.IGNORECASE,
)

_CODE_SIGNALS = re.compile(
    r"(```|def\s+\w+\(|import\s+\w+|class\s+\w+|SELECT\s+|CREATE\s+TABLE|"
    r"function\s+\w+\(|console\.log|System\.out|#include\s*<)",
    re.IGNORECASE,
)

_MATH_HEAVY = re.compile(
    r"(solve\s+for|calculate\s+the|find\s+the\s+value|"
    r"\\frac|\\int|\\sum|\\sqrt|\d+\s*[\+\-\*\/\^]\s*\d+\s*=)",
    re.IGNORECASE,
)


def is_fact_seeking(question: str) -> bool:
    """Return True if the question is a fact-seeking natural-language query."""
    if not question or len(question) < 15:
        return False
    if _CODE_SIGNALS.search(question):
        return False
    if _MATH_HEAVY.search(question):
        return False
    if _FACT_PATTERNS.search(question):
        return True
    return False


# ---------------------------------------------------------------------------
# Main downloader
# ---------------------------------------------------------------------------

def download_seeds(count: int, output_path: Path) -> int:
    """Download and filter Open-Orca seeds. Returns number written."""
    try:
        from datasets import load_dataset
    except ImportError:
        log.error("Install the 'datasets' package: pip install datasets")
        sys.exit(1)

    log.info("Streaming Open-Orca/OpenOrca from HuggingFace…")
    ds = load_dataset(
        "Open-Orca/OpenOrca",
        split="train",
        streaming=True,
    )

    # Shuffle with a fixed seed for reproducibility
    ds = ds.shuffle(seed=42, buffer_size=10_000)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with output_path.open("w", encoding="utf-8") as fh:
        for row in ds:
            if written >= count:
                break

            question = (row.get("question") or "").strip()
            if not is_fact_seeking(question):
                continue

            record = {
                "id": f"orca_{written:05d}",
                "system_prompt": (row.get("system_prompt") or "").strip(),
                "question": question,
                "reference_response": (row.get("response") or "").strip(),
            }

            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

            if written % 200 == 0:
                log.info("Progress: %d / %d seeds collected", written, count)

    log.info("Done. %d seeds written to %s", written, output_path)
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download fact-seeking seeds from Open-Orca",
    )
    parser.add_argument("--count", type=int, default=2000, help="Number of seeds")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/seeds.jsonl"),
        help="Output JSONL path",
    )
    args = parser.parse_args()
    download_seeds(args.count, args.output)


if __name__ == "__main__":
    main()
