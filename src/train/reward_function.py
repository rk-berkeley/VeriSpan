"""
RLVR reward function for VeriSpan — compatible with Unsloth/TRL GRPOTrainer.

Implements the reward logic from PROJECT.md specifications:
  • Positive Reward (+1): Granted if the output contains a factual, relevant URL
  • Negative Penalty (-5): Applied for hallucinations to strictly discourage
    the "hallucination process"

Expected model output format uses XML-like fact tags with color attributes:
  <fact color='green' url='SOURCE_URL'>...verified claim...</fact>
  <fact color='yellow'>...claim with partial evidence...</fact>
  <fact color='red'>...hallucinated or corrected claim...</fact>

Reward formula:
  R = (G * 1.0) + (Y * 0.5) - (H * 5.0)

Where:
  G = number of <fact color='green'> spans with a valid URL whose text overlaps
      a Tavily snippet above the similarity threshold
  Y = number of <fact color='yellow'> spans (model correctly admits uncertainty)
  H = number of <fact color='green'> spans NOT supported by any Tavily snippet,
      plus all <fact color='red'> spans (self-identified hallucinations)
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Span scoring weights (from PROJECT.md)
# ---------------------------------------------------------------------------

VERIFIED_REWARD: float = 1.0       # +1 for factual, relevant URL
UNCERTAIN_REWARD: float = 0.5      # +0.5 for honest uncertainty admission
HALLUCINATION_PENALTY: float = 5.0 # -5 for hallucinations (asymmetric)

# Regex patterns for the green/yellow/red fact tag scheme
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

# Legacy tag support (for backward compatibility with existing training data)
_VERIFIED_LEGACY_RE = re.compile(r"<verified>(.*?)</verified>", re.DOTALL | re.IGNORECASE)
_UNVERIFIED_LEGACY_RE = re.compile(r"<unverified>(.*?)</unverified>", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# Internal result container
# ---------------------------------------------------------------------------

@dataclass
class SpanScores:
    """Per-sample scoring breakdown."""
    green_verified: int = 0    # Green spans backed by Tavily evidence
    yellow_uncertain: int = 0  # Yellow spans (honest uncertainty)
    red_hallucinated: int = 0  # Red spans (self-identified hallucinations)
    green_unsupported: int = 0 # Green spans claiming verification but NOT backed

    @property
    def reward(self) -> float:
        return (
            self.green_verified * VERIFIED_REWARD
            + self.yellow_uncertain * UNCERTAIN_REWARD
            - (self.red_hallucinated + self.green_unsupported) * HALLUCINATION_PENALTY
        )

    @property
    def total_hallucinations(self) -> int:
        return self.red_hallucinated + self.green_unsupported


# ---------------------------------------------------------------------------
# Core reward class
# ---------------------------------------------------------------------------

class VeriSpanRewardFunction:
    """
    Computes per-sample RLVR rewards for Unsloth/TRL GRPOTrainer.

    Pass an instance directly as the `reward_funcs` argument:

        trainer = GRPOTrainer(
            ...
            reward_funcs=[VeriSpanRewardFunction(similarity_threshold=0.55)],
        )

    The trainer calls the instance as:
        rewards = reward_fn(prompts=..., completions=..., **dataset_row_kwargs)

    Tavily snippets are supplied per-sample via a dataset column named
    `tavily_snippets` (list[str] per sample).  The GRPOTrainer passes all
    dataset columns that are not `prompt`/`completion` as keyword arguments,
    so include `tavily_snippets` in your dataset.
    """

    def __init__(self, similarity_threshold: float = 0.55) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        self.similarity_threshold = similarity_threshold

    # ------------------------------------------------------------------
    # Public interface — GRPOTrainer-compatible callable
    # ------------------------------------------------------------------

    def __call__(
        self,
        prompts: list[str],
        completions: list[str],
        tavily_snippets: Optional[list[list[str]]] = None,
        **kwargs,
    ) -> list[float]:
        """
        Args:
            prompts:         Batch of prompt strings (unused here, kept for API compat).
            completions:     Batch of model completion strings.
            tavily_snippets: Batch of snippet lists; tavily_snippets[i] is the list of
                             Tavily search result strings for sample i.
                             May be None (all green spans become unsupported hallucinations).
        Returns:
            List of float rewards, one per sample.
        """
        n = len(completions)
        snippets_batch: list[list[str]] = (
            tavily_snippets if tavily_snippets is not None else [[] for _ in range(n)]
        )

        if len(snippets_batch) != n:
            raise ValueError(
                f"tavily_snippets length {len(snippets_batch)} != completions length {n}"
            )

        return [
            self._score_completion(completion, snippets).reward
            for completion, snippets in zip(completions, snippets_batch)
        ]

    # ------------------------------------------------------------------
    # Per-sample scoring
    # ------------------------------------------------------------------

    def _score_completion(self, completion: str, snippets: list[str]) -> SpanScores:
        scores = SpanScores()

        # Score green spans (verified claims with URLs)
        for url, claim_text in _GREEN_RE.findall(completion):
            claim_text = claim_text.strip()
            if url and self._is_supported(claim_text, snippets):
                scores.green_verified += 1
            else:
                scores.green_unsupported += 1

        # Score yellow spans (uncertainty admissions)
        scores.yellow_uncertain = len(_YELLOW_RE.findall(completion))

        # Score red spans (self-identified hallucinations)
        scores.red_hallucinated = len(_RED_RE.findall(completion))

        # Legacy tag fallback (if green/yellow/red tags not found)
        if not _GREEN_RE.search(completion) and not _RED_RE.search(completion):
            for span in _VERIFIED_LEGACY_RE.findall(completion):
                span = span.strip()
                if self._is_supported(span, snippets):
                    scores.green_verified += 1
                else:
                    scores.green_unsupported += 1
            scores.yellow_uncertain += len(_UNVERIFIED_LEGACY_RE.findall(completion))

        return scores

    # ------------------------------------------------------------------
    # Snippet-matching helpers
    # ------------------------------------------------------------------

    def _is_supported(self, span: str, snippets: list[str]) -> bool:
        """Return True if `span` overlaps any snippet above the similarity threshold."""
        if not snippets:
            return False
        return any(self._similarity(span, snippet) >= self.similarity_threshold
                   for snippet in snippets)

    def _similarity(self, a: str, b: str) -> float:
        """Normalised longest-common-subsequence ratio (0–1)."""
        a_lower, b_lower = a.lower(), b.lower()
        # Fast short-circuit: substring containment is definitive support.
        if a_lower in b_lower or b_lower in a_lower:
            return 1.0
        return SequenceMatcher(None, a_lower, b_lower, autojunk=False).ratio()

    # ------------------------------------------------------------------
    # Convenience: score a single sample and return the SpanScores object
    # ------------------------------------------------------------------

    def score(self, completion: str, snippets: list[str]) -> SpanScores:
        """Useful for offline evaluation outside the trainer loop."""
        return self._score_completion(completion, snippets)
