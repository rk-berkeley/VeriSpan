#!/usr/bin/env python3
"""
VeriSpan Synthesis Pipeline — Teacher-Student-Verifier Loop (Data Factory)
==========================================================================
Stage 1 - Teacher   : deepseek-reasoner (R1) → chain-of-thought reasoning trace
Stage 2 - Verifier  : gemini-2.0-flash       → atomic claim extraction + Tavily grounding
Stage 3 - Critic    : deepseek-chat           → green/yellow/red XML-tagged response

Features:
  • Loads JSONL seeds from data/seeds.jsonl
  • 4 parallel workers (configurable)
  • Resumable — skips already-processed IDs on restart
  • Research Log artifact every 50 samples (Thinker trace ↔ Tavily snippets)
  • Error logging to logs/swarm_errors.log
  • 500-sample milestone notification
  • Output to data/verispan_train_v1.jsonl

Usage
-----
  python -m src.synthesis.generate_data
  python -m src.synthesis.generate_data --seeds data/seeds.jsonl --workers 4
  python -m src.synthesis.generate_data --dry-run 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import openai
from dotenv import load_dotenv
from openai import AsyncOpenAI
from tavily import AsyncTavilyClient

# ───────────────────────────────────────────────────────────────────────────
# Logging — dual handler: console + file
# ───────────────────────────────────────────────────────────────────────────

_LOG_FMT = "%(asctime)s [%(levelname)s] %(name)s – %(message)s"
_LOG_DATE = "%H:%M:%S"

logging.basicConfig(level=logging.INFO, format=_LOG_FMT, datefmt=_LOG_DATE)
log = logging.getLogger("verispan.swarm")

# Error-only file handler (created in main after args are parsed)
_error_handler: logging.FileHandler | None = None


def _setup_error_log(log_path: Path) -> None:
    global _error_handler
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _error_handler = logging.FileHandler(log_path, encoding="utf-8")
    _error_handler.setLevel(logging.WARNING)
    _error_handler.setFormatter(logging.Formatter(_LOG_FMT, datefmt=_LOG_DATE))
    logging.getLogger().addHandler(_error_handler)
    log.info("Error log → %s", log_path)


# ───────────────────────────────────────────────────────────────────────────
# Environment
# ───────────────────────────────────────────────────────────────────────────

load_dotenv()

def _env(key: str) -> str:
    val = os.environ.get(key, "").strip()
    if not val or val.startswith("your_"):
        log.error("Missing or placeholder env var: %s — set it in .env", key)
        sys.exit(1)
    return val


# ───────────────────────────────────────────────────────────────────────────
# API clients
# ───────────────────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD: float = 0.7

def _deepseek_client() -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        api_key=_env("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    )

def _gemini_client() -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        api_key=_env("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

def _tavily_client() -> AsyncTavilyClient:
    return AsyncTavilyClient(api_key=_env("TAVILY_API_KEY"))


# ───────────────────────────────────────────────────────────────────────────
# Data structures
# ───────────────────────────────────────────────────────────────────────────

FactStatus = Literal["verified", "unverified", "corrected"]


@dataclass
class ClaimRecord:
    claim: str
    tavily_score: float
    tavily_url: str | None
    tavily_snippet: str | None
    status: FactStatus
    corrected_text: str | None = None


@dataclass
class SeedRecord:
    id: str
    system_prompt: str
    question: str
    reference_response: str


@dataclass
class PipelineRecord:
    id: str
    question: str
    system_prompt: str
    reference_response: str
    reasoning_trace: str
    grounding_report: list[ClaimRecord]
    tagged_response: str
    processed_at: str


# ───────────────────────────────────────────────────────────────────────────
# Retry / backoff
# ───────────────────────────────────────────────────────────────────────────

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_RETRIES = 7
_BASE_DELAY = 1.5


async def _retrying(coro_fn, *args, label: str = "call", **kwargs) -> Any:
    """Exponential backoff wrapper for async callables."""
    for attempt in range(_MAX_RETRIES):
        try:
            return await coro_fn(*args, **kwargs)
        except openai.RateLimitError:
            if attempt == _MAX_RETRIES - 1:
                raise
            delay = _BASE_DELAY * (2 ** attempt) * (0.5 + random.random() * 0.5)
            log.warning("%s rate-limited (attempt %d) – sleeping %.1fs", label, attempt + 1, delay)
            await asyncio.sleep(delay)
        except openai.APIStatusError as exc:
            if exc.status_code not in _RETRYABLE_STATUS:
                raise
            if attempt == _MAX_RETRIES - 1:
                raise
            delay = _BASE_DELAY * (2 ** attempt) * (0.5 + random.random() * 0.5)
            log.warning("%s HTTP %d (attempt %d) – sleeping %.1fs", label, exc.status_code, attempt + 1, delay)
            await asyncio.sleep(delay)
        except Exception as exc:
            msg = str(exc).lower()
            if any(tok in msg for tok in ("429", "rate limit", "too many requests")):
                if attempt == _MAX_RETRIES - 1:
                    raise
                delay = _BASE_DELAY * (2 ** attempt) * (0.5 + random.random() * 0.5)
                log.warning("%s rate-limit (attempt %d) – sleeping %.1fs", label, attempt + 1, delay)
                await asyncio.sleep(delay)
            else:
                raise
    raise RuntimeError(f"{label}: exhausted {_MAX_RETRIES} retries")


# ───────────────────────────────────────────────────────────────────────────
# JSON extraction (LLMs sometimes wrap in markdown fences)
# ───────────────────────────────────────────────────────────────────────────

def _extract_json(text: str) -> Any:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if fenced:
        text = fenced.group(1)
    return json.loads(text)


# ───────────────────────────────────────────────────────────────────────────
# Stage 1 – Thinker (deepseek-reasoner)
# ───────────────────────────────────────────────────────────────────────────

_THINKER_SYSTEM = (
    "You are a careful, methodical reasoner. "
    "Think step-by-step before giving your final answer. "
    "Your reasoning should be detailed and consider multiple angles."
)


async def stage1_thinker(
    prompt: str,
    client: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
) -> tuple[str, str]:
    """Return (reasoning_trace, final_answer) from deepseek-reasoner."""
    log.info("  Stage 1 | thinker start | q=%.55s…", prompt)

    async def _call():
        async with sem:
            return await client.chat.completions.create(
                model="deepseek-reasoner",
                messages=[
                    {"role": "system", "content": _THINKER_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.6,
            )

    response = await _retrying(_call, label="stage1/deepseek-reasoner")

    choice = response.choices[0]
    reasoning = getattr(choice.message, "reasoning_content", None) or ""
    final_answer = choice.message.content or ""

    tokens = response.usage.total_tokens if response.usage else 0
    log.info("  Stage 1 | thinker done  | tokens=%d", tokens)
    return reasoning.strip(), final_answer.strip()


# ───────────────────────────────────────────────────────────────────────────
# Stage 2 – Verifier (gemini-2.0-flash + DuckDuckGo)
# ───────────────────────────────────────────────────────────────────────────

_EXTRACTOR_SYSTEM = """\
You are a precise fact-extraction assistant.
Given a chain-of-thought reasoning passage, extract every atomic, independently
verifiable factual claim (ignore hedged statements, opinions, or procedural steps).

Return ONLY a JSON array of strings — no prose, no markdown fences.
Example: ["The Eiffel Tower is 330 m tall.", "Paris is the capital of France."]
"""

_GROUNDER_SYSTEM = """\
You are a meticulous grounding judge.
You will receive a factual claim and a search snippet.
Decide whether the snippet:
  - SUPPORTS   the claim
  - CONTRADICTS the claim (provide a corrected text)
  - IRRELEVANT

Return ONLY a JSON object:
{
  "verdict": "SUPPORTS" | "CONTRADICTS" | "IRRELEVANT",
  "corrected_text": "<corrected sentence if verdict is CONTRADICTS, else null>"
}
"""


async def _extract_claims(
    reasoning: str,
    client: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
) -> list[str]:
    async def _call():
        async with sem:
            return await client.chat.completions.create(
                model="gemini-2.5-flash",
                messages=[
                    {"role": "system", "content": _EXTRACTOR_SYSTEM},
                    {"role": "user", "content": reasoning},
                ],
                temperature=0.0,
            )

    response = await _retrying(_call, label="stage2a/gemini-extract")
    raw = response.choices[0].message.content or "[]"
    try:
        claims = _extract_json(raw)
        if not isinstance(claims, list):
            raise ValueError("expected list")
        return [str(c) for c in claims if c]
    except (json.JSONDecodeError, ValueError):
        log.warning("  Stage 2a | claim extraction returned invalid JSON; falling back to empty")
        return []


async def _tavily_search(
    claim: str,
    tavily: AsyncTavilyClient,
    sem: asyncio.Semaphore,
) -> dict | None:
    async def _call():
        async with sem:
            return await tavily.search(
                query=claim,
                max_results=3,
                include_answer=False,
            )

    try:
        data = await _retrying(_call, label="stage2b/tavily")
    except Exception as e:
        err_str = str(e).lower()
        if "usage limit" in err_str or "forbidden" in err_str or "403" in err_str:
            log.error(f"🚨 TAVILY LIMIT EXHAUSTED: {e}")
            log.error("🚨 SHUTTING DOWN SYNTHESIS IMMEDIATELY TO PREVENT BAD DATA.")
            import os
            os._exit(1)
        log.exception("  Stage 2b | Tavily search failed for claim=%.55s", claim)
        return None

    results = (data or {}).get("results", [])
    if not results:
        return None
    return max(results, key=lambda r: r.get("score", 0.0))


async def _ground_claim(
    claim: str,
    search_result: dict | None,
    client: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
) -> ClaimRecord:
    if search_result is None:
        return ClaimRecord(
            claim=claim, tavily_score=0.0,
            tavily_url=None, tavily_snippet=None,
            status="unverified",
        )

    score: float = search_result.get("score", 0.0)
    url: str | None = search_result.get("url")
    snippet: str | None = (search_result.get("content") or "")[:500]

    if score < CONFIDENCE_THRESHOLD:
        return ClaimRecord(
            claim=claim, tavily_score=score,
            tavily_url=url, tavily_snippet=snippet,
            status="unverified",
        )

    user_msg = (
        f"Claim: {claim}\n\n"
        f"Search snippet (score={score:.3f}, url={url}):\n{snippet}"
    )

    async def _call():
        async with sem:
            return await client.chat.completions.create(
                model="gemini-2.5-flash",
                messages=[
                    {"role": "system", "content": _GROUNDER_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
            )

    try:
        response = await _retrying(_call, label="stage2c/gemini-ground")
        raw = response.choices[0].message.content or "{}"
        verdict_data = _extract_json(raw)
        verdict = verdict_data.get("verdict", "IRRELEVANT").upper()
        corrected = verdict_data.get("corrected_text")
    except Exception:
        log.warning("  Stage 2c | grounding failed for claim=%.55s; marking unverified", claim)
        verdict, corrected = "IRRELEVANT", None

    if verdict == "SUPPORTS":
        return ClaimRecord(claim=claim, tavily_score=score, tavily_url=url,
                           tavily_snippet=snippet, status="verified")
    elif verdict == "CONTRADICTS":
        return ClaimRecord(claim=claim, tavily_score=score, tavily_url=url,
                           tavily_snippet=snippet, status="corrected",
                           corrected_text=corrected)
    else:
        return ClaimRecord(claim=claim, tavily_score=score, tavily_url=url,
                           tavily_snippet=snippet, status="unverified")


async def stage2_verifier(
    reasoning: str,
    gemini: openai.AsyncOpenAI,
    tavily: AsyncTavilyClient,
    gem_sem: asyncio.Semaphore,
    tav_sem: asyncio.Semaphore,
) -> list[ClaimRecord]:
    log.info("  Stage 2 | verifier start")
    claims = await _extract_claims(reasoning, gemini, gem_sem)
    log.info("  Stage 2 | extracted %d claims", len(claims))

    search_results = await asyncio.gather(
        *[_tavily_search(c, tavily, tav_sem) for c in claims]
    )

    records = await asyncio.gather(
        *[_ground_claim(cl, sr, gemini, gem_sem)
          for cl, sr in zip(claims, search_results)]
    )

    v = sum(1 for r in records if r.status == "verified")
    u = sum(1 for r in records if r.status == "unverified")
    c = sum(1 for r in records if r.status == "corrected")
    log.info("  Stage 2 | done | verified=%d unverified=%d corrected=%d", v, u, c)
    return list(records)


# ───────────────────────────────────────────────────────────────────────────
# Stage 3 – Labeler (deepseek-chat)
# ───────────────────────────────────────────────────────────────────────────

_LABELER_SYSTEM = """\
You are a precise XML labeling assistant for a factual-grounding dataset.

You will receive:
1. The original user prompt.
2. A grounding report listing atomic claims and their verification status.

Your task: write a fluent, complete answer to the prompt that incorporates every
claim from the grounding report using EXACTLY these color-coded tags:

  <fact color='green' url='SOURCE_URL'>the verified claim text</fact>
  <fact color='yellow'>the claim text with partial evidence that cannot be fully verified</fact>
  <fact color='red'>the hallucinated or incorrect claim text</fact>

Color rules:
- GREEN: Use for VERIFIED claims. Must include the source url attribute.
- YELLOW: Use for UNVERIFIED claims. Logical guesses or statements with some
  evidence that cannot be fully confirmed. No url attribute needed.
- RED: Use for CORRECTED/CONTRADICTED claims. Hallucinations or errors.
  After the red tag, add a correction sentence explaining the truth.

Formatting rules:
- Every claim in the grounding report MUST appear inside a <fact> tag.
- Do not invent new claims outside the grounding report.
- The answer must read naturally — the <fact> tags wrap the relevant sentence or phrase.
- Output ONLY the tagged answer; no preamble, no explanation.
"""


def _build_grounding_text(records: list[ClaimRecord]) -> str:
    lines = []
    for i, r in enumerate(records, 1):
        line = f"{i}. [{r.status.upper()}] {r.claim}"
        if r.tavily_url:
            line += f" (source: {r.tavily_url})"
        if r.corrected_text:
            line += f"\n   -> Correction: {r.corrected_text}"
        lines.append(line)
    return "\n".join(lines)


async def stage3_labeler(
    prompt: str,
    grounding_report: list[ClaimRecord],
    client: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
) -> str:
    log.info("  Stage 3 | labeler start | claims=%d", len(grounding_report))

    report_text = _build_grounding_text(grounding_report)
    user_msg = (
        f"Original prompt:\n{prompt}\n\n"
        f"Grounding report:\n{report_text}\n\n"
        "Write the tagged answer now."
    )

    async def _call():
        async with sem:
            return await client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": _LABELER_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.3,
            )

    response = await _retrying(_call, label="stage3/deepseek-chat")
    tagged = response.choices[0].message.content or ""
    log.info("  Stage 3 | labeler done  | chars=%d", len(tagged))
    return tagged.strip()


# ───────────────────────────────────────────────────────────────────────────
# Research Log — HTML artifact every N samples
# ───────────────────────────────────────────────────────────────────────────

_LOG_CSS = """\
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0a0f1a;color:#e5e7eb;font-family:'Inter',system-ui,sans-serif;padding:20px}
h1{font-size:1.5rem;color:#fdb515;margin-bottom:6px}
.meta{font-size:.75rem;color:#6b7280;margin-bottom:24px}
.card{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);
      border-radius:10px;margin-bottom:18px;overflow:hidden}
.card-hdr{padding:12px 16px;border-bottom:1px solid rgba(255,255,255,.05);
           display:flex;justify-content:space-between;align-items:center}
.card-id{font-family:'JetBrains Mono',monospace;font-size:.8rem;color:#fdb515}
.card-q{font-size:.8rem;color:#9ca3af;max-width:70%}
.cols{display:grid;grid-template-columns:1fr 1fr 1fr;gap:0}
.col{padding:14px 16px;border-right:1px solid rgba(255,255,255,.04);font-size:.77rem;line-height:1.55}
.col:last-child{border-right:none}
.col-title{font-size:.62rem;font-weight:700;text-transform:uppercase;letter-spacing:.1em;
            color:#6b7280;margin-bottom:8px}
.thinker{color:#d1d5db}.tavily{color:#93c5fd}
.claim{margin-bottom:10px;padding:8px;background:rgba(255,255,255,.02);border-radius:6px}
.claim-text{font-style:italic;margin-bottom:4px}
.badge{display:inline-block;padding:1px 7px;border-radius:8px;font-size:.62rem;font-weight:700;
       letter-spacing:.05em;margin-right:5px}
.bg{background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.3);color:#34d399}
.by{background:rgba(245,158,11,.12);border:1px solid rgba(245,158,11,.3);color:#fcd34d}
.br{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.3);color:#f87171}
.snippet{font-size:.7rem;color:#6b7280;margin-top:4px}
.url{font-size:.65rem;color:#60a5fa}
.tagged{color:#d1d5db}
.tagged fact[color=green]{background:rgba(16,185,129,.13);border:1px solid rgba(16,185,129,.35);
  color:#34d399;padding:1px 6px;border-radius:8px}
.tagged fact[color=yellow]{background:rgba(245,158,11,.13);border:1px solid rgba(245,158,11,.35);
  color:#fcd34d;padding:1px 6px;border-radius:8px}
.tagged fact[color=red]{background:rgba(239,68,68,.09);border:1px solid rgba(239,68,68,.28);
  color:#fca5a5;padding:1px 6px;border-radius:4px;text-decoration:line-through}
.summary{margin-top:24px;padding:14px;background:rgba(253,181,21,.04);border:1px solid rgba(253,181,21,.15);
          border-radius:8px;font-size:.78rem;color:#9ca3af}
.summary b{color:#fdb515}
"""


def _generate_research_log(
    records: list[PipelineRecord],
    batch_num: int,
    output_dir: Path,
) -> Path:
    """Generate an HTML research log for a batch of records."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"research_log_batch_{batch_num:03d}.html"

    total_v = sum(1 for r in records for c in r.grounding_report if c.status == "verified")
    total_u = sum(1 for r in records for c in r.grounding_report if c.status == "unverified")
    total_c = sum(1 for r in records for c in r.grounding_report if c.status == "corrected")

    cards = []
    for rec in records:
        # Build claims column
        claims_html = ""
        for cr in rec.grounding_report:
            if cr.status == "verified":
                badge = '<span class="badge bg">✓ VERIFIED</span>'
            elif cr.status == "corrected":
                badge = '<span class="badge br">✗ CORRECTED</span>'
            else:
                badge = '<span class="badge by">? UNVERIFIED</span>'

            snip = ""
            if cr.tavily_snippet:
                snip = f'<div class="snippet">{_esc(cr.tavily_snippet[:200])}</div>'
            url = ""
            if cr.tavily_url:
                url = f'<div class="url">🔗 {_esc(cr.tavily_url)}</div>'
            corr = ""
            if cr.corrected_text:
                corr = f'<div class="snippet" style="color:#f87171">→ {_esc(cr.corrected_text)}</div>'

            claims_html += f"""<div class="claim">
  <div class="claim-text">{badge} "{_esc(cr.claim[:120])}"</div>
  <div>Score: {cr.tavily_score:.2f}</div>
  {snip}{url}{corr}
</div>"""

        cards.append(f"""<div class="card">
  <div class="card-hdr">
    <span class="card-id">{_esc(rec.id)}</span>
    <span class="card-q">{_esc(rec.question[:100])}</span>
  </div>
  <div class="cols">
    <div class="col">
      <div class="col-title">🧠 Thinker (DeepSeek-R1)</div>
      <div class="thinker">{_esc(rec.reasoning_trace[:1500])}{'…' if len(rec.reasoning_trace) > 1500 else ''}</div>
    </div>
    <div class="col">
      <div class="col-title">🔍 Verifier (Tavily + Gemini)</div>
      <div class="tavily">{claims_html}</div>
    </div>
    <div class="col">
      <div class="col-title">🏷️ Labeler (Tagged Output)</div>
      <div class="tagged">{rec.tagged_response}</div>
    </div>
  </div>
</div>""")

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>VeriSpan Research Log — Batch {batch_num}</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{_LOG_CSS}</style>
</head><body>
<h1>⬡ VeriSpan Research Log — Batch {batch_num}</h1>
<div class="meta">Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · {len(records)} samples</div>
<div class="summary">
  Batch stats: <b>{total_v}</b> verified · <b>{total_u}</b> unverified · <b>{total_c}</b> corrected
  — across <b>{sum(len(r.grounding_report) for r in records)}</b> total claims
</div>
<br>
{''.join(cards)}
</body></html>"""

    path.write_text(html, encoding="utf-8")
    log.info("📋 Research Log → %s", path)
    return path


def _esc(s: str) -> str:
    """Minimal HTML escape."""
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


# ───────────────────────────────────────────────────────────────────────────
# Single-prompt pipeline
# ───────────────────────────────────────────────────────────────────────────

async def run_single(
    seed: SeedRecord,
    deepseek: openai.AsyncOpenAI,
    gemini: openai.AsyncOpenAI,
    tavily: AsyncTavilyClient,
    ds_sem: asyncio.Semaphore,
    gem_sem: asyncio.Semaphore,
    tav_sem: asyncio.Semaphore,
    pipeline_sem: asyncio.Semaphore,
    error_log_path: Path,
) -> PipelineRecord | None:
    async with pipeline_sem:
        try:
            log.info("─── [%s] Processing ───", seed.id)

            reasoning, final_answer = await stage1_thinker(
                seed.question, deepseek, ds_sem
            )

            # Use reasoning if available, else final answer for claim extraction
            verification_text = reasoning if reasoning else final_answer

            grounding = await stage2_verifier(
                verification_text, gemini, tavily, gem_sem, tav_sem
            )

            tagged = await stage3_labeler(
                seed.question, grounding, deepseek, ds_sem
            )

            return PipelineRecord(
                id=seed.id,
                question=seed.question,
                system_prompt=seed.system_prompt,
                reference_response=seed.reference_response,
                reasoning_trace=reasoning or final_answer,
                grounding_report=grounding,
                tagged_response=tagged,
                processed_at=datetime.now(timezone.utc).isoformat(),
            )

        except Exception as exc:
            error_msg = (
                f"[{seed.id}] PIPELINE ERROR for question: {seed.question[:80]}\n"
                f"  Exception: {type(exc).__name__}: {exc}\n"
                f"  Traceback:\n{traceback.format_exc()}\n"
            )
            log.error(error_msg)

            # Also append to dedicated error log file
            try:
                with error_log_path.open("a", encoding="utf-8") as ef:
                    ef.write(f"[{datetime.now(timezone.utc).isoformat()}] {error_msg}\n")
            except Exception:
                pass

            return None


# ───────────────────────────────────────────────────────────────────────────
# Batch runner with checkpointing + research logs
# ───────────────────────────────────────────────────────────────────────────

def _load_seeds(path: Path) -> list[SeedRecord]:
    """Load seeds from JSONL file, skipping any malformed lines."""
    seeds = []
    with path.open(encoding="utf-8", errors="replace") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("Skipping malformed seed line %d: %s", lineno, exc)
                continue
            seeds.append(SeedRecord(
                id=d["id"],
                system_prompt=d.get("system_prompt", ""),
                question=d["question"],
                reference_response=d.get("reference_response", ""),
            ))
    return seeds


def _load_processed_ids(output_path: Path) -> set[str]:
    """Load IDs that have already been processed (for resumability)."""
    if not output_path.exists():
        return set()
    ids = set()
    for line in output_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ids.add(json.loads(line)["id"])
        except (json.JSONDecodeError, KeyError):
            pass
    return ids


def _serialise(record: PipelineRecord) -> dict:
    d = asdict(record)
    d["grounding_report"] = [
        {k: v for k, v in r.items() if v is not None}
        for r in d["grounding_report"]
    ]
    return d


async def run_pipeline(
    seeds: list[SeedRecord],
    output_path: Path,
    log_dir: Path,
    error_log_path: Path,
    concurrency: int = 4,
    log_interval: int = 50,
) -> int:
    """Run the full pipeline. Returns count of successful records."""
    deepseek = _deepseek_client()
    gemini = _gemini_client()
    tavily = _tavily_client()

    # Per-service semaphores — Gemini free tier: 15 RPM, so keep to 1 concurrent
    ds_sem = asyncio.Semaphore(2)   # DeepSeek: 2 concurrent
    gem_sem = asyncio.Semaphore(1)  # Gemini free: 1 at a time to avoid 429s
    tav_sem = asyncio.Semaphore(3)  # Tavily: 3 concurrent
    pipeline_sem = asyncio.Semaphore(concurrency)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Resume support
    done_ids = _load_processed_ids(output_path)
    if done_ids:
        log.info("♻  Resuming — %d already processed, skipping them", len(done_ids))

    remaining = [s for s in seeds if s.id not in done_ids]
    if not remaining:
        log.info("All seeds already processed!")
        return len(done_ids)

    log.info("▶ Starting pipeline: %d seeds, %d workers", len(remaining), concurrency)

    tasks = [
        asyncio.create_task(
            run_single(s, deepseek, gemini, tavily, ds_sem, gem_sem, tav_sem,
                       pipeline_sem, error_log_path)
        ) for s in remaining
    ]

    total_done = len(done_ids)
    batch_records: list[PipelineRecord] = []
    batch_num = (total_done // log_interval) + 1
    errors = 0
    t0 = time.time()
    milestone_500_notified = total_done >= 500

    with output_path.open("a", encoding="utf-8") as fh:
        for coro in asyncio.as_completed(tasks):
            record = await coro

            if record is None:
                errors += 1
                continue

            # Write to output JSONL (append mode)
            line = json.dumps(_serialise(record), ensure_ascii=False)
            fh.write(line + "\n")
            fh.flush()

            total_done += 1
            batch_records.append(record)

            elapsed = time.time() - t0
            rate = (total_done - len(done_ids)) / max(elapsed, 1)
            eta_s = (len(remaining) - (total_done - len(done_ids))) / max(rate, 0.001)
            eta_m = eta_s / 60

            log.info(
                "✓ [%s] %d/%d done (%.1f/min, ETA ~%.0fm) | errors=%d",
                record.id, total_done, len(seeds), rate * 60, eta_m, errors,
            )

            # ── Research Log every N samples ──────────────────────────
            if len(batch_records) >= log_interval:
                _generate_research_log(batch_records, batch_num, log_dir)
                batch_records = []
                batch_num += 1

            # ── 500-sample milestone ──────────────────────────────────
            if total_done >= 500 and not milestone_500_notified:
                milestone_500_notified = True
                log.info("=" * 60)
                log.info("🏁 MILESTONE: 500 samples reached!")
                log.info("   Output: %s", output_path)
                log.info("   Errors so far: %d", errors)
                log.info("   Rate: %.1f samples/min", rate * 60)
                log.info("   → Pausing for calibration check…")
                log.info("   → Review research logs in: %s", log_dir)
                log.info("=" * 60)
                # Print a clear terminal notification
                print("\n" + "=" * 60)
                print("=   500 SAMPLES REACHED - CALIBRATION CHECK              =")
                print(f"=  Output: {output_path}")
                print(f"=  Errors: {errors} | Rate: {rate * 60:.1f}/min")
                print(f"=  Logs:   {log_dir}")
                print("=" * 60 + "\n")

    # Write final partial batch
    if batch_records:
        _generate_research_log(batch_records, batch_num, log_dir)

    # Generate master index
    _generate_log_index(log_dir, total_done, errors)

    log.info("=" * 60)
    log.info("✅ Pipeline complete: %d successful / %d total / %d errors",
             total_done, len(seeds), errors)
    log.info("   Output: %s", output_path)
    log.info("   Research logs: %s", log_dir)
    log.info("=" * 60)

    return total_done


def _generate_log_index(log_dir: Path, total: int, errors: int) -> None:
    """Generate a master index.html linking all batch logs."""
    logs = sorted(log_dir.glob("research_log_batch_*.html"))
    if not logs:
        return

    links = "\n".join(
        f'<li><a href="{p.name}">{p.name}</a></li>' for p in logs
    )

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>VeriSpan Research Logs — Index</title>
<style>
body{{background:#0a0f1a;color:#e5e7eb;font-family:Inter,sans-serif;padding:30px}}
h1{{color:#fdb515;margin-bottom:8px}} a{{color:#60a5fa}}
.meta{{color:#6b7280;font-size:.8rem;margin-bottom:20px}}
li{{margin:6px 0;font-size:.85rem}}
</style></head><body>
<h1>⬡ VeriSpan Research Log Index</h1>
<div class="meta">Total: {total} processed · {errors} errors · {len(logs)} batches</div>
<ul>{links}</ul>
</body></html>"""

    (log_dir / "index.html").write_text(html, encoding="utf-8")


# ───────────────────────────────────────────────────────────────────────────
# CLI
# ───────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="VeriSpan Research Swarm — 3-stage synthesis pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--seeds",     type=Path, default=Path("data/seeds.jsonl"),
                   help="JSONL seed file")
    p.add_argument("--output",    type=Path, default=Path("data/verispan_train_v1.jsonl"),
                   help="Output JSONL path")
    p.add_argument("--log-dir",   type=Path, default=Path("data/research_logs"),
                   help="Directory for HTML research log artifacts")
    p.add_argument("--error-log", type=Path, default=Path("logs/swarm_errors.log"),
                   help="Error log file path")
    p.add_argument("--workers",   type=int, default=4,
                   help="Parallel workers (pipeline-level concurrency)")
    p.add_argument("--log-interval", type=int, default=50,
                   help="Generate a research log every N samples")
    p.add_argument("--dry-run",   type=int, default=0, metavar="N",
                   help="Process only the first N seeds (0 = all)")
    p.add_argument("--confidence-threshold", type=float, default=0.7,
                   help="Tavily score below which claims are auto-unverified")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    global CONFIDENCE_THRESHOLD
    CONFIDENCE_THRESHOLD = args.confidence_threshold

    _setup_error_log(args.error_log)

    if not args.seeds.exists():
        log.error("Seeds file not found: %s", args.seeds)
        log.error("Run first:  python -m src.synthesis.download_seeds")
        sys.exit(1)

    seeds = _load_seeds(args.seeds)
    if not seeds:
        log.error("No seeds in %s", args.seeds)
        sys.exit(1)

    if args.dry_run > 0:
        seeds = seeds[:args.dry_run]
        log.info("DRY RUN: limited to %d seeds", len(seeds))

    log.info("Loaded %d seeds from %s", len(seeds), args.seeds)

    asyncio.run(run_pipeline(
        seeds,
        output_path=args.output,
        log_dir=args.log_dir,
        error_log_path=args.error_log,
        concurrency=args.workers,
        log_interval=args.log_interval,
    ))


if __name__ == "__main__":
    main()
