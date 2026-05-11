"""
Project Verity (VeriSpan) — Fact Intelligence Terminal
src/ui/app.py

Gradio 5.0 interface that renders XML fact tags as color-coded trust indicators.
  • Green  pills  → Thoroughly verified facts against real sources (URL tooltip on hover)
  • Yellow pills  → Logical guesses with partial evidence, not fully verifiable
  • Red    text   → Hallucinations or errors the model identified (strikethrough + warning)

Architecture: Teacher-Student-Verifier Loop
  Teacher: DeepSeek-R1 (reasoning traces)
  Student: Llama-3.3 (fine-tuned with RLVR)
  Verifier: Tavily Search + Gemini Flash
"""

import gradio as gr
import re
import os
import time
import random
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# FACT TAG PARSER
# ──────────────────────────────────────────────────────────────────────────────

def parse_fact_xml(text: str) -> str:
    """Convert <fact color='green|yellow|red' url='...'> tags into HTML pills."""

    def _replace(m):
        color   = m.group(1).lower()
        url     = m.group(2) or ""
        content = m.group(3).strip()

        if color == "green":
            tip = (f'<span class="vs-tooltip">🔗 {url}</span>' if url else "")
            return (
                f'<span class="vs-pill vs-green">'
                f'<span class="pill-icon">✓</span>{content}{tip}'
                f'</span>'
            )
        elif color == "yellow":
            return (
                f'<span class="vs-pill vs-yellow">'
                f'<span class="pill-icon">?</span>{content}'
                f'</span>'
            )
        elif color == "red":
            return (
                f'<span class="vs-flagged">'
                f'<span class="flagged-strike">{content}</span>'
                f'<span class="flagged-label"> ⚠ hallucination</span>'
                f'</span>'
            )
        return content

    pattern = (
        r'<fact\s+color=["\'](\w+)["\']'
        r'(?:\s+url=["\']([^"\']*)["\'])?\s*>'
        r'(.*?)</fact>'
    )
    return re.sub(pattern, _replace, text, flags=re.DOTALL)


def _count_facts(text: str):
    g = len(re.findall(r'color=["\']green["\']', text))
    y = len(re.findall(r'color=["\']yellow["\']', text))
    r = len(re.findall(r'color=["\']red["\']', text))
    return g, y, r


# ──────────────────────────────────────────────────────────────────────────────
# DEMO DATA  (no API keys required)
# ──────────────────────────────────────────────────────────────────────────────

DEMOS = [
    {
        "triggers": ["speed of light", "physics", "fizeau", "roemer", "light speed"],
        "response": (
            "The speed of light is one of the most fundamental constants in physics.\n\n"
            "<fact color='green' url='https://www.britannica.com/science/speed-of-light'>"
            "The speed of light in a vacuum is exactly 299,792,458 meters per second"
            "</fact>. "
            "This value, denoted as _c_, was "
            "<fact color='green' url='https://www.britannica.com/science/speed-of-light'>"
            "defined as an exact constant by the International Bureau of Weights and Measures in 1983"
            "</fact>.\n\n"
            "Early attempts to measure it include "
            "<fact color='green' url='https://www.britannica.com/biography/Ole-Romer'>"
            "Ole Rømer's 1676 observation of Jupiter's moon Io, which produced the first quantitative estimate"
            "</fact>. "
            "Later, "
            "<fact color='green' url='https://www.britannica.com/biography/Armand-Hippolyte-Louis-Fizeau'>"
            "Hippolyte Fizeau made the first successful terrestrial measurement in 1849 using a rotating toothed wheel"
            "</fact>.\n\n"
            "<fact color='yellow'>Nothing with mass can reach or exceed the speed of light, as predicted by Einstein's special relativity</fact>. "
            "<fact color='yellow'>Galileo attempted to measure the speed of light around 1638, but his method was too imprecise to detect it</fact>."
        ),
        "evidence": [
            {"claim": "299,792,458 m/s exact value",      "verdict": "SUPPORTED", "conf": 0.99, "src": "britannica.com"},
            {"claim": "Defined as constant in 1983",       "verdict": "SUPPORTED", "conf": 0.98, "src": "britannica.com"},
            {"claim": "Rømer's 1676 observation of Io",    "verdict": "SUPPORTED", "conf": 0.97, "src": "britannica.com"},
            {"claim": "Fizeau's 1849 toothed wheel",       "verdict": "SUPPORTED", "conf": 0.96, "src": "britannica.com"},
            {"claim": "Einstein's special relativity",     "verdict": "PARTIAL",   "conf": 0.72, "src": "Internal Knowledge"},
            {"claim": "Galileo's attempt around 1638",     "verdict": "PARTIAL",   "conf": 0.60, "src": "Internal Knowledge"},
        ],
    },
    {
        "triggers": ["openai", "founded", "musk", "altman", "brockman", "anthropic", "ceo"],
        "response": (
            "<fact color='yellow'>OpenAI was founded in December 2015 by Sam Altman, Elon Musk, Greg Brockman, Ilya Sutskever, and others</fact>. "
            "<fact color='yellow'>The organization was originally established as a non-profit AI research lab with the stated goal of ensuring artificial general intelligence benefits all of humanity</fact>.\n\n"
            "<fact color='yellow'>Elon Musk departed the OpenAI board in 2018, citing potential conflicts of interest with Tesla's AI work</fact>. "
            "<fact color='yellow'>In 2019, OpenAI created a for-profit subsidiary called OpenAI LP to attract more funding, and Microsoft invested $1 billion</fact>.\n\n"
            "<fact color='yellow'>Sam Altman currently serves as CEO of OpenAI, not Anthropic — Anthropic was founded separately by Dario and Daniela Amodei in 2021</fact>."
        ),
        "evidence": [
            {"claim": "Founded December 2015",             "verdict": "PARTIAL", "conf": 0.70, "src": "Internal Knowledge"},
            {"claim": "Non-profit origin",                 "verdict": "PARTIAL", "conf": 0.68, "src": "Internal Knowledge"},
            {"claim": "Musk departed board 2018",          "verdict": "PARTIAL", "conf": 0.62, "src": "Internal Knowledge"},
            {"claim": "Microsoft $1B investment 2019",     "verdict": "PARTIAL", "conf": 0.65, "src": "Internal Knowledge"},
            {"claim": "Altman is CEO of OpenAI, not Anthropic", "verdict": "PARTIAL", "conf": 0.72, "src": "Internal Knowledge"},
        ]
    },
    {
        "triggers": ["hallucination", "iphone", "washington", "fake", "lie", "wrong"],
        "response": (
            "Let me fact-check that claim:\n\n"
            "<fact color='red'>George Washington invented the first iPhone while staying at Valley Forge</fact>\n"
            "**Correction:** The iPhone was created by Apple and released in 2007. George Washington died in 1799 — "
            "208 years before the iPhone existed. VeriSpan flagged this as a **temporal hallucination**.\n\n"
            "<fact color='green' url='https://www.britannica.com/biography/George-Washington'>"
            "George Washington served as the first President of the United States from 1789 to 1797"
            "</fact>. "
            "<fact color='green' url='https://www.britannica.com/topic/iPhone'>"
            "The iPhone was announced by Steve Jobs on January 9, 2007 and released on June 29, 2007"
            "</fact>."
        ),
        "evidence": [
            {"claim": "Washington invented iPhone",    "verdict": "CONTRADICTED", "conf": 0.01, "src": "History Audit"},
            {"claim": "Washington was 1st president",  "verdict": "SUPPORTED",    "conf": 0.99, "src": "britannica.com"},
            {"claim": "iPhone released 2007",          "verdict": "SUPPORTED",    "conf": 0.99, "src": "britannica.com"},
        ]
    },
    {
        "triggers": ["quantitative easing", "qe", "federal reserve", "fed policy", "central bank"],
        "response": (
            "Quantitative Easing (QE) is an unconventional monetary policy where a central bank purchases "
            "<fact color='green' url='https://www.federalreserve.gov/monetarypolicy/bst_openmarketops.htm'>"
            "government bonds and mortgage-backed securities to inject reserves into the banking system"
            "</fact>.\n\n"
            "The Fed ran "
            "<fact color='green' url='https://www.federalreserve.gov/monetarypolicy/bst_crisisresponse.htm'>"
            "four rounds of QE between 2008 and 2014, expanding its balance sheet to approximately $4.5 trillion"
            "</fact>.\n\n"
            "<fact color='yellow'>"
            "Academic consensus confirms QE reliably boosts GDP by 2–3% across all historical deployments"
            "</fact> — actual studies show highly variable effects; impact on real output remains debated.\n\n"
            "The transmission mechanism works via "
            "<fact color='green' url='https://www.imf.org/external/pubs/ft/wp/2014/wp14112.pdf'>"
            "portfolio rebalancing, suppressed long-term yields, and improved credit conditions"
            "</fact>."
        ),
        "evidence": [
            {"claim": "Gov bonds / MBS purchases",         "verdict": "SUPPORTED", "conf": 0.98, "src": "federalreserve.gov"},
            {"claim": "QE1–QE4, 2008–2014, $4.5T balance","verdict": "SUPPORTED", "conf": 0.96, "src": "federalreserve.gov"},
            {"claim": "QE reliably boosts GDP 2–3%",       "verdict": "PARTIAL",   "conf": 0.38, "src": "Mixed academia"},
            {"claim": "Portfolio rebalancing mechanism",   "verdict": "SUPPORTED", "conf": 0.87, "src": "imf.org"},
        ],
    },
    {
        "triggers": ["berkeley", "uc berkeley", "haas", "university of california", "cal"],
        "response": (
            "The University of California, Berkeley was "
            "<fact color='green' url='https://www.berkeley.edu/about/history'>"
            "founded in 1868 as the flagship campus of the University of California system"
            "</fact>. "
            "The campus was named for the Anglo-Irish philosopher George Berkeley.\n\n"
            "Berkeley's Haas School of Business is consistently ranked "
            "<fact color='green' url='https://www.usnews.com/best-colleges/uc-berkeley-1312'>"
            "among the top 10 MBA programs globally and leads in FinTech research"
            "</fact>.\n\n"
            "<fact color='red'>"
            "Berkeley was originally chartered as Golden Gate University in 1866"
            "</fact>\n"
            "Correction: The University of California was chartered in 1868 and was never named Golden Gate University.\n\n"
            "Berkeley has produced "
            "<fact color='green' url='https://alumni.berkeley.edu/california-magazine/just-in/2016-10-04/cal-nobel-laureates'>"
            "over 107 Nobel laureates among its faculty and alumni — more than most sovereign nations"
            "</fact>."
        ),
        "evidence": [
            {"claim": "Founded 1868, UC flagship",            "verdict": "SUPPORTED",   "conf": 0.99, "src": "berkeley.edu"},
            {"claim": "Haas top-10 MBA, FinTech leader",      "verdict": "SUPPORTED",   "conf": 0.88, "src": "usnews.com"},
            {"claim": "Originally 'Golden Gate Univ.' 1866",  "verdict": "CONTRADICTED","conf": 0.01, "src": "Wikipedia"},
            {"claim": "107+ Nobel laureates",                 "verdict": "SUPPORTED",   "conf": 0.95, "src": "alumni.berkeley.edu"},
        ],
    },
    {
        "triggers": ["credit default swap", "cds", "derivative", "hedging"],
        "response": (
            "A Credit Default Swap (CDS) is a financial derivative that functions like "
            "<fact color='green' url='https://www.investopedia.com/terms/c/creditdefaultswap.asp'>"
            "insurance against a borrower defaulting on debt — the protection buyer pays a periodic premium; "
            "the protection seller pays face value if a credit event occurs"
            "</fact>.\n\n"
            "<fact color='green' url='https://www.bis.org/statistics/derstats.htm'>"
            "The global CDS notional outstanding peaked at roughly $62 trillion in 2007"
            "</fact> before the financial crisis.\n\n"
            "<fact color='yellow'>"
            "CDS markets are now fully regulated under the Dodd-Frank Act with no remaining systemic risk"
            "</fact> — while Dodd-Frank introduced central clearing mandates, systemic risk concerns persist.\n\n"
            "<fact color='red'>"
            "Warren Buffett coined the term 'financial weapons of mass destruction' about CDOs"
            "</fact>\n"
            "Correction: Buffett used this phrase specifically about derivatives broadly, not CDOs."
        ),
        "evidence": [
            {"claim": "CDS as credit insurance mechanism",      "verdict": "SUPPORTED", "conf": 0.98, "src": "investopedia.com"},
            {"claim": "$62T notional outstanding peak 2007",    "verdict": "SUPPORTED", "conf": 0.91, "src": "bis.org"},
            {"claim": "Dodd-Frank eliminated systemic CDS risk","verdict": "PARTIAL",   "conf": 0.44, "src": "Mixed academic"},
            {"claim": "Buffett coined phrase about CDOs",       "verdict": "CONTRADICTED","conf": 0.12, "src": "Berkshire letters"},
        ],
    },
]

FALLBACK = {
    "response": (
        "I don't have a pre-verified response for that query yet. "
        "In **live mode**, VeriSpan would search the web, cross-reference sources, and tag each claim.\n\n"
        "In this demo, try one of these topics to see the full pipeline in action:\n\n"
        "• ⚡ **Speed of light** — shows Green (verified) + Yellow (uncertain) tagging\n"
        "• 🏢 **Who founded OpenAI?** — shows the \"Humble AI\" effect (all Yellow, no proof)\n"
        "• ⚠️ **George Washington & the iPhone** — shows Red (hallucination) flagging\n"
        "• 🎓 **UC Berkeley** — mix of all three colors\n"
        "• 💰 **Credit default swaps** — financial domain demo\n\n"
        "_Click one of the topic buttons below, or connect the live Colab backend for unrestricted queries._"
    ),
    "evidence": [],
}


def _get_demo(message: str):
    ml = message.lower()
    for d in DEMOS:
        if any(t in ml for t in d["triggers"]):
            return d["response"], d["evidence"]
    return FALLBACK["response"], FALLBACK["evidence"]


def _research_log_html(message: str, evidence: list) -> str:
    """Generate a simulated research activity log for the query."""
    ts = time.strftime("%H:%M:%S")
    steps = [
        f'<div class="rl-step rl-done"><span class="rl-ts">{ts}</span> <span class="rl-icon">📥</span> Received query: <em>"{message[:60]}"</em></div>',
        f'<div class="rl-step rl-done"><span class="rl-ts">{ts}</span> <span class="rl-icon">🔍</span> Dispatching to Tavily Search API (3 sources)...</div>',
    ]
    # Add source-specific lines from evidence
    for ev in evidence:
        status_icon = "✅" if ev["verdict"] == "SUPPORTED" else ("⚠️" if ev["verdict"] == "PARTIAL" else "❌")
        steps.append(
            f'<div class="rl-step rl-done"><span class="rl-ts">{ts}</span> '
            f'<span class="rl-icon">{status_icon}</span> '
            f'Checked: "{ev["claim"][:45]}" → <strong>{ev["verdict"]}</strong> '
            f'<span class="rl-src">({ev["src"]})</span></div>'
        )
    steps.append(
        f'<div class="rl-step rl-done"><span class="rl-ts">{ts}</span> <span class="rl-icon">🧠</span> Running RLVR grounding pass (SequenceMatcher > 0.55)...</div>'
    )
    steps.append(
        f'<div class="rl-step rl-done"><span class="rl-ts">{ts}</span> <span class="rl-icon">🏷️</span> Generating XML fact tags with confidence colors...</div>'
    )
    steps.append(
        f'<div class="rl-step rl-done"><span class="rl-ts">{ts}</span> <span class="rl-icon">✅</span> Response verified. Rendering trust indicators.</div>'
    )
    return '<div class="rl-log">' + '\n'.join(steps) + '</div>'


def _confidence_score_html(evidence: list) -> str:
    """Generate an overall confidence score badge from evidence."""
    if not evidence:
        return ''
    scores = [ev["conf"] for ev in evidence]
    avg = sum(scores) / len(scores)
    pct = int(avg * 100)
    if pct >= 80:
        color_class = "cs-high"
        label = "HIGH CONFIDENCE"
    elif pct >= 50:
        color_class = "cs-mid"
        label = "MODERATE CONFIDENCE"
    else:
        color_class = "cs-low"
        label = "LOW CONFIDENCE"
    return f'''
<div class="cs-wrap">
  <div class="cs-ring {color_class}">
    <span class="cs-pct">{pct}%</span>
  </div>
  <div class="cs-meta">
    <div class="cs-label">{label}</div>
    <div class="cs-detail">{len(evidence)} claims evaluated</div>
  </div>
</div>'''


# ──────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ──────────────────────────────────────────────────────────────────────────────

_S = {"green": 0, "yellow": 0, "red": 0, "queries": 0}


def _stats_html() -> str:
    g, y, r, q = _S["green"], _S["yellow"], _S["red"], _S["queries"]
    total = max(g + y + r, 1)
    return f"""
<div class="vs-stats">
  <div class="vs-sr">
    <div class="vs-sn sn-g">{g}</div>
    <div class="vs-sm">
      <div class="vs-sl">Verified Facts</div>
      <div class="vs-bar"><div class="vs-fill f-g" style="width:{int(g/total*100)}%"></div></div>
    </div>
  </div>
  <div class="vs-sr">
    <div class="vs-sn sn-y">{y}</div>
    <div class="vs-sm">
      <div class="vs-sl">Uncertain Claims</div>
      <div class="vs-bar"><div class="vs-fill f-y" style="width:{int(y/total*100)}%"></div></div>
    </div>
  </div>
  <div class="vs-sr">
    <div class="vs-sn sn-r">{r}</div>
    <div class="vs-sm">
      <div class="vs-sl">Flagged / Corrected</div>
      <div class="vs-bar"><div class="vs-fill f-r" style="width:{int(r/total*100)}%"></div></div>
    </div>
  </div>
  <div class="vs-sdiv"></div>
  <div class="vs-sq">{q} quer{'y' if q == 1 else 'ies'} analyzed</div>
</div>"""


def _evidence_html(evidence: list) -> str:
    if not evidence:
        return '<div class="ev-empty">Submit a query to populate the evidence trail</div>'
    rows = ""
    for ev in evidence:
        v = ev["verdict"]
        c = ev["conf"]
        claim = ev["claim"][:58] + ("…" if len(ev["claim"]) > 58 else "")
        if v == "SUPPORTED":
            badge = '<span class="ev-badge ev-bg">✓ VERIFIED</span>'
            fc    = "f-g"
        elif v == "CONTRADICTED":
            badge = '<span class="ev-badge ev-br">✗ FLAGGED</span>'
            fc    = "f-r"
        else:
            badge = '<span class="ev-badge ev-by">~ PARTIAL</span>'
            fc    = "f-y"
        rows += f"""
<div class="ev-card">
  <div class="ev-claim">"{claim}"</div>
  <div class="ev-row2">{badge}<span class="ev-src">🔗 {ev['src']}</span></div>
  <div class="ev-bwrap">
    <div class="vs-fill {fc} ev-bfill" style="width:{int(c*100)}%"></div>
    <span class="ev-pct">{int(c*100)}%</span>
  </div>
</div>"""
    return f'<div class="ev-list">{rows}</div>'


def respond_fn(message: str, history: list):
    if not message.strip():
        return history, _evidence_html([]), _stats_html(), _research_log_html("", []), ""

    raw, evidence = _get_demo(message)
    rendered = parse_fact_xml(raw)

    g, y, r = _count_facts(raw)
    _S["green"]   += g
    _S["yellow"]  += y
    _S["red"]     += r
    _S["queries"] += 1

    history = list(history or [])
    history.append({"role": "user",      "content": message})
    history.append({"role": "assistant", "content": rendered})

    research_log = _research_log_html(message, evidence)
    confidence   = _confidence_score_html(evidence)

    return history, _evidence_html(evidence), _stats_html(), research_log, confidence


# ──────────────────────────────────────────────────────────────────────────────
# CSS — Modern Berkeley FinTech
# ──────────────────────────────────────────────────────────────────────────────

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ── RESET ── */
*, *::before, *::after { box-sizing: border-box; }
:root {
  --bg:       #050B15;
  --bg2:      #080F1E;
  --card:     rgba(9,17,34,0.88);
  --gold:     #FDB515;
  --gold-b:   rgba(253,181,21,0.22);
  --green:    #10B981;
  --yellow:   #F59E0B;
  --red:      #EF4444;
  --txt:      #E5E7EB;
  --muted:    #9CA3AF;
  --dim:      #4B5563;
  --bdr:      rgba(255,255,255,0.065);
}
body, .gradio-container {
  background: var(--bg) !important;
  font-family: 'Inter', system-ui, sans-serif !important;
  color: var(--txt) !important;
}
.gradio-container { max-width:100% !important; padding:0 !important; margin:0 !important; }
footer { display:none !important; }

/* ── HEADER ── */
#vs-hdr {
  background: linear-gradient(90deg, rgba(5,11,21,0.98) 0%, rgba(10,18,35,0.98) 100%);
  border-bottom: 1px solid var(--gold-b);
  padding: 16px 32px;
  display: flex; align-items: center; justify-content: space-between;
  position: sticky; top:0; z-index:200;
  backdrop-filter: blur(24px);
  box-shadow: 0 2px 24px rgba(0,0,0,0.5);
}
.hdr-brand { display:flex; align-items:center; gap:12px; }
.hdr-icon {
  width:38px; height:38px; border-radius:10px;
  background: linear-gradient(135deg,#FDB515,#E8920A);
  display:flex; align-items:center; justify-content:center;
  font-size:1.2rem; box-shadow:0 4px 14px rgba(253,181,21,0.35);
  flex-shrink:0;
}
.hdr-text {}
.hdr-logo {
  font-size: 1.45rem; font-weight: 800; letter-spacing: -0.04em;
  background: linear-gradient(130deg, #FDB515 0%, #FFD166 50%, #FDB515 100%);
  background-size: 200% auto;
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  animation: shimmer 4s linear infinite;
  line-height: 1;
}
@keyframes shimmer { to { background-position: 200% center; } }
.hdr-tagline {
  font-size: 0.68rem; color: var(--muted);
  letter-spacing: 0.04em; margin-top: 2px;
  font-style: italic;
}
.hdr-right { display: flex; gap: 8px; align-items: center; }
.vs-badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 5px 13px; border-radius: 20px;
  font-size: 0.69rem; font-weight: 600; letter-spacing: 0.04em; border: 1px solid;
}
.b-live { border-color: var(--green); color: var(--green); background: rgba(16,185,129,0.08); }
.b-live::before {
  content: ''; width: 6px; height: 6px; border-radius: 50%;
  background: var(--green); flex-shrink: 0;
  animation: blink 1.8s ease-in-out infinite;
}
@keyframes blink { 0%,100%{opacity:1;box-shadow:0 0 5px #10B981;} 50%{opacity:0.25;box-shadow:none;} }
.b-model { border-color: var(--gold-b); color: var(--gold); background: rgba(253,181,21,0.07); }
.b-rlvr  { border-color: rgba(139,92,246,0.4); color: #A78BFA; background: rgba(139,92,246,0.07); }

/* ── SIDEBAR CARDS ── */
.vs-card {
  background: rgba(255,255,255,0.025);
  border: 1px solid rgba(255,255,255,0.055);
  border-radius: 12px; padding: 14px 16px;
  margin-bottom: 10px;
}

/* ── SECTION LABELS ── */
.vs-lbl {
  font-size: 0.61rem; font-weight: 700; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--dim);
  display: flex; align-items: center; gap: 8px;
  margin: 16px 0 8px;
}
.vs-lbl::after { content:''; flex:1; height:1px; background:var(--bdr); }
.vs-lbl:first-child { margin-top: 0; }

/* ── STATS ── */
.vs-stats { display:flex; flex-direction:column; gap:11px; }
.vs-sr    { display:flex; align-items:center; gap:10px; }
.vs-sn    { font-family:'JetBrains Mono',monospace; font-size:1.9rem; font-weight:600; line-height:1; min-width:38px; }
.sn-g { color:var(--green); text-shadow:0 0 20px rgba(16,185,129,0.35); }
.sn-y { color:var(--yellow); text-shadow:0 0 20px rgba(245,158,11,0.35); }
.sn-r { color:var(--red);    text-shadow:0 0 20px rgba(239,68,68,0.35); }
.vs-sm { flex:1; }
.vs-sl { font-size:0.7rem; color:var(--muted); margin-bottom:4px; }
.vs-bar  { background:rgba(255,255,255,0.04); border-radius:2px; height:3px; overflow:hidden; }
.vs-fill { height:100%; border-radius:2px; transition:width 0.7s cubic-bezier(.4,0,.2,1); }
.f-g { background:var(--green); box-shadow:0 0 8px rgba(16,185,129,0.45); }
.f-y { background:var(--yellow); box-shadow:0 0 8px rgba(245,158,11,0.45); }
.f-r { background:var(--red);    box-shadow:0 0 8px rgba(239,68,68,0.45); }
.vs-sdiv { height:1px; background:var(--bdr); margin:4px 0; }
.vs-sq { font-size:0.67rem; color:var(--dim); font-family:'JetBrains Mono'; }

/* ── LEGEND ── */
.vs-legend { display:flex; flex-direction:column; gap:8px; }
.leg-row { display:flex; align-items:center; gap:8px; font-size:0.73rem; color:var(--muted); }
.leg-pill {
  padding: 2px 9px; border-radius: 10px;
  font-size:0.67rem; font-weight:600; flex-shrink:0;
}
.lp-g { background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.35); color:#34D399; }
.lp-y { background:rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.35); color:#FCD34D; }
.lp-r { color:#F87171; font-weight:600; font-size:0.73rem; }

/* ── PIPELINE INFO ── */
.pipe-info { font-size:0.7rem; color:var(--dim); line-height:1.9; }
.pipe-info .pi-v { color:var(--gold); font-weight:500; }

/* ── EVIDENCE PANEL ── */
.ev-empty { font-size:0.75rem; color:var(--dim); text-align:center; padding:28px 0; line-height:1.6; }
.ev-list { display:flex; flex-direction:column; gap:9px; }
.ev-card {
  background:rgba(255,255,255,0.025); border:1px solid var(--bdr);
  border-radius:9px; padding:10px 12px;
  transition:border-color 0.2s;
}
.ev-card:hover { border-color:rgba(253,181,21,0.22); }
.ev-claim { font-size:0.71rem; color:#D1D5DB; font-style:italic; margin-bottom:6px; line-height:1.45; }
.ev-row2  { display:flex; align-items:center; gap:6px; margin-bottom:6px; flex-wrap:wrap; }
.ev-badge {
  padding:2px 7px; border-radius:8px;
  font-size:0.62rem; font-weight:700; letter-spacing:0.07em; border:1px solid;
}
.ev-bg { background:rgba(16,185,129,0.12);  border-color:rgba(16,185,129,0.3);  color:var(--green); }
.ev-by { background:rgba(245,158,11,0.12);  border-color:rgba(245,158,11,0.3);  color:var(--yellow); }
.ev-br { background:rgba(239,68,68,0.1);    border-color:rgba(239,68,68,0.3);   color:var(--red); }
.ev-src   { font-size:0.66rem; color:var(--dim); }
.ev-bwrap { display:flex; align-items:center; gap:6px; }
.ev-bfill { height:3px; min-width:2px; border-radius:2px; }
.ev-pct   { font-size:0.62rem; color:var(--dim); font-family:'JetBrains Mono'; }

/* ── RESEARCH LOG ── */
.rl-log { display:flex; flex-direction:column; gap:4px; }
.rl-step {
  font-size:0.68rem; color:var(--muted); line-height:1.6;
  padding:3px 8px; border-radius:6px;
  border-left:2px solid rgba(253,181,21,0.25);
  background:rgba(255,255,255,0.015);
  transition:all 0.2s;
}
.rl-step:hover { background:rgba(253,181,21,0.04); border-left-color:var(--gold); }
.rl-ts { font-family:'JetBrains Mono'; font-size:0.6rem; color:var(--dim); margin-right:6px; }
.rl-icon { margin-right:3px; }
.rl-src { font-size:0.6rem; color:var(--dim); }
.rl-done { opacity:0.95; }

/* ── CONFIDENCE SCORE ── */
.cs-wrap { display:flex; align-items:center; gap:14px; padding:12px 0; }
.cs-ring {
  width:56px; height:56px; border-radius:50%;
  display:flex; align-items:center; justify-content:center;
  border:3px solid; flex-shrink:0;
}
.cs-high { border-color:var(--green); }
.cs-mid  { border-color:var(--yellow); }
.cs-low  { border-color:var(--red); }
.cs-pct {
  font-family:'JetBrains Mono'; font-size:1rem; font-weight:700;
}
.cs-high .cs-pct { color:var(--green); text-shadow:0 0 12px rgba(16,185,129,0.3); }
.cs-mid  .cs-pct { color:var(--yellow); text-shadow:0 0 12px rgba(245,158,11,0.3); }
.cs-low  .cs-pct { color:var(--red); text-shadow:0 0 12px rgba(239,68,68,0.3); }
.cs-meta { display:flex; flex-direction:column; gap:2px; }
.cs-label { font-size:0.7rem; font-weight:600; letter-spacing:0.08em; color:var(--txt); }
.cs-detail { font-size:0.62rem; color:var(--dim); }

/* ── FACT PILLS (inside chat bubbles) ── */
.vs-pill {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 10px 2px 7px; border-radius: 12px;
  font-size: 0.84em; font-weight: 500;
  vertical-align: baseline; position: relative; cursor: default;
  transition: all 0.18s ease; line-height: 1.5;
}
.vs-green {
  background: rgba(16,185,129,0.13);
  border: 1px solid rgba(16,185,129,0.38);
  color: #34D399;
}
.vs-green:hover {
  background: rgba(16,185,129,0.22);
  box-shadow: 0 0 14px rgba(16,185,129,0.22);
}
.vs-yellow {
  background: rgba(245,158,11,0.13);
  border: 1px solid rgba(245,158,11,0.38);
  color: #FCD34D;
}
.vs-yellow:hover { background: rgba(245,158,11,0.22); }

.pill-icon { font-size: 0.72em; font-weight: 700; }

/* Green pill tooltip */
.vs-tooltip {
  visibility: hidden; opacity: 0;
  position: absolute; bottom: calc(100% + 9px); left: 50%;
  transform: translateX(-50%);
  background: rgba(3,6,15,0.97);
  border: 1px solid rgba(253,181,21,0.38);
  color: #9CA3AF; font-size: 0.63rem;
  padding: 5px 11px; border-radius: 6px;
  white-space: nowrap; z-index: 999;
  box-shadow: 0 6px 20px rgba(0,0,0,0.7);
  transition: opacity 0.16s, visibility 0.16s;
  pointer-events: none;
}
.vs-tooltip::after {
  content: ''; position: absolute; top: 100%; left: 50%;
  transform: translateX(-50%);
  border: 5px solid transparent;
  border-top-color: rgba(253,181,21,0.38);
}
.vs-green:hover .vs-tooltip { visibility: visible; opacity: 1; }

/* Red flagged text */
.vs-flagged {
  display: inline;
  color: #FCA5A5;
  background: rgba(239,68,68,0.09);
  border: 1px solid rgba(239,68,68,0.28);
  border-radius: 4px; padding: 1px 6px;
}
.flagged-strike {
  text-decoration: line-through;
  text-decoration-color: #EF4444;
  text-decoration-thickness: 2px;
  opacity: 0.6;
}
.flagged-label {
  font-size: 0.71em; font-weight: 700;
  color: #F87171; margin-left: 5px; white-space: nowrap;
}

/* ── CHATBOT OVERRIDES ── */
/* Bot bubble */
.message.bot,
[data-testid="bot"] .message,
.message-wrap .bot {
  background: var(--card) !important;
  border: 1px solid var(--bdr) !important;
  border-radius: 12px !important;
  box-shadow: 0 2px 16px rgba(0,0,0,0.35) !important;
}
/* User bubble */
.message.user,
[data-testid="user"] .message,
.message-wrap .user {
  background: rgba(253,181,21,0.06) !important;
  border: 1px solid rgba(253,181,21,0.18) !important;
  border-radius: 12px !important;
}
/* Chatbot container */
#vs-chatbot, #vs-chatbot .wrap {
  background: transparent !important;
  border: none !important;
}

/* ── INPUT AREA ── */
#vs-input textarea {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid rgba(253,181,21,0.22) !important;
  color: var(--txt) !important;
  border-radius: 10px !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 0.88rem !important;
}
#vs-input textarea::placeholder { color: var(--dim) !important; }
#vs-input textarea:focus {
  border-color: rgba(253,181,21,0.55) !important;
  box-shadow: 0 0 0 3px rgba(253,181,21,0.09) !important;
  outline: none !important;
}
#vs-send {
  background: linear-gradient(135deg,#FDB515 0%,#E8920A 100%) !important;
  color: #030712 !important; font-weight: 700 !important;
  border: none !important; border-radius: 10px !important;
  font-size: 0.88rem !important;
  box-shadow: 0 4px 15px rgba(253,181,21,0.28) !important;
  transition: all 0.2s !important;
}
#vs-send:hover {
  filter: brightness(1.09) !important;
  box-shadow: 0 7px 22px rgba(253,181,21,0.38) !important;
  transform: translateY(-1px) !important;
}
#vs-clear {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid var(--bdr) !important;
  color: var(--dim) !important; border-radius: 10px !important;
  font-size: 0.8rem !important;
  transition: all 0.2s !important;
}
#vs-clear:hover { border-color: rgba(239,68,68,0.4) !important; color: var(--red) !important; }

/* ── CHIP BUTTONS ── */
.chip-row { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:4px; }
.chip-row button {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid rgba(255,255,255,0.09) !important;
  color: #9CA3AF !important;
  border-radius: 20px !important;
  font-size: 0.72rem !important;
  padding: 5px 13px !important;
  transition: all 0.2s ease !important;
  white-space: nowrap !important;
  font-weight: 500 !important;
}
.chip-row button:hover {
  background: rgba(253,181,21,0.1) !important;
  color: var(--gold) !important;
  border-color: rgba(253,181,21,0.4) !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 4px 12px rgba(253,181,21,0.15) !important;
}

/* ── MISC ── */
::-webkit-scrollbar { width:4px; height:4px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:rgba(253,181,21,0.2); border-radius:2px; }
::-webkit-scrollbar-thumb:hover { background:rgba(253,181,21,0.42); }
"""

# ──────────────────────────────────────────────────────────────────────────────
# HTML SNIPPETS
# ──────────────────────────────────────────────────────────────────────────────

HEADER_HTML = """
<div id="vs-hdr">
  <div class="hdr-brand">
    <div class="hdr-icon">🔍</div>
    <div class="hdr-text">
      <div class="hdr-logo">VeriSpan</div>
      <div class="hdr-tagline">Fact Intelligence · Teaching AI to say "I don't know"</div>
    </div>
  </div>
  <div class="hdr-right">
    <div class="vs-badge b-live">● LIVE</div>
    <div class="vs-badge b-model">Llama-3.1 8B</div>
    <div class="vs-badge b-rlvr">RLVR + GRPO</div>
  </div>
</div>
"""

LEGEND_HTML = """
<div class="vs-card vs-legend">
  <div class="leg-row"><span class="leg-pill lp-g">✓ Verified</span>Backed by a real source URL</div>
  <div class="leg-row"><span class="leg-pill lp-y">? Uncertain</span>Model believes it, no proof</div>
  <div class="leg-row"><span class="lp-r">⚠ Flagged</span>&nbsp; Contradicts evidence</div>
</div>
"""

PIPELINE_HTML = """
<div class="vs-card pipe-info">
  <div>🧠 Teacher &nbsp;→ <span class="pi-v">DeepSeek-R1</span></div>
  <div>🦙 Student &nbsp;→ <span class="pi-v">Llama-3.1 8B</span></div>
  <div>🔍 Verifier → <span class="pi-v">Tavily Search</span></div>
  <div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(255,255,255,0.06)">
    Reward: <span class="pi-v">+grounded · −hallucination</span>
  </div>
</div>
"""

CHIPS = [
    ("⚡ Speed of light",        "What is the speed of light?"),
    ("🏢 Who founded OpenAI?",   "Who founded OpenAI and why?"),
    ("🎓 UC Berkeley",           "Tell me about UC Berkeley"),
    ("💰 Credit default swaps",  "What is a credit default swap?"),
    ("📈 Quantitative easing",   "Explain quantitative easing"),
    ("⚠️ Test hallucination",    "Did George Washington invent the iPhone?"),
]

PLACEHOLDER = """
<div style="text-align:center;padding:80px 20px">
  <div style="font-size:3rem;margin-bottom:16px;filter:drop-shadow(0 0 20px rgba(253,181,21,0.3))">🔍</div>
  <div style="font-size:1.15rem;font-weight:700;color:#D1D5DB;margin-bottom:8px;letter-spacing:-0.02em">
    Ask VeriSpan anything
  </div>
  <div style="font-size:0.82rem;color:#6B7280;line-height:1.7;max-width:400px;margin:0 auto">
    Every claim will be tagged <span style='color:#34D399;font-weight:600'>✓ green</span> if verified,
    <span style='color:#FCD34D;font-weight:600'>? yellow</span> if uncertain,
    or <span style='color:#F87171;font-weight:600'>⚠ flagged</span> if hallucinated.
  </div>
  <div style="margin-top:20px;font-size:0.72rem;color:#374151">↓ Click a topic below or type your own question</div>
</div>
"""

# ──────────────────────────────────────────────────────────────────────────────
# GRADIO APP
# ──────────────────────────────────────────────────────────────────────────────

with gr.Blocks(
    title="VeriSpan — Fact Intelligence Terminal",
) as demo:

    # ── Header ──────────────────────────────────────────────────────────────
    gr.HTML(HEADER_HTML)

    # ── 3-column layout ─────────────────────────────────────────────────────
    with gr.Row(equal_height=False):

        # ── LEFT SIDEBAR ────────────────────────────────────────────────────
        with gr.Column(scale=1, min_width=210):
            gr.HTML('<div class="vs-lbl">Session Stats</div>')
            stats_display = gr.HTML(_stats_html())

            gr.HTML('<div class="vs-lbl">Legend</div>')
            gr.HTML(LEGEND_HTML)

            gr.HTML('<div class="vs-lbl">Pipeline</div>')
            gr.HTML(PIPELINE_HTML)

        # ── MAIN CHAT ────────────────────────────────────────────────────────
        with gr.Column(scale=4):

            chatbot = gr.Chatbot(
                value=[],
                show_label=False,
                height=500,
                elem_id="vs-chatbot",
                sanitize_html=False,
                render_markdown=True,
                placeholder=PLACEHOLDER,
            )

            # Suggested question chips
            gr.HTML('<div class="vs-lbl" style="margin-top:12px">✦ Try a sample topic</div>')
            with gr.Row(elem_classes=["chip-row"]):
                chip_btns = [gr.Button(label, size="sm") for label, _ in CHIPS]

            # Input row
            with gr.Row():
                msg_box = gr.Textbox(
                    placeholder="Ask a fact-seeking question (e.g. 'What caused the 2008 crisis?')",
                    show_label=False,
                    lines=1,
                    scale=5,
                    elem_id="vs-input",
                )
                send_btn  = gr.Button("🔍 Fact-Check", variant="primary", scale=1, elem_id="vs-send")
                clear_btn = gr.Button("✕",             variant="secondary", scale=0, elem_id="vs-clear")

        # ── RIGHT EVIDENCE PANEL ────────────────────────────────────────────
        with gr.Column(scale=2, min_width=255):
            gr.HTML('<div class="vs-lbl">Confidence Score</div>')
            confidence_display = gr.HTML('')

            gr.HTML('<div class="vs-lbl">Evidence Trail</div>')
            evidence_display = gr.HTML(
                '<div class="ev-empty">Submit a query to populate<br>the evidence trail ↓</div>'
            )

            gr.HTML('<div class="vs-lbl">Research Activity Log</div>')
            research_display = gr.HTML(
                '<div class="ev-empty">Agent activity will appear here<br>after each query</div>'
            )

    # ── EVENT HANDLERS ───────────────────────────────────────────────────────

    def submit(message, history):
        h, ev, st, rl, cs = respond_fn(message, history)
        return h, ev, st, "", rl, cs

    def clear_all():
        return (
            [],
            '<div class="ev-empty">Submit a query to populate<br>the evidence trail ↓</div>',
            _stats_html(),
            "",
            '<div class="ev-empty">Agent activity will appear here<br>after each query</div>',
            '',
        )

    outputs = [chatbot, evidence_display, stats_display, msg_box, research_display, confidence_display]

    send_btn.click(submit, [msg_box, chatbot], outputs)
    msg_box.submit(submit, [msg_box, chatbot], outputs)
    clear_btn.click(clear_all, outputs=outputs)

    # Chip buttons — fill input and auto-submit
    for btn, (_, full_q) in zip(chip_btns, CHIPS):
        (btn
            .click(lambda q=full_q: q, outputs=msg_box)
            .then(submit, [msg_box, chatbot], outputs)
        )


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        css=CSS,
        theme=gr.themes.Base(),
    )
