from __future__ import annotations

import json
import random
import re
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from app.config import GEMINI_API_KEY
from app.gemini_utils import generate_text
from app.models import Document

THEMES = [
    "new eco-friendly packaging launch",
    "customer support wait times",
    "partnership with local artists",
    "battery life concerns for Acme One",
    "Acme Co. scholarship program",
    "warehouse automation rollout",
    "holiday campaign discount transparency",
    "return policy simplification",
    "same-day delivery pilot",
    "subscription pricing changes",
    "mobile app checkout redesign",
    "store pickup experience",
    "data privacy policy update",
    "loyalty rewards app refresh",
    "regional shipping surcharge rollout",
    "supplier sustainability audit",
    "customer refund turnaround time",
    "product recall communication quality",
    "new chatbot support assistant",
    "payment gateway reliability",
    "influencer marketing campaign impact",
    "employee training standards",
    "community donation initiative",
    "packaging waste reduction target",
    "quality assurance testing protocol",
    "inventory stockout frequency",
    "website outage incident response",
    "holiday hiring strategy",
    "store staffing level changes",
    "new product beta signup process",
    "accessibility improvements on website",
    "carbon emissions reporting",
    "cross-border shipping delays",
    "fraud prevention checks at checkout",
    "warranty claim approval rate",
    "new CRM rollout",
    "B2B wholesale onboarding process",
    "corporate rebranding reception",
    "AI recommendation engine behavior",
    "internal cost-cutting measures",
    "in-store kiosk usability",
    "contact center escalation policy",
    "partnership with local suppliers",
    "new packaging durability tests",
    "customer sentiment dashboard launch",
    "analytics-driven pricing experiment",
    "regional pop-up store program",
    "gift card redemption issues",
    "security patch deployment speed",
    "customer trust and transparency report",
]

AUTHORS = [
    "Jamie Park",
    "Riley Chen",
    "Morgan Diaz",
    "Acme Newsroom",
    "TechDaily",
    "Retail Wire",
    "Casey Patel",
    "Jordan Kim",
]

POS_TEMPLATES = [
    "Acme Co. received praise for {theme}. Customers say the update improved trust.",
    "Community reaction to {theme} is largely positive with strong engagement.",
    "Early results show {theme} exceeded expectations this week.",
    "Supporters highlighted {theme} as a practical improvement with measurable gains.",
    "Coverage noted {theme} delivered a smoother customer experience than previous releases.",
    "Multiple reviewers said {theme} helped reduce friction across key journeys.",
]

NEG_TEMPLATES = [
    "Users criticized {theme}, reporting inconsistent results and frustration.",
    "Coverage around {theme} turned negative after complaints increased.",
    "Several posts argue {theme} caused confusion and avoidable delays.",
    "Critics said {theme} was poorly communicated and difficult to navigate.",
    "Reports linked {theme} to trust erosion after repeated customer complaints.",
    "Discussion around {theme} focused on missed expectations and execution gaps.",
]

NEU_TEMPLATES = [
    "Acme Co. shared an update on {theme}. Analysts are waiting for more data.",
    "A routine status note mentioned {theme} without major reaction.",
    "Discussion of {theme} stayed mixed as additional details emerged.",
    "Initial reporting on {theme} remained balanced, with no clear consensus yet.",
    "Observers described {theme} as incremental and asked for stronger evidence.",
    "Coverage of {theme} was steady, with limited shifts in sentiment.",
]

DETAIL_CLAUSES = [
    "Mentions rose after an internal memo was circulated.",
    "Regional feedback varied across urban and suburban customers.",
    "A follow-up post clarified timeline and ownership.",
    "Analysts compared outcomes against last quarter benchmarks.",
    "Customer comments cited speed, clarity, and consistency concerns.",
    "A spokesperson said additional improvements are planned next month.",
    "Retail observers noted early adopters reacted more strongly than average users.",
    "The topic trended briefly before stabilizing later in the week.",
    "Some reports referenced operational constraints in two markets.",
    "Community discussion highlighted both execution and communication quality.",
]

SOCIAL_STYLES = [
    "On social channels, users focused on practical day-to-day impact.",
    "Comment threads were active, with many short firsthand experiences.",
    "Creators and customers debated details in public replies.",
]

NEWS_STYLES = [
    "News coverage emphasized business impact and operational context.",
    "Industry outlets compared this move with competitor actions.",
    "Reporters referenced prior announcements for continuity.",
]

_LLM_VARIANT_CACHE: dict[tuple[str, str], list[str]] = {}


def _pick_body(theme: str, sentiment: str) -> str:
    if sentiment == "positive":
        base_pool = POS_TEMPLATES
    elif sentiment == "negative":
        base_pool = NEG_TEMPLATES
    else:
        base_pool = NEU_TEMPLATES

    base = random.choice(base_pool).format(theme=theme)
    variants = _get_llm_variants(theme, sentiment, base)
    if variants:
        base = random.choice(variants)
    return f"{base} {random.choice(DETAIL_CLAUSES)}"


def _extract_bullets(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out: list[str] = []
    for ln in lines:
        cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", ln).strip()
        if cleaned:
            out.append(cleaned)
    return out


def _get_llm_variants(theme: str, sentiment: str, seed_sentence: str) -> list[str]:
    key = (theme, sentiment)
    if key in _LLM_VARIANT_CACHE:
        return _LLM_VARIANT_CACHE[key]
    if not GEMINI_API_KEY:
        _LLM_VARIANT_CACHE[key] = [seed_sentence]
        return _LLM_VARIANT_CACHE[key]

    prompt = (
        "Generate 8 short sentence variants with the SAME meaning and sentiment.\n"
        "Theme: " + theme + "\n"
        "Sentiment: " + sentiment + "\n"
        "Reference sentence: " + seed_sentence + "\n"
        "Rules:\n"
        "- Keep meaning equivalent.\n"
        "- Change wording and sentence structure.\n"
        "- One sentence per line.\n"
        "- No numbering, no markdown.\n"
    )
    raw = generate_text(prompt)
    variants = _extract_bullets(raw or "")
    # Keep unique clean variants and include fallback seed sentence.
    unique: list[str] = []
    seen = set()
    for v in variants + [seed_sentence]:
        norm = v.lower()
        if norm not in seen:
            unique.append(v)
            seen.add(norm)
    _LLM_VARIANT_CACHE[key] = unique[:8]
    return _LLM_VARIANT_CACHE[key]


def generate_corpus(n_docs: int = 1500, seed: int = 42) -> list[Document]:
    random.seed(seed)
    start = datetime(2025, 1, 1)
    docs: list[Document] = []
    sentiments = ["positive", "neutral", "negative"]

    for i in range(n_docs):
        source = "social" if random.random() < 0.65 else "news"
        sentiment = random.choices(sentiments, weights=[0.35, 0.3, 0.35], k=1)[0]
        # Spread synthetic corpus across 2025-2026 for date-filter testing.
        posted_at = (start + timedelta(days=random.randint(0, 540))).strftime("%Y-%m-%d")
        theme = random.choice(THEMES)
        doc = Document(
            id=f"acme-{i:04d}",
            source=source,
            posted_at=posted_at,
            author=random.choice(AUTHORS),
            body=(
                _pick_body(theme, sentiment)
                + " "
                + (random.choice(SOCIAL_STYLES) if source == "social" else random.choice(NEWS_STYLES))
            ),
            url=f"https://acme.example/{source}/{i}",
            sentiment=sentiment,
        )
        docs.append(doc)

    # Deliberate contradictions
    docs.append(
        Document(
            id="acme-contradict-001",
            source="news",
            posted_at="2025-04-10",
            author="TechDaily",
            body="Acme Co. confirmed Acme One battery tests passed and no overheating incidents were recorded.",
            url="https://acme.example/news/contradict-001",
            sentiment="positive",
        )
    )
    docs.append(
        Document(
            id="acme-contradict-002",
            source="news",
            posted_at="2025-04-11",
            author="Retail Wire",
            body="A separate report claimed Acme One had three overheating incidents during field testing.",
            url="https://acme.example/news/contradict-002",
            sentiment="negative",
        )
    )
    curated = [
        ("acme-anchor-001", "news", "2025-04-02", "TechDaily", "Acme Co. reported longer customer support wait times after a sudden demand spike.", "negative"),
        ("acme-anchor-002", "social", "2025-04-03", "Jordan Kim", "Users praised Acme Co. for the new eco-friendly packaging launch and cleaner design.", "positive"),
        ("acme-anchor-003", "news", "2025-04-12", "Retail Wire", "Coverage said warehouse automation rollout caused temporary shipping delays at Acme Co.", "negative"),
        ("acme-anchor-004", "social", "2025-04-15", "Riley Chen", "Customers said Acme One battery life improved after the April update.", "positive"),
        ("acme-anchor-005", "news", "2025-04-18", "Acme Newsroom", "Acme Co. expanded its scholarship program with two new city partners.", "positive"),
        ("acme-anchor-006", "social", "2025-04-20", "Casey Patel", "Posts criticized Acme Co. scholarship eligibility rules as too restrictive.", "negative"),
        ("acme-anchor-007", "news", "2025-04-22", "TechDaily", "Analysts described local artist partnership coverage as neutral pending sales data.", "neutral"),
        ("acme-anchor-008", "social", "2025-04-25", "Morgan Diaz", "Users complained about customer support wait times remaining high this week.", "negative"),
        ("acme-anchor-009", "news", "2025-04-27", "Retail Wire", "A follow-up note said warehouse automation stabilized after staffing changes.", "neutral"),
        ("acme-anchor-010", "social", "2025-05-01", "Jamie Park", "Many posts celebrated Acme Co. scholarship grants for first-generation students.", "positive"),
        ("acme-anchor-011", "news", "2026-01-12", "TechDaily", "Acme Co. entered 2026 with renewed criticism over support backlog in two regions.", "negative"),
        ("acme-anchor-012", "social", "2026-02-04", "Jordan Kim", "Early 2026 posts praised Acme Co. for improved battery stability and faster updates.", "positive"),
        ("acme-anchor-013", "news", "2026-03-19", "Retail Wire", "Quarterly coverage in 2026 described launch sentiment as mixed despite stronger sales.", "neutral"),
    ]
    for doc_id, source, posted_at, author, body, sentiment in curated:
        docs.append(
            Document(
                id=doc_id,
                source=source,  # type: ignore[arg-type]
                posted_at=posted_at,
                author=author,
                body=body,
                url=f"https://acme.example/{source}/{doc_id}",
                sentiment=sentiment,  # type: ignore[arg-type]
            )
        )

    # Ensure eval-linked ids always exist with stable metadata/content, even if n_docs changes.
    fixed_eval_docs = [
        (
            "acme-0369",
            "news",
            "2025-01-24",
            "TechDaily",
            "Acme Co. disclosed a negative update on support operations, with wait times rising after staffing gaps.",
            "negative",
        ),
        (
            "acme-1497",
            "news",
            "2025-01-02",
            "Retail Wire",
            "A negative news brief said customer support queues remained elevated in multiple regions.",
            "negative",
        ),
    ]
    by_id = {d.id: d for d in docs}
    for doc_id, source, posted_at, author, body, sentiment in fixed_eval_docs:
        fixed_doc = Document(
            id=doc_id,
            source=source,  # type: ignore[arg-type]
            posted_at=posted_at,
            author=author,
            body=body,
            url=f"https://acme.example/{source}/{doc_id}",
            sentiment=sentiment,  # type: ignore[arg-type]
        )
        if doc_id in by_id:
            idx = next(i for i, d in enumerate(docs) if d.id == doc_id)
            docs[idx] = fixed_doc
        else:
            docs.append(fixed_doc)
    return docs


def save_corpus(path: Path, docs: list[Document]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump([asdict(d) for d in docs], f, indent=2)
