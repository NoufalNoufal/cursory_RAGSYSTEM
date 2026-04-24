from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

SourceType = Literal["social", "news"]
SentimentType = Literal["positive", "neutral", "negative"]


@dataclass
class Document:
    id: str
    source: SourceType
    posted_at: str
    author: str
    body: str
    url: str
    sentiment: SentimentType


@dataclass
class Filters:
    source: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    sentiment: str | None = None
