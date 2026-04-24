from __future__ import annotations

from functools import lru_cache

import google.generativeai as genai

from app.config import GEMINI_API_KEY, GEMINI_MODEL


@lru_cache(maxsize=1)
def _available_generate_models() -> list[str]:
    if not GEMINI_API_KEY:
        return []
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        names: list[str] = []
        for model in genai.list_models():
            methods = getattr(model, "supported_generation_methods", []) or []
            if "generateContent" in methods:
                names.append(model.name.replace("models/", ""))
        return names
    except Exception:
        return []


def resolve_model_name(preferred: str | None = None) -> str:
    preferred_name = (preferred or GEMINI_MODEL).replace("models/", "")
    available = _available_generate_models()
    if not available:
        return preferred_name
    if preferred_name in available:
        return preferred_name

    candidates = [
        preferred_name,
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-1.5-pro",
    ]
    for cand in candidates:
        if cand in available:
            return cand
    for model_name in available:
        if "flash" in model_name:
            return model_name
    return available[0]


def generate_text(prompt: str, preferred_model: str | None = None) -> str | None:
    if not GEMINI_API_KEY:
        return None
    genai.configure(api_key=GEMINI_API_KEY)

    first_model = resolve_model_name(preferred_model)
    attempts = [first_model]
    for alt in _available_generate_models():
        if alt not in attempts:
            attempts.append(alt)

    for model_name in attempts[:4]:
        try:
            model = genai.GenerativeModel(model_name)
            resp = model.generate_content(prompt)
            text = (resp.text or "").strip()
            if text:
                return text
        except Exception:
            continue
    return None
