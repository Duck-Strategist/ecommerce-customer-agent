"""Loader for externalized versioned prompts and approved fixed templates."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

_PROMPTS_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class PromptBundle:
    """Versioned prompt and template registry loaded from ``prompts/``."""

    version: str
    router_prompt: str
    order_agent_prompt: str
    presales_agent_prompt: str
    rolling_summary_prompt: str
    low_risk_templates: dict[str, str]
    safe_fallbacks: dict[str, str]


@lru_cache(maxsize=1)
def load_prompts() -> PromptBundle:
    """Load versioned Markdown prompts and approved fallback templates from disk."""
    templates_raw: dict[str, Any] = json.loads(
        (_PROMPTS_DIR / "templates_v1.json").read_text(encoding="utf-8")
    )
    return PromptBundle(
        version=str(templates_raw["version"]),
        router_prompt=(_PROMPTS_DIR / "router_v1.md").read_text(encoding="utf-8").strip(),
        order_agent_prompt=(_PROMPTS_DIR / "order_agent_v1.md").read_text(encoding="utf-8").strip(),
        presales_agent_prompt=(_PROMPTS_DIR / "presales_agent_v1.md")
        .read_text(encoding="utf-8")
        .strip(),
        rolling_summary_prompt=(_PROMPTS_DIR / "rolling_summary_v1.md")
        .read_text(encoding="utf-8")
        .strip(),
        low_risk_templates={
            str(k): str(v) for k, v in dict(templates_raw["low_risk_templates"]).items()
        },
        safe_fallbacks={str(k): str(v) for k, v in dict(templates_raw["safe_fallbacks"]).items()},
    )
