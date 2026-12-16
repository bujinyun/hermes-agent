"""MiniMax provider profiles (international, China, OAuth).

Default routes use anthropic_messages (base URLs end in /anthropic). Users can
opt MiniMax-M3 / M4 / M3.1-Flash into the OpenAI-compatible https://api.minimax.io/v1 route,
which needs MiniMax-specific reasoning controls in extra_body.
"""

import re
from typing import Any
from urllib.parse import urlparse

from providers import register_provider
from providers.base import ProviderProfile


# LOCAL PATCH #local-minimax-m3-floor: MiniMax's /v1/models keeps listing below-M3 ids
# (M2.7 / M2.5 / M2.1 / M2 ... retired); the picker only offers M3 and newer.
# Mirrors the static table trim in hermes_cli/models_catalog_static.py (same marker).
_MINIMAX_BELOW_M3_RE = re.compile(r"^minimax[-/]?m(\d+)", re.IGNORECASE)


def _is_below_m3(model_id: str) -> bool:
    m = _MINIMAX_BELOW_M3_RE.match(str(model_id or "").strip())
    return bool(m) and int(m.group(1)) < 3


def _is_minimax_global_openai_base_url(base_url: str | None) -> bool:
    parsed = urlparse(str(base_url or "").strip())
    return (parsed.hostname or "").lower() == "api.minimax.io" and parsed.path.rstrip("/").lower() == "/v1"


class MiniMaxProfile(ProviderProfile):
    """MiniMax — M3 OpenAI-compatible reasoning controls."""

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0,
    ) -> list[str] | None:
        """LOCAL PATCH #local-minimax-m3-floor: drop below-M3 ids from the live catalog."""
        ids = super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)
        if ids is None:
            return None
        return [m for m in ids if not _is_below_m3(m)]

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None,
        base_url: str | None = None, **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """M3 on api.minimax.io/v1 keeps thinking inline unless ``reasoning_split``
        is sent; effort levels only select adaptive vs disabled ``thinking``."""
        name = str(model or "").strip().lower().removeprefix("minimax/")
        if not _is_minimax_global_openai_base_url(base_url) or name not in {"minimax-m3", "minimax-m4", "minimax-m3.1-flash"}:
            return {}, {}
        extra_body: dict[str, Any] = {"reasoning_split": True}
        # M4 and M3.1-Flash always think and 400 on ``disabled``.
        if name == "minimax-m3" and isinstance(reasoning_config, dict) and reasoning_config.get("enabled") is False:
            extra_body["thinking"] = {"type": "disabled"}
        elif reasoning_config is not None:
            extra_body["thinking"] = {"type": "adaptive"}
        return extra_body, {}


minimax = MiniMaxProfile(
    name="minimax", aliases=("mini-max",), api_mode="anthropic_messages", env_vars=("MINIMAX_API_KEY",),
    base_url="https://api.minimax.io/anthropic", auth_type="api_key", default_aux_model="MiniMax-M3",
)

minimax_cn = MiniMaxProfile(
    name="minimax-cn", aliases=("minimax-china", "minimax_cn"), api_mode="anthropic_messages",
    env_vars=("MINIMAX_CN_API_KEY",), base_url="https://api.minimaxi.com/anthropic", auth_type="api_key",
    default_aux_model="MiniMax-M3",
)

minimax_oauth = MiniMaxProfile(
    name="minimax-oauth", aliases=("minimax_oauth", "minimax-portal", "minimax-global", "minimax-oauth-io"), api_mode="anthropic_messages",
    display_name="MiniMax (OAuth)", description="MiniMax via OAuth browser flow — no API key required",
    signup_url="https://api.minimax.io/",
    env_vars=(),  # OAuth — tokens in auth.json, not env
    base_url="https://api.minimax.io/anthropic", auth_type="oauth_external", default_aux_model="MiniMax-M2.7",
)

register_provider(minimax)
register_provider(minimax_cn)
register_provider(minimax_oauth)
