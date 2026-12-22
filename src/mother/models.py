"""Config-driven model registry for Mother."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tomllib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import cache
from inspect import isawaitable
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Literal, cast
from weakref import WeakKeyDictionary

import httpx2

if TYPE_CHECKING:
    from pydantic_ai.models import Model as PydanticModel
    from pydantic_ai.settings import ModelSettings

from mother.user_agent import user_agent

ApiType = Literal["openai-responses", "openai-chat", "anthropic"]


@dataclass(frozen=True, slots=True)
class ModelEntry:
    id: str
    name: str
    api_type: ApiType
    base_url: str = ""
    api_key: str = ""
    api_key_env: str = ""
    supports_tools: bool = False
    supports_reasoning: bool = False
    supports_images: bool = False
    response_model_name: bool = False
    # Model settings are mutable mappings and therefore cannot participate in
    # the generated hash for this frozen dataclass.  ``create_pydantic_model``
    # is cached and uses ModelEntry as a cache key, so hashing this field raises
    # ``TypeError: unhashable type: 'dict'`` on every request.
    model_settings: dict[str, object] = field(default_factory=dict, hash=False)
    # Per-model remapping of Mother's canonical reasoning-effort levels to the
    # provider's own values.  Like ``model_settings`` this is a mutable mapping,
    # so it must stay out of the generated hash used by ``create_pydantic_model``.
    reasoning_effort_map: dict[str, str] = field(default_factory=dict, hash=False)


_DEFAULT_MODEL_ENTRIES: tuple[ModelEntry, ...] = ()

_VALID_API_TYPES: frozenset[str] = frozenset({"openai-responses", "openai-chat", "anthropic"})
_REASONING_EFFORT_LEVELS: frozenset[str] = frozenset({"none", "low", "medium", "high", "xhigh"})
_REASONING_EFFORT_MAP_ALIASES: dict[str, str] = {"off": "none"}
_DEFAULT_CONFIG_FILE = Path.home() / ".config" / "mother" / "config.toml"
_DEFAULT_KEYS_FILE = Path.home() / ".config" / "mother" / "keys.json"

# pydantic-ai 2.56+ requests OpenAI prompt-cache diagnostics by default for models it
# detects as GPT-5.6 or later, forwarding the previous response id as
# ``prompt_cache_options.comparison_response_id``. OpenAI-compatible gateways are not
# required to accept that field: Azure caps it at 64 characters and OpenRouter rejects it
# outright, so a gateway that returns longer response ids fails the request. Opt out by
# default for Responses models; a per-model ``model_settings`` override can turn it back
# on for endpoints that support it.
_OPENAI_RESPONSES_DEFAULT_SETTINGS: ModelSettings = cast(
    "ModelSettings", cast(object, {"openai_prompt_cache_diagnostics": False})
)

logger = logging.getLogger(__name__)
_MODEL_CACHE_LOCK = RLock()
_MODEL_CACHE: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[ModelEntry, str], PydanticModel]
] = WeakKeyDictionary()


def default_model_entries() -> list[ModelEntry]:
    """Return built-in example model entries used as sane defaults."""
    return list(_DEFAULT_MODEL_ENTRIES)


def fallback_model_entry(model_id: str) -> ModelEntry:
    """Return a minimal fallback entry for ad-hoc model ids."""
    return ModelEntry(
        id=model_id,
        name=model_id,
        api_type="openai-responses",
    )


def _required_str(raw_entry: dict[str, object], key: str) -> str:
    value = raw_entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Model config field {key!r} must be a non-empty string.")
    return value.strip()


def _optional_str(raw_entry: dict[str, object], key: str) -> str:
    value = raw_entry.get(key, "")
    if not isinstance(value, str):
        raise ValueError(f"Model config field {key!r} must be a string.")
    return value.strip()


def _optional_bool(raw_entry: dict[str, object], key: str) -> bool:
    value = raw_entry.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"Model config field {key!r} must be a boolean.")
    return value


def _optional_model_settings(raw_entry: dict[str, object]) -> dict[str, object]:
    value = raw_entry.get("model_settings", {})
    if not isinstance(value, dict):
        raise ValueError("Model config field 'model_settings' must be a table.")
    raw_settings = cast(dict[object, object], value)
    if not all(isinstance(key, str) for key in raw_settings):
        raise ValueError("Model config field 'model_settings' must be a table.")
    return {key: setting for key, setting in raw_settings.items() if isinstance(key, str)}


def _optional_reasoning_effort_map(raw_entry: dict[str, object], model_id: str) -> dict[str, str]:
    """Parse a model's ``reasoning_effort_map`` inline table.

    Keys are Mother's canonical reasoning-effort levels (``off`` is accepted as
    an alias for ``none``) and values are the provider's own effort strings. An
    empty value marks a level as having no provider equivalent, so the effort
    option is omitted from the request.
    """
    value = raw_entry.get("reasoning_effort_map", {})
    if not isinstance(value, dict):
        raise ValueError("Model config field 'reasoning_effort_map' must be a table.")
    raw_mapping = cast(dict[object, object], value)
    mapping: dict[str, str] = {}
    for raw_key, raw_value in raw_mapping.items():
        if not isinstance(raw_key, str) or not isinstance(raw_value, str):
            raise ValueError(
                "Model config field 'reasoning_effort_map' must map strings to strings."
            )
        normalized_key = raw_key.strip().lower()
        key = _REASONING_EFFORT_MAP_ALIASES.get(normalized_key, normalized_key)
        if key not in _REASONING_EFFORT_LEVELS:
            valid_values = ", ".join(sorted(_REASONING_EFFORT_LEVELS))
            detail = f"Invalid reasoning_effort_map key {raw_key!r} for model {model_id!r}."
            expected = f"Expected one of: {valid_values}"
            raise ValueError(f"{detail} {expected}")
        mapping[key] = raw_value.strip()
    return mapping


def load_model_entries(toml_data: dict[str, object]) -> list[ModelEntry]:
    """Parse ``[[models]]`` entries from TOML data."""
    raw_models = toml_data.get("models")
    if raw_models is None:
        return default_model_entries()
    if not isinstance(raw_models, list):
        raise ValueError("Config field 'models' must be an array of tables.")
    if not raw_models:
        return default_model_entries()

    entries: list[ModelEntry] = []
    seen_ids: set[str] = set()
    for raw_item in cast(list[object], raw_models):
        if not isinstance(raw_item, dict):
            raise ValueError("Each [[models]] entry must be a table.")
        raw_entry = cast(dict[str, object], raw_item)
        model_id = _required_str(raw_entry, "id")
        if model_id in seen_ids:
            raise ValueError(f"Duplicate model id {model_id!r} in config.")
        seen_ids.add(model_id)

        api_type_raw = _required_str(raw_entry, "api_type")
        if api_type_raw not in _VALID_API_TYPES:
            valid_values = ", ".join(sorted(_VALID_API_TYPES))
            raise ValueError(
                f"Invalid api_type {api_type_raw!r} for model {model_id!r}. Expected one of: {valid_values}"
            )

        entries.append(
            ModelEntry(
                id=model_id,
                name=_required_str(raw_entry, "name"),
                api_type=cast(ApiType, api_type_raw),
                base_url=_optional_str(raw_entry, "base_url"),
                api_key=_optional_str(raw_entry, "api_key"),
                api_key_env=_optional_str(raw_entry, "api_key_env"),
                supports_tools=_optional_bool(raw_entry, "supports_tools"),
                supports_reasoning=_optional_bool(raw_entry, "supports_reasoning"),
                supports_images=_optional_bool(raw_entry, "supports_images"),
                response_model_name=_optional_bool(raw_entry, "response_model_name"),
                model_settings=_optional_model_settings(raw_entry),
                reasoning_effort_map=_optional_reasoning_effort_map(raw_entry, model_id),
            )
        )
    return entries


@cache
def load_key_aliases(path: Path | None = None) -> dict[str, str]:
    """Load named API keys from ``keys.json``."""
    resolved = path or _DEFAULT_KEYS_FILE
    if not resolved.exists():
        return {}
    with resolved.open(encoding="utf-8") as handle:
        raw_data = cast(object, json.load(handle))
    if not isinstance(raw_data, dict):
        raise ValueError("keys.json must contain a JSON object of key names to secret strings.")

    raw_mapping = cast(dict[object, object], raw_data)
    aliases: dict[str, str] = {}
    for raw_key, raw_value in raw_mapping.items():
        if not isinstance(raw_key, str) or not isinstance(raw_value, str):
            raise ValueError("keys.json keys and values must both be strings.")
        aliases[raw_key] = raw_value
    return aliases


def resolve_api_key(entry: ModelEntry) -> str:
    """Resolve the configured API key for a model entry."""
    if entry.api_key:
        aliases = load_key_aliases()
        return aliases.get(entry.api_key, entry.api_key)
    if entry.api_key_env:
        return os.environ.get(entry.api_key_env, "")
    return ""


async def _stamp_user_agent(request: httpx2.Request) -> None:
    """Replace the SDK's own User-Agent with Mother's identification.

    The OpenAI and Anthropic SDKs write ``AsyncOpenAI/Python <version>`` (or the
    Anthropic equivalent) as a request header, which overrides any header set on
    the HTTP client itself.  A request event hook is the one place the value can
    still be rewritten, so gateways see ``mother/<version>`` and can attribute
    traffic to this harness and release (LiteLLM's ``harness`` label).
    """
    request.headers["User-Agent"] = user_agent()


# Event hooks are copied by httpx on client construction, so one tuple is shared.
_REQUEST_HOOKS: dict[str, list[Callable[[httpx2.Request], Awaitable[None]]]] = {
    "request": [_stamp_user_agent]
}


def _build_http_client(ca_bundle_path: str) -> httpx2.AsyncClient:
    """Build the HTTP client every provider shares for one model instance."""
    normalized_ca_bundle_path = ca_bundle_path.strip()
    if not normalized_ca_bundle_path:
        return httpx2.AsyncClient(event_hooks=_REQUEST_HOOKS)

    from mother.tools.web_common import build_ssl_context

    return httpx2.AsyncClient(
        verify=build_ssl_context(normalized_ca_bundle_path),
        event_hooks=_REQUEST_HOOKS,
    )


_HTTP_CLIENT_MISMATCH_HINT = (
    "The provider SDK rejected Mother's httpx2 HTTP client. This means the installed "
    "pydantic-ai-slim, anthropic, or openai package is too old: releases before "
    "httpx2 support still expect an httpx client and cannot share the client Mother "
    "builds. Upgrade the environment (for example `uv sync --upgrade` in a "
    "checkout, or reinstall Mother so its dependency floors apply)."
)


def _provider_model(
    entry: ModelEntry, api_key: str | None, base_url: str | None, http_client: httpx2.AsyncClient
) -> PydanticModel:
    """Instantiate the pydantic-ai model and provider for one registry entry."""
    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.openai import OpenAIProvider

    if entry.api_type == "openai-responses":
        provider = OpenAIProvider(base_url=base_url, api_key=api_key, http_client=http_client)
        return OpenAIResponsesModel(
            entry.name,
            provider=provider,
            settings=_OPENAI_RESPONSES_DEFAULT_SETTINGS,
        )
    if entry.api_type == "openai-chat":
        provider = OpenAIProvider(base_url=base_url, api_key=api_key, http_client=http_client)
        return OpenAIChatModel(entry.name, provider=provider)

    provider = AnthropicProvider(base_url=base_url, api_key=api_key, http_client=http_client)
    return AnthropicModel(entry.name, provider=provider)


def _build_pydantic_model(entry: ModelEntry, ca_bundle_path: str) -> PydanticModel:
    """Create a pydantic-ai model instance for a registry entry."""
    api_key = resolve_api_key(entry) or None
    base_url = entry.base_url or None
    http_client = _build_http_client(ca_bundle_path)

    try:
        return _provider_model(entry, api_key, base_url, http_client)
    except TypeError as error:
        # Older anthropic/openai releases type-check the passed client against
        # httpx instead of httpx2 and raise a bare TypeError with no guidance.
        if "http_client" not in str(error):
            raise
        raise RuntimeError(_HTTP_CLIENT_MISMATCH_HINT) from error


def create_pydantic_model(entry: ModelEntry, ca_bundle_path: str = "") -> PydanticModel:
    """Return a model cached only for the currently running event loop.

    Async provider clients retain loop-bound transport state, so sharing a cached
    model between Mother's per-request event loops can make a later request use a
    transport whose loop has already closed. Calls made outside an event loop are
    intentionally uncached.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return _build_pydantic_model(entry, ca_bundle_path)

    key = (entry, ca_bundle_path)
    with _MODEL_CACHE_LOCK:
        models = _MODEL_CACHE.setdefault(loop, {})
        model = models.get(key)
        if model is None:
            model = _build_pydantic_model(entry, ca_bundle_path)
            models[key] = model
        return model


async def close_cached_models_for_current_loop() -> None:
    """Close provider clients cached for this request's event loop."""
    loop = asyncio.get_running_loop()
    with _MODEL_CACHE_LOCK:
        models = _MODEL_CACHE.pop(loop, {})

    closed_clients: set[int] = set()
    for model in models.values():
        provider = getattr(model, "provider", None)
        client = getattr(provider, "client", None)
        close = getattr(client, "close", None)
        if not callable(close) or id(client) in closed_clients:
            continue
        closed_clients.add(id(client))
        try:
            result = close()
            if isawaitable(result):
                _ = await cast(Awaitable[object], result)
        except Exception:
            logger.exception("Failed to close model HTTP client")


def find_model_entry(model_id: str, entries: list[ModelEntry]) -> ModelEntry | None:
    """Return the configured entry for a model id, if present."""
    for entry in entries:
        if entry.id == model_id:
            return entry
    return None


def resolve_model_entry(model_id: str, entries: list[ModelEntry]) -> ModelEntry:
    """Return the configured entry or a minimal fallback entry."""
    return find_model_entry(model_id, entries) or fallback_model_entry(model_id)


def get_model_entry(model_id: str, entries: list[ModelEntry] | None = None) -> ModelEntry | None:
    """Look up a model entry by id."""
    source_entries = entries if entries is not None else get_all_entries()
    return find_model_entry(model_id, source_entries)


def get_all_entries(path: Path | None = None) -> list[ModelEntry]:
    """Load all configured model entries from Mother's config."""
    resolved = path or _DEFAULT_CONFIG_FILE
    if not resolved.exists():
        return default_model_entries()
    with resolved.open("rb") as handle:
        data = tomllib.load(handle)
    return load_model_entries(cast(dict[str, object], data))
