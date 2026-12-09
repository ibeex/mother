"""Non-interactive (headless) prompt execution for Mother."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from mother.app_session import AppSession
from mother.config import MotherConfig
from mother.interrupts import UserInterruptedError
from mother.models import close_cached_models_for_current_loop
from mother.runtime import (
    ChatRuntime,
    RuntimePartialRunError,
    RuntimeResponse,
    RuntimeToolEvent,
)
from mother.session import SessionManager


@dataclass(frozen=True, slots=True)
class HeadlessOutcome:
    """Result of one non-interactive prompt turn."""

    text: str | None = None
    error: str | None = None
    exit_code: int = 0


def read_piped_prompt() -> str | None:
    """Return text piped to stdin, or ``None`` when stdin is interactive or empty."""
    if sys.stdin.isatty():
        return None
    try:
        content = sys.stdin.read()
    except (OSError, ValueError):
        return None
    stripped = content.strip()
    return stripped or None


def combine_prompt_with_stdin(prompt: str | None, piped_prompt: str | None) -> str | None:
    """Merge an explicit prompt argument with piped stdin text.

    A prompt argument wins when nothing is piped; piped text becomes the prompt
    when no argument is given; both are combined so that
    ``cat notes.txt | mother "summarize this"`` works as expected.
    """
    argument = prompt.strip() if prompt is not None else ""
    if not argument:
        return piped_prompt
    if piped_prompt is None:
        return prompt
    return f"{prompt}\n\n{piped_prompt}"


@contextmanager
def _headless_banner_environment(verbose: bool) -> Generator[None]:
    """Hide pydantic-ai's startup banner unless verbose output is requested."""
    if verbose:
        yield
        return

    previous = os.environ.get("PYDANTIC_AI_NO_BANNER")
    os.environ["PYDANTIC_AI_NO_BANNER"] = "1"
    try:
        yield
    finally:
        if previous is None:
            _ = os.environ.pop("PYDANTIC_AI_NO_BANNER", None)
        else:
            os.environ["PYDANTIC_AI_NO_BANNER"] = previous


def _log_tool_event(event: RuntimeToolEvent) -> None:
    """Write optional tool progress to stderr during verbose headless runs."""
    status = "finished" if event.phase == "finished" else "started"
    print(f"[tool] {event.tool_name} {status}", file=sys.stderr)


async def _run_prompt(
    session: AppSession,
    prompt: str,
    *,
    verbose: bool,
) -> RuntimeResponse:
    tools = session.enabled_tools()
    system_prompt = session.build_system_prompt(tools)
    session.record_prompt_context(
        user_text=prompt,
        prompt_text=prompt,
        system_prompt=system_prompt,
        tool_names=session.tool_names(tools),
        attachment_paths=[],
    )
    runtime = ChatRuntime(
        session.current_model_entry,
        ca_bundle_path=session.config.ca_bundle_path,
    )
    return await runtime.run_stream(
        prompt_text=prompt,
        system_prompt=system_prompt,
        message_history=session.conversation_state.message_history,
        attachments=[],
        tools=tools,
        model_settings=session.reasoning_options(),
        tool_call_limit=session.tool_call_limit(),
        on_tool_event=_log_tool_event if verbose else None,
    )


def run_headless(
    config: MotherConfig,
    prompt: str,
    *,
    session_manager: SessionManager | None = None,
    loaded_session: bool = False,
    verbose: bool = False,
) -> HeadlessOutcome:
    """Process one prompt without starting the TUI and return its answer."""
    session = AppSession(
        config,
        session_manager=session_manager,
        loaded_session=loaded_session,
    )
    session.record_session_message("user", prompt)

    try:
        with _headless_banner_environment(verbose):
            response = asyncio.run(_run_prompt_with_cleanup(session, prompt, verbose=verbose))
    except UserInterruptedError:
        return HeadlessOutcome(error="Interrupted.", exit_code=130)
    except RuntimePartialRunError as exc:
        return HeadlessOutcome(error=f"Error: {exc.cause}", exit_code=1)
    except Exception as exc:
        return HeadlessOutcome(error=f"Error: {exc}", exit_code=1)

    session.conversation_state.append_transcript_turn(prompt, response.text)
    session.record_session_message("assistant", response.text)
    session.record_session_event("turn_usage", response.usage.to_event_details())
    return HeadlessOutcome(text=response.text)


async def _run_prompt_with_cleanup(
    session: AppSession,
    prompt: str,
    *,
    verbose: bool,
) -> RuntimeResponse:
    try:
        return await _run_prompt(session, prompt, verbose=verbose)
    finally:
        await close_cached_models_for_current_loop()
