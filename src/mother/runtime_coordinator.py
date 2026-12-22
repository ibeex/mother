"""Runtime request and council orchestration helpers for MotherApp."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from queue import Queue
from typing import TYPE_CHECKING, TypeVar, cast

from mother.app_session import AppSession
from mother.council import CouncilProgressUpdate, CouncilResult, CouncilRunner
from mother.deep_research import DeepResearchRunner, PendingDeepResearch, is_research_approval
from mother.help import build_help_prompt
from mother.interrupts import UserInterruptedError
from mother.models import ModelEntry, close_cached_models_for_current_loop
from mother.runtime import (
    TUI_STREAM_UPDATE_INTERVAL_SECONDS,
    ChatRuntime,
    RuntimePartialRunError,
    RuntimeRecoveryEvent,
    RuntimeToolEvent,
)
from mother.runtime_presentation import RuntimePresentationController
from mother.stats import TurnUsage
from mother.tools.bash_guard import BashGuardDecision
from mother.widgets import Response, ThinkingOutput

if TYPE_CHECKING:
    from pydantic_ai import Tool

logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class RuntimeCoordinatorCallbacks:
    """Explicit callbacks and state used by runtime request orchestration."""

    app_session: AppSession
    runtime_presentation: RuntimePresentationController
    call_from_thread: Callable[..., object]
    update_response_output: Callable[[Response, str], object]
    start_response_waiting_animation: Callable[[Response, str | None], None]
    set_response_waiting_message: Callable[[Response, str], None]
    start_thinking_output: Callable[[ThinkingOutput], None]
    update_thinking_output: Callable[[ThinkingOutput, str], None]
    finish_thinking_output: Callable[[ThinkingOutput], None]
    show_council_trace: Callable[[CouncilResult], None]
    handle_runtime_tool_event: Callable[[RuntimeToolEvent], None]
    apply_turn_usage: Callable[[TurnUsage], None]
    disable_agent_mode_unsupported: Callable[[], None]
    show_bash_approval: Callable[[BashGuardDecision, Callable[[bool], None]], None]


@dataclass(slots=True)
class _RuntimeStreamState:
    """Track mutable state for one streamed runtime request."""

    response: Response
    thinking_output: ThinkingOutput | None
    visible_text: str = ""
    thinking_text: str = ""
    thinking_streaming: bool = False
    blocked_bash_notice: str | None = None
    tool_limit_recovery_announced: bool = False


class RuntimeCoordinator:
    """Own async runtime and council request orchestration outside the UI shell."""

    def __init__(self, callbacks: RuntimeCoordinatorCallbacks) -> None:
        self.callbacks: RuntimeCoordinatorCallbacks = callbacks
        self._active_runtime_loop: asyncio.AbstractEventLoop | None = None
        self._active_runtime_task: asyncio.Task[object] | None = None

    def has_active_request(self) -> bool:
        """Return whether a runtime or council request task is currently active."""
        return self._active_runtime_task is not None and not self._active_runtime_task.done()

    def interrupt_active_request(self) -> None:
        """Cancel the active runtime request from the main thread if one is running."""
        loop = self._active_runtime_loop
        task = self._active_runtime_task
        if loop is None or task is None or task.done():
            return
        _ = loop.call_soon_threadsafe(task.cancel)

    @staticmethod
    def _blocked_bash_clipboard_notice(event: RuntimeToolEvent) -> str | None:
        """Return a deterministic user-facing notice for blocked bash commands."""
        if event.phase != "finished" or event.tool_name != "bash":
            return None

        output = event.output or ""
        if "bash guard blocked this command. It was not executed." not in output:
            return None
        if "The exact command has been copied to the clipboard." not in output:
            return None

        return (
            "Note: the exact blocked command is already in your clipboard. "
            "Review it, then either paste it into a separate shell, or run it here with "
            "`!<command>` to include the output in chat context or `!!<command>` to exclude it."
        )

    @staticmethod
    def _append_notice_if_missing(text: str, notice: str) -> str:
        """Append a notice unless the response already mentions the clipboard."""
        stripped = text.rstrip()
        if "clipboard" in stripped.casefold():
            return stripped
        if not stripped:
            return notice
        return f"{stripped}\n\n{notice}"

    @staticmethod
    def _tool_limit_recovery_waiting_message() -> str:
        """Return the animated waiting-line message shown during text-only recovery."""
        return "Recovering after tool-call limit · finishing without more tools"

    @staticmethod
    def _tool_limit_recovery_notice() -> str:
        """Return a visible note for standard agent-mode text-only recovery."""
        return (
            "_Note: standard agent mode hit the one-tool-per-turn limit, so this reply was "
            "finished without additional tool calls. Ask me to continue if you want the next "
            "inspection step._"
        )

    @classmethod
    def _append_tool_limit_recovery_notice_if_missing(cls, text: str) -> str:
        """Append a visible recovery note unless the response already says so."""
        stripped = text.rstrip()
        lowered = stripped.casefold()
        if "one-tool-per-turn" in lowered or "tool-call limit" in lowered:
            return stripped
        notice = cls._tool_limit_recovery_notice()
        if not stripped:
            return notice
        return f"{stripped}\n\n{notice}"

    @staticmethod
    def _format_interrupted_output(partial_output: str = "") -> str:
        """Format the user-facing interruption notice, preserving partial output."""
        body = partial_output.rstrip()
        if body:
            return f"{body}\n\n_Interrupted by user._"
        return "_Interrupted by user._"

    def _runtime_on_text_update(self, stream_state: _RuntimeStreamState, text: str) -> None:
        """Handle streamed visible-text updates for a runtime request."""
        if (
            stream_state.thinking_output is not None
            and stream_state.thinking_streaming
            and text != stream_state.visible_text
        ):
            _ = self.callbacks.call_from_thread(
                self.callbacks.finish_thinking_output,
                stream_state.thinking_output,
            )
            stream_state.thinking_streaming = False
        stream_state.visible_text = text
        _ = self.callbacks.call_from_thread(
            self.callbacks.update_response_output,
            stream_state.response,
            stream_state.visible_text,
        )

    def _runtime_on_thinking_update(
        self,
        stream_state: _RuntimeStreamState,
        text: str,
    ) -> None:
        """Handle streamed reasoning/thinking updates for a runtime request."""
        if stream_state.thinking_output is None:
            return
        stream_state.thinking_text = text
        if not stream_state.thinking_streaming:
            _ = self.callbacks.call_from_thread(
                self.callbacks.start_thinking_output,
                stream_state.thinking_output,
            )
            stream_state.thinking_streaming = True
        _ = self.callbacks.call_from_thread(
            self.callbacks.update_thinking_output,
            stream_state.thinking_output,
            stream_state.thinking_text,
        )

    def _runtime_on_tool_event(
        self,
        stream_state: _RuntimeStreamState,
        event: RuntimeToolEvent,
    ) -> None:
        """Handle tool events emitted while a runtime request is running."""
        if stream_state.blocked_bash_notice is None:
            stream_state.blocked_bash_notice = self._blocked_bash_clipboard_notice(event)
        self.callbacks.handle_runtime_tool_event(event)

    def _announce_tool_limit_recovery(
        self,
        stream_state: _RuntimeStreamState,
        *,
        tool_call_limit: int | None,
    ) -> None:
        """Show visible in-turn UI state when standard agent mode recovers text-only."""
        if stream_state.tool_limit_recovery_announced:
            return
        stream_state.tool_limit_recovery_announced = True
        session = self.callbacks.app_session
        _ = self.callbacks.call_from_thread(
            self.callbacks.set_response_waiting_message,
            stream_state.response,
            self._tool_limit_recovery_waiting_message(),
        )
        _ = self.callbacks.call_from_thread(
            self.callbacks.runtime_presentation.show_tool_limit_recovery,
            tool_call_limit,
            session.runtime_mode(),
            session.agent_profile,
        )

    def _runtime_on_recovery_event(
        self,
        stream_state: _RuntimeStreamState,
        event: RuntimeRecoveryEvent,
    ) -> None:
        """Handle recovery events emitted while a runtime request is running."""
        self._announce_tool_limit_recovery(
            stream_state,
            tool_call_limit=event.tool_call_limit,
        )

    def _finish_runtime_thinking_if_needed(self, stream_state: _RuntimeStreamState) -> None:
        """Finalize any in-progress thinking widget stream."""
        if not stream_state.thinking_streaming or stream_state.thinking_output is None:
            return
        _ = self.callbacks.call_from_thread(
            self.callbacks.finish_thinking_output,
            stream_state.thinking_output,
        )
        stream_state.thinking_streaming = False

    def _show_error(self, response: Response, error_text: str) -> None:
        """Display an error in the response widget and reset its state."""
        _ = self.callbacks.call_from_thread(
            self.callbacks.update_response_output, response, error_text
        )
        _ = self.callbacks.call_from_thread(response.stop_stream)
        _ = self.callbacks.call_from_thread(response.reset_state, error_text)

    async def run_runtime_request(
        self,
        prompt: str,
        response: Response,
        system: str,
        tools: list[Tool[None]],
        attachments: list[Path],
        thinking_output: ThinkingOutput | None,
    ) -> str | None:
        """Run one chat runtime request and coordinate streamed UI/state updates."""
        session = self.callbacks.app_session
        model_entry = session.current_model_entry
        runtime = ChatRuntime(
            model_entry,
            ca_bundle_path=session.config.ca_bundle_path,
            stream_update_interval_seconds=TUI_STREAM_UPDATE_INTERVAL_SECONDS,
        )
        stream_state = _RuntimeStreamState(response, thinking_output)

        try:
            runtime_response = await runtime.run_stream(
                prompt_text=prompt,
                system_prompt=system,
                message_history=session.conversation_state.message_history,
                attachments=attachments,
                tools=tools,
                model_settings=session.reasoning_options(),
                tool_call_limit=session.tool_call_limit(),
                on_text_update=partial(self._runtime_on_text_update, stream_state),
                on_thinking_update=(
                    partial(self._runtime_on_thinking_update, stream_state)
                    if thinking_output is not None
                    else None
                ),
                on_tool_event=partial(self._runtime_on_tool_event, stream_state),
                on_recovery_event=partial(self._runtime_on_recovery_event, stream_state),
            )
        except UserInterruptedError as exc:
            self._finish_runtime_thinking_if_needed(stream_state)
            interrupted_text = self._format_interrupted_output(
                stream_state.visible_text or exc.partial_output
            )
            self._show_error(response, interrupted_text)
            session.record_session_event("turn_interrupted", {"agent_mode": session.agent_mode})
            return None
        except RuntimePartialRunError as exc:
            self._finish_runtime_thinking_if_needed(stream_state)
            session.conversation_state.message_history = list(exc.partial_messages)
            self._show_error(response, f"**Error:** {exc.cause}")
            logger.exception(
                "Runtime request preserved partial history after failure for model %s",
                model_entry.id,
            )
            return None
        except Exception as exc:
            self._finish_runtime_thinking_if_needed(stream_state)
            self._show_error(response, f"**Error:** {exc}")
            logger.exception(
                "Runtime request failed for model %s (tools=%s attachments=%d)",
                model_entry.id,
                [tool.name for tool in tools],
                len(attachments),
            )
            return None

        self._finish_runtime_thinking_if_needed(stream_state)

        if runtime_response.tool_limit_recovery_used:
            self._announce_tool_limit_recovery(
                stream_state,
                tool_call_limit=session.tool_call_limit(),
            )

        final_text = runtime_response.text
        if runtime_response.tool_limit_recovery_used:
            final_text = self._append_tool_limit_recovery_notice_if_missing(final_text)
        if stream_state.blocked_bash_notice is not None:
            final_text = self._append_notice_if_missing(
                final_text,
                stream_state.blocked_bash_notice,
            )

        if (
            final_text != stream_state.visible_text
            or self.callbacks.runtime_presentation.has_waiting_animation(response)
        ):
            stream_state.visible_text = final_text
            _ = self.callbacks.call_from_thread(
                self.callbacks.update_response_output,
                response,
                stream_state.visible_text,
            )

        _ = self.callbacks.call_from_thread(response.stop_stream)
        session.conversation_state.message_history = list(runtime_response.all_messages)
        _ = self.callbacks.call_from_thread(response.reset_state, stream_state.visible_text)
        if runtime_response.tool_limit_recovery_used:
            session.record_session_event(
                "tool_limit_recovery",
                {
                    "strategy": "text_only",
                    "model": model_entry.id,
                    "mode": session.runtime_mode(),
                    "profile": session.agent_profile,
                    "tool_call_limit": session.tool_call_limit(),
                    "tool_calls_started": runtime_response.usage.tool_calls_started,
                    "tool_calls_finished": runtime_response.usage.tool_calls_finished,
                },
            )
        session.record_session_event("turn_usage", runtime_response.usage.to_event_details())
        _ = self.callbacks.call_from_thread(self.callbacks.apply_turn_usage, runtime_response.usage)
        if tools and not runtime_response.agent_mode_used:
            _ = self.callbacks.call_from_thread(self.callbacks.disable_agent_mode_unsupported)
        return stream_state.visible_text

    async def run_deep_research_request(
        self,
        prompt: str,
        user_text: str,
        response: Response,
        tools: list[Tool[None]],
    ) -> str | None:
        """Run Mother-specific deep research: plan first, then approved execution."""
        session = self.callbacks.app_session
        runner = DeepResearchRunner(
            session.current_model_entry,
            base_system_prompt=session.config.system_prompt,
            ca_bundle_path=session.config.ca_bundle_path,
            model_settings=session.reasoning_options(),
        )
        stream_state = _RuntimeStreamState(response, None)

        def on_progress(message: str) -> None:
            _ = self.callbacks.call_from_thread(
                self.callbacks.set_response_waiting_message,
                response,
                message,
            )

        try:
            pending = session.pending_deep_research
            if pending is None:
                on_progress("Deep research · planning")
                plan_response = await runner.create_plan(
                    prompt,
                    message_history=session.conversation_state.message_history,
                    on_text_update=partial(self._runtime_on_text_update, stream_state),
                )
                session.pending_deep_research = PendingDeepResearch(
                    question=prompt,
                    plan=plan_response.text,
                )
                session.conversation_state.message_history = list(plan_response.all_messages)
                session.record_session_event(
                    "deep_research_plan_created",
                    {"question": prompt, "model": session.current_model_entry.id},
                )
                _ = self.callbacks.call_from_thread(
                    self.callbacks.apply_turn_usage, plan_response.usage
                )
                session.record_session_event("turn_usage", plan_response.usage.to_event_details())
                session.conversation_state.append_transcript_turn(user_text, plan_response.text)
                final_text = plan_response.text
            else:
                approved = is_research_approval(user_text)
                if not approved:
                    on_progress("Deep research · checking approval")
                    approval_response = await runner.classify_plan_reply(pending, user_text)
                    approved = approval_response.text.strip().upper().startswith("APPROVE")
                    session.record_session_event(
                        "deep_research_approval_classified",
                        {
                            "question": pending.question,
                            "decision": "approve" if approved else "revise",
                            "model": session.current_model_entry.id,
                        },
                    )
                    session.record_session_event(
                        "turn_usage", approval_response.usage.to_event_details()
                    )
                    _ = self.callbacks.call_from_thread(
                        self.callbacks.apply_turn_usage,
                        approval_response.usage,
                    )

                if not approved:
                    on_progress("Deep research · revising plan")
                    revised_response = await runner.revise_plan(
                        pending,
                        user_text,
                        message_history=session.conversation_state.message_history,
                        on_text_update=partial(self._runtime_on_text_update, stream_state),
                    )
                    session.pending_deep_research = PendingDeepResearch(
                        question=pending.question,
                        plan=revised_response.text,
                    )
                    session.conversation_state.message_history = list(revised_response.all_messages)
                    session.record_session_event(
                        "deep_research_plan_revised",
                        {"question": pending.question, "model": session.current_model_entry.id},
                    )
                    _ = self.callbacks.call_from_thread(
                        self.callbacks.apply_turn_usage,
                        revised_response.usage,
                    )
                    session.record_session_event(
                        "turn_usage", revised_response.usage.to_event_details()
                    )
                    session.conversation_state.append_transcript_turn(
                        user_text, revised_response.text
                    )
                    final_text = revised_response.text
                else:
                    on_progress("Deep research · starting")
                    result = await runner.run_research(
                        pending,
                        tools=tools,
                        on_text_update=partial(self._runtime_on_text_update, stream_state),
                        on_tool_event=partial(self._runtime_on_tool_event, stream_state),
                        on_progress=on_progress,
                    )
                    session.pending_deep_research = None
                    session.deep_research_completed = True
                    session.conversation_state.append_synthetic_turn(pending.question, result.text)
                    session.record_session_event(
                        "deep_research_completed",
                        {
                            "question": pending.question,
                            "model": session.current_model_entry.id,
                            **result.stats.to_event_details(),
                        },
                    )
                    session.record_session_event("turn_usage", result.usage.to_event_details())
                    _ = self.callbacks.call_from_thread(
                        self.callbacks.apply_turn_usage, result.usage
                    )
                    final_text = result.text
        except UserInterruptedError as exc:
            interrupted_text = self._format_interrupted_output(
                stream_state.visible_text or exc.partial_output
            )
            self._show_error(response, interrupted_text)
            session.record_session_event(
                "deep_research_interrupted", {"agent_mode": session.agent_mode}
            )
            return None
        except Exception as exc:
            self._show_error(response, f"**Error:** {exc}")
            logger.exception(
                "Deep research request failed for model %s", session.current_model_entry.id
            )
            return None

        if (
            final_text != stream_state.visible_text
            or self.callbacks.runtime_presentation.has_waiting_animation(response)
        ):
            stream_state.visible_text = final_text
            _ = self.callbacks.call_from_thread(
                self.callbacks.update_response_output,
                response,
                stream_state.visible_text,
            )
        _ = self.callbacks.call_from_thread(response.stop_stream)
        _ = self.callbacks.call_from_thread(response.reset_state, stream_state.visible_text)
        session.record_session_message("assistant", stream_state.visible_text)
        return stream_state.visible_text

    async def run_council_request(
        self,
        *,
        user_question: str,
        response: Response,
        conversation_context: str,
        supplemental_context: str,
        council_members: tuple[ModelEntry, ...],
        council_judge: ModelEntry,
    ) -> str | None:
        """Run one /council request and synthesize its main-turn result."""
        session = self.callbacks.app_session
        config = session.config

        def on_progress(update: CouncilProgressUpdate) -> None:
            _ = self.callbacks.call_from_thread(
                self.callbacks.set_response_waiting_message,
                response,
                update.status_text(),
            )

        runner = CouncilRunner(
            members=council_members,
            judge=council_judge,
            base_system_prompt=config.system_prompt,
            reasoning_effort=config.reasoning_effort,
            openai_reasoning_summary=config.openai_reasoning_summary,
            ca_bundle_path=config.ca_bundle_path,
            cwd=Path.cwd(),
            on_progress=on_progress,
        )
        try:
            result = await runner.run(
                user_question=user_question,
                conversation_context=conversation_context,
                supplemental_context=supplemental_context,
            )
        except UserInterruptedError:
            interrupted_text = self._format_interrupted_output()
            self._show_error(response, interrupted_text)
            session.record_session_event(
                "council_interrupted",
                {
                    "members": [entry.id for entry in council_members],
                    "judge": council_judge.id,
                    "question": user_question,
                },
            )
            return None
        except Exception as exc:
            self._show_error(response, f"**Error:** {exc}")
            logger.exception(
                "Council request failed (judge=%s members=%s)",
                council_judge.id,
                [entry.id for entry in council_members],
            )
            session.record_session_event(
                "council_failed",
                {
                    "members": [entry.id for entry in council_members],
                    "judge": council_judge.id,
                    "question": user_question,
                    "error": str(exc),
                },
            )
            return None

        final_text = result.final_text
        if final_text or self.callbacks.runtime_presentation.has_waiting_animation(response):
            _ = self.callbacks.call_from_thread(
                self.callbacks.update_response_output, response, final_text
            )
        _ = self.callbacks.call_from_thread(self.callbacks.show_council_trace, result)
        _ = self.callbacks.call_from_thread(response.stop_stream)
        _ = self.callbacks.call_from_thread(response.reset_state, final_text)
        session.conversation_state.append_synthetic_turn(user_question, final_text)
        session.record_session_message("assistant", final_text)
        session.record_session_event("council_completed", result.to_event_details())
        return final_text

    def _run_async_request(self, request: Coroutine[object, object, T]) -> T:
        """Run one async request inside a dedicated worker-thread event loop."""
        loop = asyncio.new_event_loop()
        task: asyncio.Task[T] | None = None
        self._active_runtime_loop = loop
        try:
            asyncio.set_event_loop(loop)
            task = loop.create_task(request)
            self._active_runtime_task = cast(asyncio.Task[object] | None, task)
            return loop.run_until_complete(task)
        finally:
            self._active_runtime_task = None
            self._active_runtime_loop = None
            try:
                loop.run_until_complete(close_cached_models_for_current_loop())
            except Exception:
                logger.exception("Failed to close model clients for completed runtime loop")
            loop.close()
            asyncio.set_event_loop(None)

    def send_prompt(
        self,
        prompt: str,
        user_text: str,
        response: Response,
        thinking_output: ThinkingOutput | None = None,
        attachments: list[Path] | None = None,
        context_user_text: str | None = None,
    ) -> None:
        """Run a chat/agent turn inside the worker thread and persist the result."""
        session = self.callbacks.app_session
        resolved_attachments = attachments or []

        _ = self.callbacks.call_from_thread(
            self.callbacks.start_response_waiting_animation,
            response,
        )

        prompt_text = session.expand_prompt_fetch_directives(prompt, user_text)
        normalized_user_text = user_text.strip()
        if prompt_text == user_text and normalized_user_text.lower().startswith("/help"):
            question = normalized_user_text[len("/help") :].strip() or None
            prompt_text = build_help_prompt(question)
            if question is None and context_user_text is None:
                context_user_text = prompt_text

        def request_bash_approval(decision: BashGuardDecision) -> bool:
            approval_queue: Queue[bool] = Queue(maxsize=1)

            def on_decision(approved: bool) -> None:
                approval_queue.put(approved)

            _ = self.callbacks.call_from_thread(
                self.callbacks.show_bash_approval,
                decision,
                on_decision,
            )
            return approval_queue.get()

        # After a completed report, keep deep-research mode as a focused,
        # no-tool conversation about that report. This prevents follow-up
        # questions from being treated as a fresh plan/research request.
        discussing_completed_research = (
            session.runtime_mode() == "deep_research" and session.deep_research_completed
        )
        tools = (
            []
            if discussing_completed_research
            else session.enabled_tools(request_bash_approval=request_bash_approval)
        )
        tool_names = session.tool_names(tools)
        system = session.build_system_prompt(
            tools,
            agent_mode=False if discussing_completed_research else None,
        )
        attachment_paths = [str(path) for path in resolved_attachments]
        session.record_prompt_context(
            user_text=user_text,
            prompt_text=prompt_text,
            system_prompt=system,
            tool_names=tool_names,
            attachment_paths=attachment_paths,
        )

        if session.should_run_deep_research_workflow():
            _ = self._run_async_request(
                self.run_deep_research_request(
                    prompt_text,
                    user_text,
                    response,
                    tools,
                )
            )
            return

        full_text = self._run_async_request(
            self.run_runtime_request(
                prompt_text,
                response,
                system,
                tools,
                resolved_attachments,
                thinking_output,
            )
        )

        if full_text is not None:
            session.conversation_state.append_transcript_turn(
                context_user_text or user_text, full_text
            )
            session.record_session_message("assistant", full_text)

    def send_council(
        self,
        *,
        user_question: str,
        response: Response,
        conversation_context: str,
        supplemental_context: str,
        council_members: tuple[ModelEntry, ...],
        council_judge: ModelEntry,
    ) -> None:
        """Run /council inside the worker thread without polluting model history."""
        initial_progress = CouncilProgressUpdate.stage1(0, len(council_members))
        _ = self.callbacks.call_from_thread(
            self.callbacks.start_response_waiting_animation,
            response,
            initial_progress.status_text(),
        )

        _ = self._run_async_request(
            self.run_council_request(
                user_question=user_question,
                response=response,
                conversation_context=conversation_context,
                supplemental_context=supplemental_context,
                council_members=council_members,
                council_judge=council_judge,
            )
        )
