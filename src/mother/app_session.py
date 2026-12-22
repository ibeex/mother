"""Non-UI session state and prompt/runtime helpers for MotherApp."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

from mother.agent_modes import (
    DEFAULT_AGENT_PROFILE,
    AgentProfile,
    RuntimeMode,
    format_agent_status,
    normalize_agent_profile,
    resolve_runtime_mode,
)
from mother.bash_execution import BashExecution, format_for_context
from mother.config import MotherConfig
from mother.conversation import ConversationState, restore_conversation
from mother.conversation_handoff import portable_history
from mother.council_setup import build_council_setup_guidance
from mother.deep_research import PendingDeepResearch
from mother.models import ModelEntry, find_model_entry, resolve_model_entry
from mother.prompt_expansion import expand_prompt_fetch_directives
from mother.reasoning import (
    build_reasoning_options,
    format_reasoning_effort,
    supports_openai_reasoning_summary,
    supports_reasoning_effort,
)
from mother.session import SessionEntry, SessionManager
from mother.stats import SessionUsage, TurnUsage
from mother.system_prompt import build_system_prompt
from mother.tools import get_default_tools
from mother.tools.bash_guard import BashGuardDecision

if TYPE_CHECKING:
    from pydantic_ai import Tool

RESUME_HISTORY_TURN_LIMIT = 40


class CouncilModelResolutionError(ValueError):
    """Raised when council members or judge cannot be resolved from config."""


class AppSession:
    """Own MotherApp's conversation state and non-UI prompt helpers."""

    def __init__(
        self,
        config: MotherConfig,
        *,
        session_manager: SessionManager | None = None,
        loaded_session: bool = False,
    ) -> None:
        self.config: MotherConfig = config
        self.current_model_entry: ModelEntry = resolve_model_entry(config.model, config.models)
        self.session_manager: SessionManager | None = session_manager
        self.loaded_session: bool = loaded_session
        entries = session_manager.load_entries() if loaded_session and session_manager else []
        self.conversation_state: ConversationState = restore_conversation(
            entries,
            max_history_turns=RESUME_HISTORY_TURN_LIMIT if loaded_session else None,
        )
        self.agent_mode: bool = config.tools_enabled
        self.restored_system_prompt: str | None = None
        self.agent_profile: AgentProfile = DEFAULT_AGENT_PROFILE
        if loaded_session and session_manager is not None:
            self._restore_session_settings(session_manager, entries)
        self.pending_executions: list[BashExecution] = []
        self.pending_image_attachments: dict[str, Path] = {}
        self.session_usage: SessionUsage = SessionUsage()
        self.last_turn_usage: TurnUsage | None = None
        self.last_context_tokens: int | None = None
        self.session_input_tokens: int | None = None
        self.session_output_tokens: int | None = None
        self.session_cached_tokens: int | None = None
        self.last_response_time_seconds: float | None = None
        self.last_response_model_name: str | None = None
        self.pending_deep_research: PendingDeepResearch | None = None
        # Once a report is complete, deep-research mode becomes a no-tool
        # discussion of that report until the user explicitly starts a new run.
        self.deep_research_completed: bool = False

    def resume_session(self, manager: SessionManager) -> None:
        """Replace this session's persisted conversation with a selected session."""
        entries = manager.load_entries()
        self.session_manager = manager
        self.loaded_session = True
        self.conversation_state = restore_conversation(
            entries, max_history_turns=RESUME_HISTORY_TURN_LIMIT
        )
        self._restore_session_settings(manager, entries)

    def _restore_session_settings(
        self, manager: SessionManager, entries: list[SessionEntry]
    ) -> None:
        """Replay saved model and agent-mode transitions for a resumed session."""
        saved_model = manager.header.get("model")
        if isinstance(saved_model, str):
            self._restore_model(saved_model)

        latest_prompt = next(
            (entry for entry in reversed(entries) if entry["type"] == "prompt"), None
        )
        if latest_prompt is not None:
            self.agent_mode = latest_prompt["agent_mode"]
            self.restored_system_prompt = latest_prompt["system_prompt"]

        for entry in entries:
            if entry["type"] != "event":
                continue
            details = entry["details"]
            if entry["name"] == "model_change":
                model = cast(object, details.get("model"))
                if isinstance(model, str):
                    self._restore_model(model)
            elif entry["name"] == "agent_mode_change":
                enabled = cast(object, details.get("enabled"))
                if isinstance(enabled, bool):
                    self.agent_mode = enabled
                profile = cast(object, details.get("profile"))
                if isinstance(profile, str):
                    restored_profile = normalize_agent_profile(profile)
                    if restored_profile is not None:
                        self.agent_profile = restored_profile

    def _restore_model(self, model_id: str) -> None:
        """Select a persisted model only when it is still configured locally."""
        if find_model_entry(model_id, self.config.models) is None:
            return
        self.config = replace(self.config, model=model_id)
        self.current_model_entry = resolve_model_entry(model_id, self.config.models)

    @property
    def has_history(self) -> bool:
        """Return whether the current conversation already has visible history."""
        return self.conversation_state.has_history

    def switch_model(self, model_id: str) -> None:
        """Update model selection while preserving portable conversation context."""
        self.config = replace(self.config, model=model_id, tools_enabled=self.agent_mode)
        self.current_model_entry = resolve_model_entry(model_id, self.config.models)
        self.conversation_state.message_history = portable_history(
            self.conversation_state.message_history
        )
        self.last_context_tokens = None
        self.last_response_time_seconds = None
        self.restored_system_prompt = None
        self.last_response_model_name = None

    def runtime_mode(self) -> RuntimeMode:
        """Return the effective runtime mode for prompts and tool limits."""
        return resolve_runtime_mode(
            agent_enabled=self.agent_mode,
            agent_profile=self.agent_profile,
        )

    def should_run_deep_research_workflow(self) -> bool:
        """Return whether the next turn should enter the plan/research workflow.

        A completed report deliberately leaves the user in a conversational
        follow-up state. Re-selecting deep-research mode starts a new workflow.
        """
        return self.runtime_mode() == "deep_research" and not self.deep_research_completed

    def status_agent_label(self) -> str:
        """Return the compact status-line agent label."""
        if self.deep_research_completed:
            return "chat"
        return format_agent_status(self.agent_mode, self.agent_profile)

    def reasoning_options(self) -> dict[str, object]:
        """Return configured model defaults plus supported reasoning settings."""
        settings = dict(self.current_model_entry.model_settings)
        settings.update(
            build_reasoning_options(
                self.current_model_entry,
                self.config.reasoning_effort,
                self.config.openai_reasoning_summary,
            )
        )
        return settings

    def status_reasoning_effort(self) -> str | None:
        """Return the visible reasoning label for the status line."""
        if not supports_reasoning_effort(self.current_model_entry):
            return None
        label = format_reasoning_effort(self.config.reasoning_effort)
        if supports_openai_reasoning_summary(self.current_model_entry):
            summary = self.config.openai_reasoning_summary
            if summary != "auto":
                return f"{label}/{summary}"
            return label
        if self.current_model_entry.api_type == "anthropic" and label not in {"auto", "off"}:
            return f"{label}/thinking"
        return label

    def display_model_name(self) -> str:
        """Return the configured or provider-returned model name for UI display."""
        if self.current_model_entry.response_model_name and self.last_response_model_name:
            return self.last_response_model_name
        return self.config.model

    def apply_turn_usage(self, usage: TurnUsage) -> None:
        """Accumulate normalized turn statistics for status rendering."""
        self.last_turn_usage = usage
        self.session_usage.add_turn(usage)
        self.last_context_tokens = self.session_usage.last_context_tokens
        self.last_response_time_seconds = self.session_usage.last_response_time_seconds
        self.session_input_tokens = self.session_usage.request_tokens
        self.session_output_tokens = self.session_usage.response_tokens
        self.session_cached_tokens = self.session_usage.cache_read_tokens
        self.last_response_model_name = usage.response_model_name

    def drain_pending_context_text(self) -> str:
        """Return queued shell context and clear the pending list."""
        context_parts: list[str] = []
        for execution in self.pending_executions:
            if not execution.exclude_from_context:
                context_parts.append(format_for_context(execution))
        self.pending_executions.clear()
        return "\n\n".join(context_parts)

    def flush_pending_context(self, value: str) -> str:
        """Prepend queued shell context to a prompt, if any."""
        pending_context = self.drain_pending_context_text()
        if pending_context:
            return pending_context + "\n\n" + value
        return value

    def expand_prompt_fetch_directives(self, prompt: str, user_text: str) -> str:
        """Expand explicit inline fetch directives in the user-visible prompt text."""
        expanded_user_prompt = expand_prompt_fetch_directives(
            user_text,
            ca_bundle_path=self.config.ca_bundle_path,
        ).prompt_text
        if prompt == user_text:
            return expanded_user_prompt
        if prompt.endswith(f"\n\n{user_text}"):
            return f"{prompt[: -len(user_text)]}{expanded_user_prompt}"
        return expanded_user_prompt

    def consume_attachments_for_text(self, text: str) -> list[Path]:
        """Return and clear pending image attachments referenced by prompt text."""
        attachment_paths = [path for path in self.pending_image_attachments if path in text]
        return [self.pending_image_attachments.pop(path) for path in attachment_paths]

    def record_session_message(self, role: str, content: str) -> None:
        """Append a user/assistant message to the persisted session, if enabled."""
        if self.session_manager is None:
            return
        self.session_manager.append(role, content)

    def record_session_event(
        self,
        name: str,
        details: dict[str, object] | None = None,
    ) -> None:
        """Append a structured lifecycle event to the persisted session."""
        if self.session_manager is None:
            return
        self.session_manager.record_event(name, details)

    def record_prompt_context(
        self,
        *,
        user_text: str,
        prompt_text: str,
        system_prompt: str,
        tool_names: list[str],
        attachment_paths: list[str],
    ) -> None:
        """Record the exact prompt context sent to the model for this turn."""
        if self.session_manager is None:
            return
        self.session_manager.record_prompt(
            user_text=user_text,
            prompt_text=prompt_text,
            system_prompt=system_prompt,
            agent_mode=self.agent_mode,
            mode=self.runtime_mode(),
            tool_names=tool_names,
            attachment_paths=attachment_paths,
        )

    def build_council_context(self) -> str:
        """Return a bounded plain-text transcript snapshot for /council."""
        return self.conversation_state.formatted_recent_transcript(
            max_turns=self.config.council.max_context_turns,
            max_chars=self.config.council.max_context_chars,
        )

    def council_setup_guidance(self) -> str:
        """Return chat-ready guidance for configuring /council from the model registry."""
        return build_council_setup_guidance(self.config)

    def resolve_council_models(self) -> tuple[tuple[ModelEntry, ...], ModelEntry]:
        """Resolve configured council members and judge from the model registry."""
        if not self.config.council.members:
            raise CouncilModelResolutionError(
                "Configure council.members in ~/.config/mother/config.toml first"
            )
        if not self.config.council.judge:
            raise CouncilModelResolutionError(
                "Configure council.judge in ~/.config/mother/config.toml first"
            )

        resolved_members: list[ModelEntry] = []
        missing_members: list[str] = []
        seen_member_ids: set[str] = set()
        for model_id in self.config.council.members:
            if model_id in seen_member_ids:
                continue
            seen_member_ids.add(model_id)
            entry = find_model_entry(model_id, self.config.models)
            if entry is None:
                missing_members.append(model_id)
                continue
            resolved_members.append(entry)

        if missing_members:
            missing_text = ", ".join(missing_members)
            raise CouncilModelResolutionError(
                f"Council members not found in config: {missing_text}"
            )
        if not resolved_members:
            raise CouncilModelResolutionError("Configure at least one valid council member first")

        judge_entry = find_model_entry(self.config.council.judge, self.config.models)
        if judge_entry is None:
            raise CouncilModelResolutionError(
                "Council judge not found in config: " + self.config.council.judge
            )

        return tuple(resolved_members), judge_entry

    def reset_for_new_session(self) -> None:
        """Clear conversation, pending context, and accumulated usage for a fresh chat."""
        self.conversation_state.clear()
        self.pending_executions.clear()
        self.pending_image_attachments.clear()
        self.session_usage = SessionUsage()
        self.last_turn_usage = None
        self.last_context_tokens = None
        self.session_input_tokens = None
        self.session_output_tokens = None
        self.session_cached_tokens = None
        self.last_response_time_seconds = None
        self.last_response_model_name = None
        self.pending_deep_research = None
        self.deep_research_completed = False
        self.restored_system_prompt = None

    def start_new_session(self) -> None:
        """Rotate to a fresh transient session and reset in-memory chat state."""
        sessions_root: Path | None = None
        markdown_dir = Path(self.config.session_markdown_dir)
        cwd: Path | None = None
        if self.session_manager is not None:
            sessions_root = self.session_manager.sessions_dir.parent
            markdown_dir = self.session_manager.markdown_dir
            raw_cwd = self.session_manager.header.get("cwd")
            if isinstance(raw_cwd, str) and raw_cwd:
                cwd = Path(raw_cwd)

        self.session_manager = SessionManager.create(
            sessions_dir=sessions_root,
            markdown_dir=markdown_dir,
            cwd=cwd,
            model_name=self.config.model,
        )
        self.reset_for_new_session()

    def enabled_tools(
        self,
        *,
        request_bash_approval: Callable[[BashGuardDecision], bool] | None = None,
    ) -> list[Tool[None]]:
        """Return the active tool definitions, if any are enabled and available."""
        if request_bash_approval is None:
            tool_registry = get_default_tools(
                tools_enabled=self.agent_mode,
                ca_bundle_path=self.config.ca_bundle_path,
                agent_profile=self.agent_profile,
            )
        else:
            tool_registry = get_default_tools(
                tools_enabled=self.agent_mode,
                ca_bundle_path=self.config.ca_bundle_path,
                agent_profile=self.agent_profile,
                request_bash_approval=request_bash_approval,
            )
        if tool_registry.is_empty():
            return []
        return tool_registry.tools()

    @staticmethod
    def tool_names(tools: list[Tool[None]]) -> list[str]:
        """Extract stable prompt-friendly tool names from tool definitions."""
        if not tools:
            return []

        names: list[str] = []
        seen: set[str] = set()
        for tool in tools:
            raw_name = getattr(tool, "name", None)
            if not isinstance(raw_name, str) or not raw_name:
                raw_name = getattr(tool, "__name__", tool.__class__.__name__)
            if raw_name in seen:
                continue
            seen.add(raw_name)
            names.append(raw_name)
        return names

    def build_system_prompt(
        self,
        tools: list[Tool[None]],
        *,
        agent_mode: bool | None = None,
    ) -> str:
        """Build the runtime system prompt for the current model turn."""
        effective_agent_mode = self.agent_mode if agent_mode is None else agent_mode
        effective_mode = self.runtime_mode() if effective_agent_mode else "chat"
        if self.restored_system_prompt is not None:
            return self.restored_system_prompt
        return build_system_prompt(
            self.config.system_prompt,
            mode=effective_mode,
            agent_mode=effective_agent_mode,
            agent_profile=self.agent_profile,
            cwd=Path.cwd(),
            tool_names=self.tool_names(tools),
        )

    def tool_call_limit(self) -> int | None:
        """Return the per-turn tool-call limit for the active runtime mode."""
        if not self.agent_mode:
            return None
        if self.runtime_mode() == "deep_research":
            return None
        return 1
