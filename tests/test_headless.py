"""Tests for Mother's non-interactive (headless) mode."""

import os
from pathlib import Path
from typing import final
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from mother import MotherConfig, cli
from mother.headless import HeadlessOutcome, combine_prompt_with_stdin, run_headless
from mother.models import ModelEntry
from mother.runtime import RuntimeResponse
from mother.session import SessionManager
from mother.stats import TurnUsage


def _test_model_entry(model_id: str = "gpt-5") -> ModelEntry:
    return ModelEntry(id=model_id, name=model_id, api_type="openai-responses")


@final
class _FakeRuntime:
    calls: list[dict[str, object]] = []
    banner_env: list[str | None] = []
    model_entry: ModelEntry
    ca_bundle_path: str

    def __init__(self, model_entry: ModelEntry, *, ca_bundle_path: str = "") -> None:
        self.model_entry = model_entry
        self.ca_bundle_path = ca_bundle_path

    async def run_stream(self, **kwargs: object) -> RuntimeResponse:
        type(self).calls.append(kwargs)
        type(self).banner_env.append(os.environ.get("PYDANTIC_AI_NO_BANNER"))
        return RuntimeResponse(
            text="I am Mother.",
            all_messages=[],
            usage=TurnUsage(),
            agent_mode_used=False,
        )


def test_run_headless_returns_answer_and_records_session(tmp_path: Path) -> None:
    config = MotherConfig(model="gpt-5", models=[_test_model_entry()])
    manager = SessionManager.create(sessions_dir=tmp_path / "sessions", model_name="gpt-5")

    with patch("mother.headless.ChatRuntime", _FakeRuntime):
        outcome = run_headless(config, "who are you", session_manager=manager)

    assert outcome.exit_code == 0
    assert outcome.text == "I am Mother."
    assert outcome.error is None
    messages = [
        (entry["role"], entry["content"])
        for entry in manager.load_entries()
        if entry["type"] == "message"
    ]
    assert messages == [("user", "who are you"), ("assistant", "I am Mother.")]


def test_cli_print_flag_runs_headless_mode() -> None:
    runner = CliRunner()
    config = MotherConfig(model="gpt-5", models=[_test_model_entry()])
    outcome = HeadlessOutcome(text="I am Mother.")

    with (
        patch("mother.mother.load_config", return_value=config),
        patch("mother.mother.run_headless", return_value=outcome) as mock_headless,
        patch("mother.mother.MotherApp") as mock_app_cls,
    ):
        result = runner.invoke(cli, ["-p", "who are you"])

    assert result.exit_code == 0
    assert result.output.strip() == "I am Mother."
    assert mock_headless.call_args.args[1] == "who are you"
    mock_app_cls.assert_not_called()


def test_cli_reads_prompt_from_piped_stdin() -> None:
    runner = CliRunner()
    config = MotherConfig(model="gpt-5", models=[_test_model_entry()])
    outcome = HeadlessOutcome(text="I am Mother.")

    with (
        patch("mother.mother.load_config", return_value=config),
        patch("mother.mother.run_headless", return_value=outcome) as mock_headless,
        patch("mother.mother.MotherApp") as mock_app_cls,
    ):
        result = runner.invoke(cli, [], input="who are you\n")

    assert result.exit_code == 0
    assert result.output.strip() == "I am Mother."
    assert mock_headless.call_args.args[1] == "who are you"
    mock_app_cls.assert_not_called()


def test_cli_combines_prompt_argument_with_piped_stdin() -> None:
    runner = CliRunner()
    config = MotherConfig(model="gpt-5", models=[_test_model_entry()])
    outcome = HeadlessOutcome(text="I am Mother.")

    with (
        patch("mother.mother.load_config", return_value=config),
        patch("mother.mother.run_headless", return_value=outcome) as mock_headless,
        patch("mother.mother.MotherApp") as mock_app_cls,
    ):
        result = runner.invoke(cli, ["summarize this"], input="README body\n")

    assert result.exit_code == 0
    assert result.output.strip() == "I am Mother."
    assert mock_headless.call_args.args[1] == "summarize this\n\nREADME body"
    mock_app_cls.assert_not_called()


def test_cli_prompt_argument_wins_when_stdin_is_empty() -> None:
    runner = CliRunner()
    config = MotherConfig(model="gpt-5", models=[_test_model_entry()])
    outcome = HeadlessOutcome(text="I am Mother.")

    with (
        patch("mother.mother.load_config", return_value=config),
        patch("mother.mother.run_headless", return_value=outcome) as mock_headless,
        patch("mother.mother.MotherApp") as mock_app_cls,
    ):
        result = runner.invoke(cli, ["who are you"], input="   \n")

    assert result.exit_code == 0
    assert mock_headless.call_args.args[1] == "who are you"
    mock_app_cls.assert_not_called()


def test_combine_prompt_with_stdin_variants() -> None:
    assert combine_prompt_with_stdin(None, None) is None
    assert combine_prompt_with_stdin(None, "notes") == "notes"
    assert combine_prompt_with_stdin("ask", None) == "ask"
    assert combine_prompt_with_stdin("ask", "notes") == "ask\n\nnotes"
    assert combine_prompt_with_stdin("  ", "notes") == "notes"


def test_cli_verbose_flag_is_forwarded_to_headless_mode() -> None:
    runner = CliRunner()
    config = MotherConfig(model="gpt-5", models=[_test_model_entry()])
    outcome = HeadlessOutcome(text="I am Mother.")

    with (
        patch("mother.mother.load_config", return_value=config),
        patch("mother.mother.run_headless", return_value=outcome) as mock_headless,
    ):
        result = runner.invoke(cli, ["-p", "who are you", "--verbose"])

    assert result.exit_code == 0
    assert mock_headless.call_args.kwargs["verbose"] is True


def test_cli_print_requires_a_prompt() -> None:
    runner = CliRunner()
    with (
        patch("mother.mother.load_config", return_value=MotherConfig()),
        patch("mother.mother.run_headless") as mock_headless,
    ):
        result = runner.invoke(cli, ["-p"])

    assert result.exit_code == 2
    assert "--print requires a prompt argument or piped stdin" in result.output
    mock_headless.assert_not_called()


def test_run_headless_suppresses_pydantic_banner_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYDANTIC_AI_NO_BANNER", raising=False)
    _FakeRuntime.banner_env = []
    config = MotherConfig(model="gpt-5", models=[_test_model_entry()])
    manager = SessionManager.create(sessions_dir=tmp_path / "sessions", model_name="gpt-5")

    with patch("mother.headless.ChatRuntime", _FakeRuntime):
        _ = run_headless(config, "who are you", session_manager=manager)

    assert _FakeRuntime.banner_env == ["1"]
    assert "PYDANTIC_AI_NO_BANNER" not in os.environ


def test_run_headless_verbose_leaves_banner_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYDANTIC_AI_NO_BANNER", raising=False)
    _FakeRuntime.banner_env = []
    config = MotherConfig(model="gpt-5", models=[_test_model_entry()])
    manager = SessionManager.create(sessions_dir=tmp_path / "sessions", model_name="gpt-5")

    with patch("mother.headless.ChatRuntime", _FakeRuntime):
        _ = run_headless(config, "who are you", session_manager=manager, verbose=True)

    assert _FakeRuntime.banner_env == [None]
