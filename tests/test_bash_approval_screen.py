"""Tests for the bash approval modal."""

import asyncio

from mother import MotherApp
from mother.bash_approval_screen import BashApprovalScreen
from mother.tools.bash_guard import BashGuardDecision


def _decision() -> BashGuardDecision:
    return BashGuardDecision(
        command="rm -rf tmpdir",
        label="Fatal",
        raw_output="LABEL: Fatal",
        canonical_label=True,
        model_name="test-guard",
    )


def _decision_long_command() -> BashGuardDecision:
    return BashGuardDecision(
        command="echo " + "hello world " * 800,
        label="Warning",
        raw_output="LABEL: Warning",
        canonical_label=True,
        model_name="test-guard",
    )


def test_bash_approval_screen_modal_is_compact() -> None:
    async def run() -> None:
        app = MotherApp()
        async with app.run_test(size=(100, 60)) as pilot:
            _ = app.push_screen(BashApprovalScreen(_decision()))
            await pilot.pause()
            modal = app.screen.query_one("#bash-approval-modal")
            height = modal.region.height
            assert height <= 18, f"modal stretched to {height} rows on a 60-row screen"

    asyncio.run(run())


def test_bash_approval_screen_long_command_expands_and_scrolls() -> None:
    async def run() -> None:
        app = MotherApp()
        async with app.run_test(size=(100, 60)) as pilot:
            _ = app.push_screen(BashApprovalScreen(_decision_long_command()))
            await pilot.pause()
            modal = app.screen.query_one("#bash-approval-modal")
            command = app.screen.query_one("#bash-approval-command-scroll")
            assert command.region.height > 10, "command pane should grow on large screens"
            assert command.virtual_size.height > command.region.height
            assert modal.region.height <= 54, "modal must stay within 90vh"

    asyncio.run(run())


def test_bash_approval_screen_approves_on_enter() -> None:
    async def run() -> None:
        app = MotherApp()
        result: asyncio.Future[bool] = asyncio.get_running_loop().create_future()

        def on_result(approved: bool | None) -> None:
            result.set_result(bool(approved))

        async with app.run_test() as pilot:
            push_result: object = app.push_screen(BashApprovalScreen(_decision()), on_result)
            _ = push_result
            await pilot.pause()
            await pilot.press("enter")
            assert await result is True

    asyncio.run(run())


def test_bash_approval_screen_denies_on_escape() -> None:
    async def run() -> None:
        app = MotherApp()
        result: asyncio.Future[bool] = asyncio.get_running_loop().create_future()

        def on_result(approved: bool | None) -> None:
            result.set_result(bool(approved))

        async with app.run_test() as pilot:
            push_result: object = app.push_screen(BashApprovalScreen(_decision()), on_result)
            _ = push_result
            await pilot.pause()
            await pilot.press("escape")
            assert await result is False

    asyncio.run(run())
