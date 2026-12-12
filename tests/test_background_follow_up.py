"""Finished background work reaches the model without the person having to type."""
import sys
import time

from anvil_code.task_manager import TaskNotificationQueue, TaskRegistry
from anvil_code.tui import run_anvil_code_tui
from tests.test_tui_interaction import answering_chat, make_config, user_texts


def test_notices_stay_with_the_session_that_started_the_work():
    queue = TaskNotificationQueue()
    queue.enqueue("for parent", "parent")
    queue.enqueue("for child", "child")
    queue.enqueue("for anyone")
    assert queue.pending("parent") == 2 and queue.pending("child") == 2 and queue.pending() == 3
    assert queue.drain(session_id="child") == ["for child", "for anyone"]
    assert queue.pending("child") == 0
    assert queue.drain(session_id="parent") == ["for parent"]
    assert queue.drain() == []


def test_finished_background_command_leaves_a_notice_for_its_session(tmp_path):
    registry = TaskRegistry(tmp_path)
    status, task = registry.start_bash(
        command=f'"{sys.executable}" -c "print(1)"',
        description="quick",
        workdir=str(tmp_path),
        timeout=30,
        session_id="s1",
        run_in_background=True,
    )
    assert status == "backgrounded"
    for _ in range(200):
        if registry.pending_notifications("s1"):
            break
        time.sleep(0.05)
    assert registry.pending_notifications("other") == 0
    notices = registry.drain_notifications("s1")
    assert len(notices) == 1 and task.task_id in notices[0] and "completed" in notices[0]


def _config_with_notices(messages, waiting, chat=None):
    config = make_config(messages, chat or answering_chat("checked"))
    config.pending_task_notices = lambda: len(waiting)
    config.take_task_notices = lambda: "\n\n".join(waiting.pop(0) for _ in range(len(waiting)))
    return config


def test_screen_starts_a_turn_when_background_work_ends_while_idle():
    messages = [{"role": "system", "content": "sys"}]
    waiting = []
    seen = {}

    async def driver(app, pilot):
        await pilot.pause(0.7)
        seen["quiet_without_notices"] = user_texts(messages) == []
        waiting.append("<task_notification>b_1 completed</task_notification>")
        for _ in range(300):
            await pilot.pause(0.02)
            if messages[-1]["role"] == "assistant" and app.status_state == "READY":
                break
        await pilot.pause(0.7)
        seen["transcript"] = "\n".join(app.transcript_plain)

    run_anvil_code_tui(_config_with_notices(messages, waiting), test_driver=driver)
    assert seen["quiet_without_notices"]
    # one turn, started by the notice; it is not asked again afterwards
    assert user_texts(messages) == ["<task_notification>b_1 completed</task_notification>"]
    assert messages[-1] == {"role": "assistant", "content": "checked"}
    assert "Background work finished" in seen["transcript"]
    # shown as a note of the program, not as something the person typed
    assert "<task_notification>" not in seen["transcript"]


def test_screen_leaves_notices_to_the_running_turn():
    """While a turn runs, the chat loop itself hands notices to the model: the screen must not take them."""
    messages = [{"role": "system", "content": "sys"}]
    waiting = []
    taken_during_turn = []

    def during_turn():
        waiting.append("notice")
        time.sleep(0.8)
        taken_during_turn.append(len(waiting) == 0)
        waiting.clear()  # the chat loop took it

    config = _config_with_notices(messages, waiting, answering_chat("done", before=during_turn))
    run_anvil_code_tui(config, test_inputs=["go"])
    assert taken_during_turn == [False]
    assert user_texts(messages) == ["go"]


def test_follow_up_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("ANVIL_CODE_BACKGROUND_FOLLOW_UP", "0")
    messages = [{"role": "system", "content": "sys"}]
    waiting = ["notice"]

    async def driver(app, pilot):
        await pilot.pause(0.8)

    run_anvil_code_tui(_config_with_notices(messages, waiting), test_driver=driver)
    assert user_texts(messages) == [] and waiting == ["notice"]
