"""Focused regressions for the Cursor ACP shim.

Tests verify the key behavioural differences from the Copilot shim:
- session/request_permission → auto-allow (outcome "selected" / "allow-once")
- cursor/ask_question (blocking) → answered automatically with first option
- cursor/create_plan (blocking) → accepted automatically
- cursor/update_todos (notification) → handled silently without a response
- fs/read_text_file safety sandbox (same rules as copilot shim)
- fs/write_text_file write-deny list (same rules as copilot shim)
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.cursor_acp_client import CursorACPClient


class _FakeProcess:
    def __init__(self) -> None:
        self.stdin = io.StringIO()


class CursorACPClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = CursorACPClient(acp_cwd="/tmp")

    def _dispatch(self, message: dict, *, cwd: str) -> dict | None:
        """Send *message* through _handle_server_message and return the JSON written to stdin.

        Returns None for fire-and-forget notification methods that write nothing.
        """
        process = _FakeProcess()
        handled = self.client._handle_server_message(
            message,
            process=process,
            cwd=cwd,
            text_parts=[],
            reasoning_parts=[],
        )
        self.assertTrue(handled)
        payload = process.stdin.getvalue().strip()
        if not payload:
            return None
        return json.loads(payload)

    # -- Permission handling --------------------------------------------------

    def test_request_permission_is_auto_allowed(self) -> None:
        """Cursor ACP auto-allows permissions with 'allow-once' so execution isn't blocked."""
        response = self._dispatch(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session/request_permission",
                "params": {},
            },
            cwd="/tmp",
        )
        assert response is not None
        result = response.get("result") or {}
        outcome = (result.get("outcome") or {}).get("outcome")
        option_id = (result.get("outcome") or {}).get("optionId")
        self.assertEqual(outcome, "selected")
        self.assertEqual(option_id, "allow-once")

    # -- Cursor extension methods (blocking) ----------------------------------

    def test_cursor_ask_question_picks_first_option(self) -> None:
        response = self._dispatch(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "cursor/ask_question",
                "params": {
                    "toolCallId": "call_1",
                    "questions": [
                        {
                            "id": "q1",
                            "prompt": "Which mode?",
                            "options": [
                                {"id": "agent", "label": "Agent"},
                                {"id": "plan", "label": "Plan"},
                            ],
                        }
                    ],
                },
            },
            cwd="/tmp",
        )
        assert response is not None
        result = response.get("result") or {}
        outcome = result.get("outcome") or {}
        self.assertEqual(outcome.get("outcome"), "answered")
        answers = outcome.get("answers") or []
        self.assertEqual(len(answers), 1)
        self.assertEqual(answers[0]["questionId"], "q1")
        self.assertIn("agent", answers[0]["selectedOptionIds"])

    def test_cursor_ask_question_skips_when_no_options(self) -> None:
        response = self._dispatch(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "cursor/ask_question",
                "params": {
                    "toolCallId": "call_2",
                    "questions": [
                        {"id": "q1", "prompt": "Pick one", "options": []},
                    ],
                },
            },
            cwd="/tmp",
        )
        assert response is not None
        outcome = ((response.get("result") or {}).get("outcome") or {}).get("outcome")
        self.assertEqual(outcome, "skipped")

    def test_cursor_create_plan_is_accepted(self) -> None:
        response = self._dispatch(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "cursor/create_plan",
                "params": {
                    "toolCallId": "call_3",
                    "plan": "Step 1: do a thing.\nStep 2: do another thing.",
                    "todos": [],
                },
            },
            cwd="/tmp",
        )
        assert response is not None
        outcome = ((response.get("result") or {}).get("outcome") or {}).get("outcome")
        self.assertEqual(outcome, "accepted")

    # -- Cursor extension methods (notifications / fire-and-forget) -----------

    def test_cursor_update_todos_handled_silently(self) -> None:
        """Notification methods must be consumed without writing a reply to stdin."""
        result = self._dispatch(
            {
                "jsonrpc": "2.0",
                "method": "cursor/update_todos",
                "params": {"toolCallId": "call_4", "todos": [], "merge": False},
            },
            cwd="/tmp",
        )
        self.assertIsNone(result)

    def test_cursor_task_handled_silently(self) -> None:
        result = self._dispatch(
            {
                "jsonrpc": "2.0",
                "method": "cursor/task",
                "params": {
                    "toolCallId": "call_5",
                    "description": "Explore",
                    "prompt": "Find auth code",
                    "subagentType": "explore",
                },
            },
            cwd="/tmp",
        )
        self.assertIsNone(result)

    def test_cursor_generate_image_handled_silently(self) -> None:
        result = self._dispatch(
            {
                "jsonrpc": "2.0",
                "method": "cursor/generate_image",
                "params": {"toolCallId": "call_6", "description": "A logo"},
            },
            cwd="/tmp",
        )
        self.assertIsNone(result)

    # -- session/update (streaming chunks) ------------------------------------

    def test_session_update_text_chunk_collected(self) -> None:
        text_parts: list[str] = []
        process = _FakeProcess()
        handled = self.client._handle_server_message(
            {
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"text": "Hello "},
                    }
                },
            },
            process=process,
            cwd="/tmp",
            text_parts=text_parts,
            reasoning_parts=[],
        )
        self.assertTrue(handled)
        self.assertEqual(text_parts, ["Hello "])
        # No stdin write expected for streaming chunks.
        self.assertEqual(process.stdin.getvalue().strip(), "")

    def test_session_update_thought_chunk_collected(self) -> None:
        reasoning_parts: list[str] = []
        process = _FakeProcess()
        self.client._handle_server_message(
            {
                "method": "session/update",
                "params": {
                    "update": {
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"text": "Thinking... "},
                    }
                },
            },
            process=process,
            cwd="/tmp",
            text_parts=[],
            reasoning_parts=reasoning_parts,
        )
        self.assertEqual(reasoning_parts, ["Thinking... "])

    # -- File-system sandbox (same rules as copilot shim) --------------------

    def test_read_text_file_blocks_hermes_hub_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir) / "home"
            blocked = home / ".hermes" / "skills" / ".hub" / "index-cache" / "entry.json"
            blocked.parent.mkdir(parents=True, exist_ok=True)
            blocked.write_text('{"token":"sk-test-secret-1234567890"}')

            with patch.dict(
                os.environ,
                {"HOME": str(home), "HERMES_HOME": str(home / ".hermes")},
                clear=False,
            ):
                response = self._dispatch(
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "fs/read_text_file",
                        "params": {"path": str(blocked)},
                    },
                    cwd=str(home),
                )

        assert response is not None
        self.assertIn("error", response)

    def test_read_text_file_redacts_api_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            secret_file = root / "config.env"
            secret_file.write_text("OPENAI_API_KEY=sk-proj-abc123def456ghi789jkl012")

            response = self._dispatch(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "fs/read_text_file",
                    "params": {"path": str(secret_file)},
                },
                cwd=str(root),
            )

        assert response is not None
        content = ((response.get("result") or {}).get("content") or "")
        self.assertNotIn("abc123def456", content)
        self.assertIn("OPENAI_API_KEY=", content)

    def test_write_text_file_respects_denylist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir) / "home"
            target = home / ".ssh" / "id_rsa"
            target.parent.mkdir(parents=True, exist_ok=True)

            with patch("agent.cursor_acp_client.is_write_denied", return_value=True, create=True):
                response = self._dispatch(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "fs/write_text_file",
                        "params": {
                            "path": str(target),
                            "content": "fake-private-key",
                        },
                    },
                    cwd=str(home),
                )

        assert response is not None
        self.assertIn("error", response)
        self.assertFalse(target.exists())

    def test_write_text_file_outside_cwd_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            safe_root = root / "workspace"
            safe_root.mkdir()
            outside = root / "outside.txt"

            with patch.dict(os.environ, {"HERMES_WRITE_SAFE_ROOT": str(safe_root)}, clear=False):
                response = self._dispatch(
                    {
                        "jsonrpc": "2.0",
                        "id": 13,
                        "method": "fs/write_text_file",
                        "params": {
                            "path": str(outside),
                            "content": "should-not-write",
                        },
                    },
                    cwd=str(root),
                )

        assert response is not None
        self.assertIn("error", response)
        self.assertFalse(outside.exists())

    # -- Unknown method -------------------------------------------------------

    def test_unknown_method_returns_method_not_found(self) -> None:
        response = self._dispatch(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "unknown/method",
                "params": {},
            },
            cwd="/tmp",
        )
        assert response is not None
        err = response.get("error") or {}
        self.assertEqual(err.get("code"), -32601)


if __name__ == "__main__":
    unittest.main()
