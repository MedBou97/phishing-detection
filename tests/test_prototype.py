"""Offline tests for real smolagents instances with scripted model replies."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from smolagents import Model
from smolagents.models import ChatMessage

from backend.agents.prototype import run_prototype
from backend.models.prototype_model import AuditedModel
from backend.tools.prototype_tools import word_count


def reply(call_id, name, **arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


# The real agent loop consumes these scripted replies without calling Gemini.
class ScriptedModel(Model):
    def __init__(self, responses):
        super().__init__(model_id="scripted-test")
        self.responses = iter(responses)

    def generate(self, messages, **kwargs):
        calls = next(self.responses)
        return ChatMessage.from_dict({"role": "assistant", "tool_calls": calls})


class PrototypeTests(unittest.TestCase):
    def test_word_count(self):
        self.assertEqual(word_count("  red\tgreen\nblue  "), 3)
        self.assertEqual(word_count(""), 0)

    def test_sequential_delegation_and_audit(self):
        # Alternate delegations and reports to verify that they cannot interleave.
        model = ScriptedModel(
            [
                [
                    reply(
                        "1",
                        "delegate_word_count",
                        sample_id="first",
                        instruction="Count first.",
                    )
                ],
                [reply("2", "count_words", text="red green blue")],
                [reply("3", "final_answer", answer="3")],
                [
                    reply(
                        "4",
                        "delegate_word_count",
                        sample_id="second",
                        instruction="Count second.",
                    )
                ],
                [reply("5", "count_words", text="quiet morning")],
                [reply("6", "final_answer", answer="2")],
                [reply("7", "final_answer", answer="3, 2")],
            ]
        )
        with (
            TemporaryDirectory() as directory,
            redirect_stdout(io.StringIO()) as output,
        ):
            log = Path(directory) / "run.jsonl"
            self.assertEqual(run_prototype(model, log), "3, 2")
            entries = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(
            [entry["agent"] for entry in entries],
            [
                "main_agent",
                "word_count_agent",
                "word_count_agent",
                "main_agent",
                "word_count_agent",
                "word_count_agent",
                "main_agent",
            ],
        )
        self.assertIn("first: count=3", json.dumps(entries[3]["request"]))
        self.assertIn("second: count=2", json.dumps(entries[-1]["request"]))
        self.assertTrue(
            all(
                entry["duration_seconds"] >= 0 and entry["response"]
                for entry in entries
            )
        )
        self.assertLess(
            output.getvalue().index("Received first: count=3"),
            output.getvalue().index("Starting second delegation"),
        )

    def test_multiple_tool_calls_are_rejected_and_logged(self):
        model = ScriptedModel(
            [
                [
                    reply(
                        "1",
                        "delegate_word_count",
                        sample_id="first",
                        instruction="Count first.",
                    ),
                    reply(
                        "2",
                        "delegate_word_count",
                        sample_id="second",
                        instruction="Count second.",
                    ),
                ]
            ]
        )
        with TemporaryDirectory() as directory:
            log = Path(directory) / "run.jsonl"
            with self.assertRaisesRegex(ValueError, "Only one tool call"):
                AuditedModel(model, "main_agent", log).generate([])
            entry = json.loads(log.read_text())
        self.assertEqual(len(entry["response"]["tool_calls"]), 2)

    def test_failed_model_call_is_logged(self):
        class UnavailableModel(Model):
            def generate(self, messages, **kwargs):
                raise ConnectionError("provider unavailable")

        with TemporaryDirectory() as directory:
            log = Path(directory) / "run.jsonl"
            with self.assertRaisesRegex(RuntimeError, "ConnectionError"):
                AuditedModel(UnavailableModel(), "main_agent", log).generate([])
            entry = json.loads(log.read_text())
        self.assertEqual(entry["error"]["type"], "ConnectionError")
        self.assertGreaterEqual(entry["duration_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
