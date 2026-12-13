"""Exercise human approval gates with genuine agents and scripted replies."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_prototype import ScriptedModel, reply

from backend.workflow.runner import Workflow
from backend.workflow.stages import StageTools


def plan_replies(exclude=True, tree_depth=0):
    return [
        [
            reply(
                "plan",
                "submit_plan",
                training_percent=50,
                tree_depth=tree_depth,
                svm_c=1.0,
                nb_smoothing=1e-9,
                exclude_outliers=exclude,
            )
        ],
        [reply("plan_summary", "final_answer", answer="Approve the comparison?")],
    ]


# Represent delegation, tool execution, specialist completion and main-agent review.
def stage_replies(name):
    return [
        [
            reply(
                f"{name}-delegate",
                "delegate",
                stage=name,
                instruction=f"Perform {name}.",
            )
        ],
        [reply(f"{name}-work", "run_stage")],
        [reply(f"{name}-report", "final_answer", answer="report_ready")],
        [
            reply(
                f"{name}-review",
                "review_stage",
                accept=True,
                reason="The report satisfies the stage.",
            )
        ],
    ]


class WorkflowTests(unittest.TestCase):
    def test_plan_decline_prevents_delegation(self):
        with TemporaryDirectory() as directory:
            workflow = Workflow(
                ScriptedModel(plan_replies()),
                Path("unused.csv"),
                Path(directory) / "run",
            )
            workflow.propose("Compare models.")
            with self.assertRaisesRegex(ValueError, "approved"):
                workflow.run_until_pause()
            workflow.decide_plan(False)
            self.assertEqual(workflow.status, "declined")
            self.assertEqual(workflow.reports, {})

    def test_outlier_gate_blocks_execution_until_explicit_decision(self):
        replies = plan_replies()
        for stage in ("transform", "filter", "extract_features", "detect_outliers"):
            replies.extend(stage_replies(stage))
        replies.append(
            [reply("pause", "final_answer", answer="Approve the proposed exclusion?")]
        )
        for stage in ("execute_algorithms", "evaluate"):
            replies.extend(stage_replies(stage))
        replies.append(
            [reply("summary", "final_answer", answer="Comparison complete.")]
        )

        def run_models(tools):
            return {"outliers_excluded": 0 if not tools.exclude_approved else 3}

        with (
            TemporaryDirectory() as directory,
            patch.object(StageTools, "transform", return_value={"rows": 40}),
            patch.object(StageTools, "filter", return_value={"train_rows": 32}),
            patch.object(
                StageTools, "extract_features", return_value={"numeric_features": 44}
            ),
            patch.object(StageTools, "detect_outliers", return_value={"flagged": 3}),
            patch.object(
                StageTools, "execute_algorithms", autospec=True, side_effect=run_models
            ) as execution,
            patch.object(StageTools, "evaluate", return_value={"holdout_rows": 8}),
        ):
            output = Path(directory) / "run"
            workflow = Workflow(ScriptedModel(replies), Path("fixture.csv"), output)
            workflow.propose("Compare the models and ask before exclusion.")
            workflow.decide_plan(True)
            workflow.run_until_pause()
            self.assertEqual(workflow.status, "awaiting_outlier_approval")
            execution.assert_not_called()
            with self.assertRaisesRegex(ValueError, "approval"):
                workflow.delegate("execute_algorithms", "Skip approval")
            workflow.decide_outliers(False)
            workflow.run_until_pause()
            self.assertEqual(workflow.status, "completed")
            self.assertEqual(
                workflow.reports["execute_algorithms"]["outliers_excluded"], 0
            )
            events = [
                json.loads(line)["event"]
                for line in (output / "events.jsonl").read_text().splitlines()
            ]
            self.assertEqual(events.count("stage_accepted"), 6)

    def test_parameter_followup_reuses_prepared_data_after_new_approval(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.csv"
            source.write_text("fixed fixture", encoding="utf-8")
            parent = Workflow(
                ScriptedModel(plan_replies(exclude=False)), source, root / "parent"
            )
            parent.propose("Compare models.")
            parent.decide_plan(True)
            parent.status = "completed"
            for stage in ("transform", "filter", "extract_features", "detect_outliers"):
                parent.reports[stage] = {
                    "source_sha256": sha256(source.read_bytes()).hexdigest(),
                    "flagged": 3,
                }
            child = Workflow(
                ScriptedModel(plan_replies(exclude=False, tree_depth=4)),
                source,
                root / "child",
                parent,
            )
            child.propose("Set tree depth to 4.")
            self.assertEqual(child.reports, {})
            # Reuse happens only after approval and a match against the saved source fingerprint.
            with patch.object(StageTools, "reuse_prepared") as reuse:
                child.decide_plan(True)
            reuse.assert_called_once_with(parent.tools)
            self.assertEqual(child.next_stage(), "execute_algorithms")
            self.assertEqual(child.plan["parameters"]["decision_tree"]["max_depth"], 4)
            source.write_text("changed fixture", encoding="utf-8")
            self.assertFalse(child.matches_source(parent))

    def test_disabling_detection_skips_agent_and_exclusion(self):
        replies = plan_replies(exclude=True)
        for stage in ("transform", "filter", "extract_features", "execute_algorithms", "evaluate"):
            replies.extend(stage_replies(stage))
        replies.append([reply("summary", "final_answer", answer="Comparison complete.")])

        with (
            TemporaryDirectory() as directory,
            patch.object(StageTools, "transform", return_value={"rows": 40}),
            patch.object(StageTools, "filter", return_value={"train_rows": 32}),
            patch.object(StageTools, "extract_features", return_value={"numeric_features": 44}),
            patch.object(StageTools, "detect_outliers") as detector,
            patch.object(StageTools, "execute_algorithms", return_value={"outliers_excluded": 0}),
            patch.object(StageTools, "evaluate", return_value={"holdout_rows": 8}),
        ):
            root = Path(directory)
            source = root / "fixture.csv"
            source.touch()
            workflow = Workflow(ScriptedModel(replies), source, root / "run", detect_outliers=False)
            workflow.propose("Compare models.")
            self.assertFalse(workflow.plan["detect_outliers"])
            self.assertFalse(workflow.plan["exclude_outliers"])
            self.assertNotIn("detect_outliers", workflow.reports)
            workflow.decide_plan(True)
            workflow.run_until_pause()

            detector.assert_not_called()
            self.assertEqual(workflow.status, "completed")
            self.assertTrue(workflow.reports["detect_outliers"]["skipped"])
            self.assertNotIn("detect_outliers", workflow.attempts)
            events = (workflow.output / "events.jsonl").read_text()
            self.assertIn('"event": "stage_skipped"', events)
            self.assertNotIn('"event": "awaiting_outlier_approval"', events)

            workflow.reports["transform"]["source_sha256"] = sha256(b"").hexdigest()
            child = Workflow(ScriptedModel(plan_replies(exclude=False)), source,
                             root / "child", workflow, detect_outliers=True)
            child.propose("Turn detection back on.")
            with patch.object(StageTools, "reuse_prepared"):
                child.decide_plan(True)
            self.assertEqual(child.next_stage(), "detect_outliers")
