import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from helpers.decision_jobs import contract, interpret, validate_input
from runtime.notebook import verify_artifact


class VerificationJobTests(unittest.TestCase):
    def setUp(self):
        self.question = {
            "type": "choice",
            "instructions": "Choose the next check",
            "criteria": {
                "reload": "Reload saved weights",
                "inspect": "Inspect results",
            },
        }
        self.binding = contract(
            {
                "job": "verification",
                "purpose": "Verify the exported weights",
                "questions": {"next": self.question},
                "minimum_confidence": 0.75,
            }
        )
        self.state = {
            "goal": "Verify export",
            "evidence": "Saved",
            "allowed_checks": ["reload"],
        }
        self.result = {
            "answers": {
                "next": {
                    "type": "choice",
                    "answer": "reload",
                    "probabilities": {"reload": 0.9, "inspect": 0.1},
                }
            }
        }

    def test_saved_job_and_questions_apply(self):
        self.assertEqual(
            validate_input(self.binding, "verification", self.state, None),
            {"next": self.question},
        )
        with self.assertRaises(ValueError):
            validate_input(self.binding, "retrieval", self.state, None)
        with self.assertRaises(ValueError):
            validate_input(
                self.binding, "verification", self.state, {"other": self.question}
            )
        self.assertEqual(
            interpret(self.result, self.binding, self.state)["status"], "scored"
        )

    def test_ineligible_or_uncertain_answer_abstains(self):
        for state, threshold in [
            ({**self.state, "allowed_checks": ["inspect"]}, 0),
            (self.state, 0.95),
        ]:
            with self.subTest(state=state, threshold=threshold):
                result = interpret(
                    self.result,
                    {**self.binding, "minimum_confidence": threshold},
                    state,
                )
                self.assertEqual(result["status"], "abstained")
                self.assertNotIn("answers", result)

    def test_distribution_matches_question(self):
        for dist in [
            {"reload": 1},
            {"reload": 0.8, "inspect": 0.8},
            {"reload": True, "inspect": False},
        ]:
            with self.subTest(probabilities=dist), self.assertRaises(ValueError):
                self.result["answers"]["next"]["probabilities"] = dist
                interpret(self.result, self.binding, self.state)


class ExportedAdapterTests(unittest.TestCase):
    def test_altered_and_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            adapter = run / "adapter"
            adapter.mkdir()
            file = adapter / "weights"
            file.write_bytes(b"original")
            manifest = json.dumps(
                [
                    {
                        "path": file.name,
                        "bytes": 8,
                        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    }
                ]
            ).encode()
            verify_artifact(run, "adapter", manifest)
            file.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                verify_artifact(run, "adapter", manifest)
            file.unlink()
            with self.assertRaises(ValueError):
                verify_artifact(run, "adapter", manifest)
