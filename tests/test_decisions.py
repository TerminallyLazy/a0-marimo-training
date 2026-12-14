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


class ScalarConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.question = {
            "type": "choice",
            "instructions": "Choose a route",
            "criteria": {"keep": "Keep", "repair": "Repair", "decline": "Decline"},
        }
        self.binding = contract(
            {
                "job": "custom",
                "purpose": "Synthetic confidence validation",
                "questions": {"route": self.question},
                "minimum_confidence": 0.9,
            }
        )
        self.answer = {"type": "choice", "answer": "keep"}

    def test_boolean_scalar_confidence_rejected(self):
        for confidence in (True, False):
            for fields in ({}, {"probabilities": {}}):
                for threshold in (0, 0.9):
                    with self.subTest(
                        confidence=confidence, fields=fields, threshold=threshold
                    ), self.assertRaisesRegex(ValueError, "Invalid decision confidence"):
                        interpret(
                            {"answers": {"route": {
                                **self.answer, **fields, "confidence": confidence
                            }}},
                            {**self.binding, "minimum_confidence": threshold},
                            {},
                        )

    def test_boolean_scalar_confidence_rejected_for_other_answer_types(self):
        for kind, answer, criteria in (
            ("noul", True, None),
            ("noul", False, None),
            ("score", 1, ["Low", "High"]),
        ):
            question = {**self.question, "type": kind, "criteria": criteria}
            for confidence in (True, False):
                with self.subTest(kind=kind, answer=answer, confidence=confidence):
                    with self.assertRaisesRegex(ValueError, "Invalid decision confidence"):
                        interpret(
                            {"answers": {"route": {
                                "type": kind, "answer": answer, "confidence": confidence
                            }}},
                            {**self.binding, "questions": {"route": question}},
                            {},
                        )

    def test_numeric_scalar_confidence_keeps_threshold_behavior(self):
        for confidence, threshold, status in (
            (0, 0, "scored"),
            (0.0, 0, "scored"),
            (0, 0.9, "abstained"),
            (1, 0.9, "scored"),
            (1.0, 0.9, "scored"),
            (0.9, 0.9, "scored"),
            (0.8999, 0.9, "abstained"),
        ):
            for fields in ({}, {"probabilities": {}}):
                with self.subTest(confidence=confidence, threshold=threshold, fields=fields):
                    result = interpret(
                        {"answers": {"route": {
                            **self.answer, **fields, "confidence": confidence
                        }}},
                        {**self.binding, "minimum_confidence": threshold},
                        {},
                    )
                    self.assertEqual(result["status"], status)
                    if status == "abstained":
                        self.assertNotIn("answers", result)

    def test_missing_scalar_confidence_keeps_threshold_behavior(self):
        for fields in ({}, {"confidence": None}):
            for probabilities in ({}, {"probabilities": {}}):
                for threshold, status in ((0, "scored"), (0.9, "abstained")):
                    with self.subTest(fields=fields, probabilities=probabilities, threshold=threshold):
                        result = interpret(
                            {"answers": {"route": {**self.answer, **fields, **probabilities}}},
                            {**self.binding, "minimum_confidence": threshold},
                            {},
                        )
                        self.assertEqual(result["status"], status)
                        if status == "abstained":
                            self.assertNotIn("answers", result)

    def test_invalid_scalar_confidence_rejected(self):
        for confidence in (
            -0.01, 1.01, -(10 ** 400), 10 ** 400,
            float("nan"), float("inf"), -float("inf"), "0.9", [], {},
        ):
            for fields in ({}, {"probabilities": {}}):
                with self.subTest(confidence=confidence, fields=fields):
                    with self.assertRaisesRegex(ValueError, "Invalid decision confidence"):
                        interpret(
                            {"answers": {"route": {
                                **self.answer, **fields, "confidence": confidence
                            }}},
                            self.binding,
                            {},
                        )

    def test_numeric_scalar_confidence_for_other_answer_types(self):
        for kind, answer, criteria in (
            ("noul", True, None),
            ("noul", False, None),
            ("score", 0, ["Low", "High"]),
            ("score", 1, ["Low", "High"]),
        ):
            question = {**self.question, "type": kind, "criteria": criteria}
            binding = {**self.binding, "questions": {"route": question}}
            for confidence, status in ((0.8999, "abstained"), (0.9, "scored"), (1, "scored")):
                for fields in ({}, {"probabilities": {}}):
                    with self.subTest(kind=kind, answer=answer, confidence=confidence, fields=fields):
                        item = {"type": kind, "answer": answer, "confidence": confidence, **fields}
                        result = interpret({"answers": {"route": item}}, binding, {})
                        self.assertEqual(result["status"], status)
                        if status == "scored":
                            self.assertEqual(result["answers"]["route"], item)
                        else:
                            self.assertNotIn("answers", result)

    def test_selected_answer_probability_takes_precedence_over_scalar(self):
        for probabilities, status in (
            ({"keep": 0.9, "repair": 0.05, "decline": 0.05}, "scored"),
            ({"keep": 0.05, "repair": 0.9, "decline": 0.05}, "abstained"),
        ):
            for confidence in (True, False, 0, 1, "ignored"):
                with self.subTest(probabilities=probabilities, confidence=confidence):
                    answer = {
                        **self.answer,
                        "confidence": confidence,
                        "probabilities": probabilities,
                    }
                    result = interpret({"answers": {"route": answer}}, self.binding, {})
                    self.assertEqual(result["status"], status)
                    if status == "scored":
                        self.assertEqual(result["answers"]["route"], answer)
                    else:
                        self.assertNotIn("answers", result)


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
