"""The saved job determines the input, questions and interpretation of a decision."""

import json
import math

JOBS = {
    "verification": ("goal", "evidence", "allowed_checks"),
    "tool_selection": ("request", "allowed_tools"),
    "retrieval": ("request", "allowed_sources"),
    "custom": (),
}
CANDIDATES = {
    "verification": "allowed_checks",
    "tool_selection": "allowed_tools",
    "retrieval": "allowed_sources",
}


def contract(p):
    job = p.get("job")
    purpose = str(p.get("purpose", "")).strip()
    questions = p.get("questions")
    threshold = p.get("minimum_confidence", 0)
    if job not in JOBS or not purpose or len(purpose) > 300:
        raise ValueError(
            "Select a decision job and describe when the agent should use it."
        )
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise ValueError("Minimum confidence must be between 0 and 1.")
    if (
        not isinstance(questions, dict)
        or not 1 <= len(questions) <= 32
        or len(json.dumps(questions)) > 30000
    ):
        raise ValueError(
            "Provide the named questions this model was trained to answer."
        )
    for name, q in questions.items():
        if (
            not name
            or not isinstance(q, dict)
            or q.get("type") not in {"choice", "noul", "score"}
            or not isinstance(q.get("instructions"), str)
            or not q["instructions"].strip()
        ):
            raise ValueError("Each question needs a type and instructions.")
        criteria = q.get("criteria")
        if q["type"] == "choice" and (
            not isinstance(criteria, dict)
            or len(criteria) < 2
            or not all(isinstance(v, str) for v in criteria.values())
        ):
            raise ValueError("A choice question needs at least two named alternatives.")
        if q["type"] == "score" and (
            not isinstance(criteria, list) or len(criteria) < 2
        ):
            raise ValueError("A score question needs an ordered list of levels.")
    if job in CANDIDATES and (
        len(questions) != 1 or next(iter(questions.values()))["type"] != "choice"
    ):
        raise ValueError(
            "For this routing job, select one trained choice question. Use Custom scoring for other outputs."
        )
    return {"job": job, "questions": questions, "minimum_confidence": threshold}


def validate_input(binding, job, state, questions):
    if not binding.get("job"):
        raise ValueError(
            "Assign a job to this decision model in Artifacts before using it."
        )
    if job != binding["job"]:
        raise ValueError(
            "This model is assigned to "
            + binding["job"]
            + ". Use it only for that job."
        )
    if questions is not None and questions != binding["questions"]:
        raise ValueError("Questions must match the saved decision job.")
    required = JOBS[job]
    if required and (
        not isinstance(state, dict) or any(not state.get(k) for k in required)
    ):
        raise ValueError("This job needs a state with " + ", ".join(required) + ".")
    if job in CANDIDATES:
        choices = state[CANDIDATES[job]]
        if (
            not isinstance(choices, list)
            or not choices
            or not all(isinstance(x, str) and x for x in choices)
        ):
            raise ValueError("Supply the allowed candidates as a list of names.")
    return binding["questions"]


def interpret(result, binding, state):
    import copy

    result = copy.deepcopy(result)
    answers = result.get("answers", {})
    if not isinstance(answers, dict) or set(answers) != set(binding["questions"]):
        raise ValueError("The decision model returned unexpected questions.")
    for name, q in binding["questions"].items():
        a = answers[name]
        if not isinstance(a, dict) or a.get("type") != q["type"]:
            raise ValueError("The decision model returned an unexpected answer type.")
        probabilities = a.get("probabilities", {})
        if not isinstance(probabilities, dict) or any(
            type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1
            for v in probabilities.values()
        ):
            raise ValueError("The model returned invalid probabilities.")
        if probabilities:
            if q["type"] == "noul":
                labels = {"true", "false"}
            elif q["type"] == "choice":
                labels = set(q["criteria"])
            else:
                labels = {str(i) for i in range(len(q["criteria"]))}
            # Studio rounds each class probability to four decimal places.
            tolerance = len(labels) * 0.00005 + 1e-6
            if (
                set(probabilities) != labels
                or abs(sum(probabilities.values()) - 1) > tolerance
            ):
                raise ValueError(
                    "The probabilities do not cover the trained alternatives."
                )
        answer = a.get("answer")
        if q["type"] == "choice" and (
            not isinstance(answer, str) or answer not in q["criteria"]
        ):
            raise ValueError("The model returned an unknown choice.")
        if q["type"] == "noul" and not isinstance(answer, bool):
            raise ValueError("The model returned an invalid binary answer.")
        if q["type"] == "score" and (
            not isinstance(answer, int)
            or isinstance(answer, bool)
            or not 0 <= answer < len(q["criteria"])
        ):
            raise ValueError("The model returned an unknown score level.")
        confidence = probabilities.get(
            str(answer).lower() if isinstance(answer, bool) else str(answer),
            a.get("confidence"),
        )
        if confidence is not None and (
            not isinstance(confidence, (float, int)) or not 0 <= confidence <= 1
        ):
            raise ValueError("Invalid decision confidence.")
        eligible = (
            binding["job"] not in CANDIDATES
            or answer in state[CANDIDATES[binding["job"]]]
        )
        if not eligible or (
            binding["minimum_confidence"]
            and (confidence is None or confidence < binding["minimum_confidence"])
        ):
            return {
                "job": binding["job"],
                "status": "abstained",
                "reason": "Choice unavailable for this task."
                if not eligible
                else "Confidence below the configured minimum.",
            }
    return {**result, "status": "scored", "job": binding["job"]}
