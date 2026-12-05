import asyncio
import json

from helpers.tool import Tool, Response
from usr.plugins.marimo_training.helpers.service import Workspace


class TrainingAction(Tool):
    role = "observer"

    async def execute(self, action="summary", params=None, **kwargs):
        required = getattr(self, "required_skill", None)
        if required:
            from helpers import skills

            if required not in skills.get_loaded_skill_names(self.agent):
                return Response(
                    message="Load the " + required + " skill first.", break_loop=False
                )

        def dispatch():
            workspace = Workspace(self.agent.context, self.agent)
            try:
                return workspace.operate(action, params or {}, self.role)
            finally:
                workspace.db.close()

        try:
            value = await asyncio.to_thread(dispatch)
        except Exception as exc:
            value = {"error": str(exc)[:2000]}
        return Response(
            message=json.dumps(value, ensure_ascii=False, default=str), break_loop=False
        )


class NotebookAction(TrainingAction):
    role = "pair"


class TrainerAction(TrainingAction):
    role = "train"


class DecisionAction(TrainingAction):
    role = "decision"

    async def execute(self, state=None, questions=None, job=None, **kwargs):
        return await super().execute(
            "decision_score", {"state": state, "questions": questions, "job": job}
        )
