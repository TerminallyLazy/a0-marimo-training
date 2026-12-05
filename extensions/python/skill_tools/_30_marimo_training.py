from helpers.extension import Extension
from helpers.skill_tools import SkillTool
from usr.plugins.marimo_training.helpers.agent_tools import (
    DecisionAction,
    NotebookAction,
    TrainerAction,
    TrainingAction,
)


class RegisterTraining(Extension):
    def execute(self, bindings, **kwargs):
        for name, skill, factory in [
            ("model_decide", "decision-inference", DecisionAction),
            ("marimo_pair", "marimo-pair", NotebookAction),
            ("unsloth_train", "unsloth-training", TrainerAction),
            ("training_observe", "training-observer", TrainingAction),
        ]:
            bindings[name] = SkillTool("marimo_training", skill, factory)
