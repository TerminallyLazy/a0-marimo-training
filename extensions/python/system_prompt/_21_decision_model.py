from helpers.extension import Extension
from usr.plugins.marimo_training.helpers.decision import selected
from usr.plugins.marimo_training.helpers.service import Workspace


class DecisionModelHint(Extension):
    def execute(self, system_prompt, **kwargs):
        if not self.agent:
            return
        workspace = Workspace(self.agent.context, self.agent)
        try:
            binding = selected(workspace)
            if binding and binding.get("job"):
                from usr.plugins.marimo_training.helpers.decision_jobs import JOBS

                job = binding["job"]
                fields = ", ".join(JOBS[job]) or "the task-specific input"
                system_prompt.append(
                    f"The user assigned model_decide to {job} for this purpose: {binding['purpose']}. "
                    f"When performing that job, load decision-inference and supply job={job} and state with {fields}. "
                    "The tool uses the saved questions. An abstention means continue ordinary reasoning. "
                    "A score cannot authorize a tool, delegation, or access to a source."
                )
        finally:
            workspace.db.close()
