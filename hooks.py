"""The notebook guest provisions its pinned environment on first use."""


def install():
    from importlib.util import find_spec
    from pathlib import Path

    root = Path(__file__).resolve().parent
    # Early v3 releases discover tools from files and lack the later skill-tool registry.
    if find_spec("helpers.skill_tools") is None:
        import json
        import yaml

        (root / "tools").mkdir(exist_ok=True)
        (root / "prompts").mkdir(exist_ok=True)
        for skill, handler in [
            ("decision-inference", "DecisionAction"),
            ("marimo-pair", "NotebookAction"),
            ("unsloth-training", "TrainerAction"),
            ("training-observer", "TrainingAction"),
        ]:
            front = (
                (root / "skills" / skill / "SKILL.md").read_text().split("---", 2)[1]
            )
            meta = yaml.safe_load(front)
            declaration = meta["metadata"]["tool"]
            name = declaration["name"]
            wrapper = (
                "from usr.plugins.marimo_training.helpers import agent_tools\n\n"
                f"class Handler(agent_tools.{handler}):\n    required_skill = {skill!r}\n"
            )
            (root / "tools" / (name + ".py")).write_text(wrapper)
            prompt = f"### {name}\n\n{meta['description']} Load the {skill} skill to use this tool.\n\nInput schema for tool_args:\n"
            (root / "prompts" / ("agent.system.tool." + name + ".md")).write_text(
                prompt + "```json\n" + json.dumps(declaration["parameters"]) + "\n```\n"
            )
    return True


def disable():
    from usr.plugins.marimo_training.helpers.editor import revoke_editors
    from usr.plugins.marimo_training.helpers.local import cleanup

    revoke_editors()
    cleanup(remove=False)


def uninstall():
    from usr.plugins.marimo_training.helpers.editor import revoke_editors
    from usr.plugins.marimo_training.helpers.local import cleanup

    revoke_editors()
    cleanup(remove=True)
