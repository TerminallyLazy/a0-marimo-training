import asyncio
from pathlib import Path

from flask import send_file
from helpers.api import ApiHandler
from agent import AgentContext
from usr.plugins.marimo_training.helpers.service import Workspace


class Training(ApiHandler):
    async def process(self, input, request):
        context = AgentContext.get(input.get("chat", ""))
        action = input.get("action")

        def dispatch():
            if action == "model_search" and not input.get("chat"):
                from helpers import plugins
                from usr.plugins.marimo_training.helpers.catalog import search

                if "marimo_training" not in plugins.get_enabled_plugins(None):
                    raise ValueError("Enable Model Training to browse models.")
                return search(None, input.get("params") or {})
            workspace = Workspace(context)
            try:
                if action in {"download_dataset", "download_provenance"}:
                    from usr.plugins.marimo_training.helpers.datasets import exported

                    path = exported(
                        workspace, (input.get("params") or {}).get("export")
                    )
                    return (
                        path
                        if action == "download_dataset"
                        else path.with_name("sources.jsonl")
                    )
                if action == "download_report":
                    run = workspace.db.execute(
                        "SELECT id FROM runs WHERE id=?", (input.get("run"),)
                    ).fetchone()
                    if not run:
                        raise ValueError("Select a run in this project.")
                    suffix = "-offline.zip" if input.get("offline") is True else ".zip"
                    path = workspace.data / "reports" / (run[0] + suffix)
                    if not path.is_file():
                        raise ValueError("Export the report first.")
                    return path
                operation = "endpoint_use" if action == "chat_activate" else action
                result = workspace.operate(operation, input.get("params") or {})
                if operation == "summary" and workspace.context is context:
                    from usr.plugins.marimo_training.helpers.advisory import available, profile_for

                    profile = profile_for(context.id)
                    if available(workspace, result.get("decision"), profile):
                        result["advisory"] = profile["assignment"]
                return result
            finally:
                workspace.db.close()

        try:
            value = await asyncio.to_thread(dispatch)
            if action == "chat_activate":
                from plugins._model_config.api.model_override import ModelOverride
                from plugins._model_config.helpers import model_config

                if not model_config.is_chat_override_allowed(context.agent0):
                    raise ValueError(
                        "Enable per-chat overrides in Agent Zero Model Configuration."
                    )
                current = context.get_data("chat_model_override") or {}
                effective = model_config.get_effective_config(context.agent0)
                # A named preset can supply several model roles. Carry these across when
                # replacing its chat slot. Raw overrides retain their other explicit slots.
                override = {"chat": value}
                for slot, section in model_config.PRESET_SLOT_CONFIG_SECTIONS.items():
                    if slot == "chat":
                        continue
                    config = (
                        effective.get(section)
                        if current.get("preset_name") or slot == "vision"
                        else current.get(slot)
                    )
                    if config:
                        override[slot] = config
                native = ModelOverride(self.app, self.thread_lock)

                async def select(operation, previous=None):
                    return await native.process(
                        {
                            "context_id": context.id,
                            "action": operation,
                            "override": previous,
                        },
                        request,
                    )

                applied = await select("set", override)
                if not isinstance(applied, dict) or not applied.get("ok"):
                    raise ValueError("Agent Zero declined the chat model selection.")
                resolved = model_config.get_chat_model_config(context.agent0)
                if any(
                    resolved.get(key) != value[key]
                    for key in ("provider", "name", "api_base")
                ):
                    await select("set" if current else "clear", current)
                    raise ValueError(
                        "Agent Zero could not resolve this chat model. The previous selection was restored."
                    )
                return {"result": {"name": value["name"]}}
            if isinstance(value, Path):
                return send_file(
                    value,
                    as_attachment=True,
                    download_name="training-report.zip"
                    if action == "download_report"
                    else value.name,
                )
            return {"result": value}
        except Exception as exc:
            return {"error": str(exc)[:2000]}
