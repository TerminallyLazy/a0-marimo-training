import asyncio
from agent import AgentContext
from helpers.ws import WsHandler
from usr.plugins.marimo_training.helpers.service import Workspace


class TrainingUpdates(WsHandler):
    listeners = {}

    async def on_disconnect(self, sid):
        task = self.listeners.pop(sid, None)
        if task:
            task.cancel()

    async def process(self, event, data, sid):
        if event not in {"training_watch", "training_unwatch"}:
            return None
        await self.on_disconnect(sid)
        if event == "training_unwatch":
            return {"ok": True}
        chat, run = data.get("chat"), data.get("run")

        def read():
            workspace = Workspace(AgentContext.get(chat))
            try:
                return workspace.operate("observe", {"run": run}, "observer")
            finally:
                workspace.db.close()

        async def watch():
            try:
                while True:
                    view = await asyncio.to_thread(read)
                    await self.emit_to(
                        sid,
                        "training_samples",
                        {"chat": chat, "run": run, "view": view},
                    )
                    await asyncio.sleep(3)
            except (ValueError, RuntimeError):
                await self.emit_to(sid, "training_closed", {"chat": chat, "run": run})

        self.listeners[sid] = asyncio.create_task(watch())
        return {"ok": True}
