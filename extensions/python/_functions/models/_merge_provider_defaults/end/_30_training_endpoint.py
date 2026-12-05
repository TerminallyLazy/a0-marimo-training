from helpers.extension import Extension
from usr.plugins.marimo_training.helpers.inference import runtime_key


class TrainingEndpoint(Extension):
    def execute(self, data, **kwargs):
        args = data.get("args", ())
        provider = (
            args[1]
            if len(args) > 1
            else data.get("kwargs", {}).get("original_provider")
        )
        if provider != "marimo_unsloth":
            return
        _, call = data["result"]
        call["api_key"] = runtime_key(call.get("api_base", ""))
