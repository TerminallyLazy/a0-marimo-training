from helpers.extension import Extension
from usr.plugins.marimo_training.helpers.editor import install_routes


class TrainingEditor(Extension):
    def execute(self, **kwargs):
        install_routes()
