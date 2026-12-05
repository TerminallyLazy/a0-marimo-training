---
name: unsloth-training
description: "Train a local language model with Unsloth on a paired CUDA notebook or molab Blackwell GPU, checkpoint, evaluate and export it."
metadata:
  tool:
    name: unsloth_train
    parameters:
      type: object
      properties:
        action:
          type: string
          enum: [model_search, model_library, model_download, register, summary, history, artifact_manifest, decision_questions, probe, preview, start, observe, stop, resume, predict, compare, gguf, merged, collect, wasm]
        params:
          type: object
          additionalProperties: true
      required: [action]
---

# Train and evaluate

List project notebooks with `summary`. Use `probe` with `params.notebook` to read the host, available disk and attached GPU. For molab, the notebook header controls allocation. Confirm the live device name, memory and compute capability before choosing a recipe. Plan around the provider session deadline. Select an artifact destination and save completed checkpoints early. The studio exposes dataset upload to users and labels its destination.

Preview a JSONL file on the selected runtime with `{"action":"preview","params":{"notebook":"<id>","dataset":"/path/train.jsonl","recipe":"instruction"}}`. Instruction rows contain a messages list of role/content pairs. Continued pretraining rows contain text. Verify the tokenizer template, split, base revision and precision. Start with short sequences, batch size one and gradient accumulation when device memory is tight.

Use `{"action":"start","params":{"notebook":"<id>","run":"<32 lowercase hex characters>","spec":{"recipe":"instruction","model":"/path/base","dataset":"/path/train.jsonl","steps":100,"save_steps":25,"rank":16,"alpha":32,"qlora":true}}}`. Reuse the same run ID when reconciling an uncertain start. Add sequence, batch, accumulation, learning_rate, precision, seed, eval_fraction, gradient_checkpointing, modules and revision as required. Report the resolved configuration returned by summary. Monitor real loss, throughput, gradient norm, evaluation and GPU memory. Delegate monitoring with the run ID and observer skill.

Use `observe` and `stop` with `params.run`. Resume from a complete checkpoint using `params.checkpoint`, for example `checkpoint-25`. Use `collect` with `run` and `artifact` to save and verify files in Agent Zero. Inspect worker errors before retrying. A lost connection needs reconciliation. After training, use `compare` with a held-out prompt, then inspect both generations via `observe`. Export `gguf` or `merged` and collect that artifact after completion. Use `wasm` to build a browser-readable run report. The inference endpoint serves exported models after the model has been loaded in Unsloth.

For notebook-authored trainers, call `register` with notebook ID, model label and total steps. Run the returned tracking cell in the selected notebook. In the training loop use `with run.training():`, call `run.log(step, loss=..., eval_loss=..., tokens_per_second=...)` from real measurements and honor `run.stop_requested`. Save files in `run.directory / "model"`, then call `run.artifact("model")`. This also works for CPU training. Resume custom trainers using their own saved state.

## Decision models

Use `recipe: decision` to fine-tune an LLM with Unsloth FastDecisionModel and DecisionTrainer. A JSONL record contains `state`, `questions`, and `gold`. Every question has instructions. A `choice` uses a criteria object and a gold option key. A `noul` uses a boolean. A `score` uses an ordered criteria list and a zero-based integer. Questions and gold may also be JSON strings. Preview first. For datasets built from multiple Agent Zero sources, the trainer holds out whole source groups. Single-source datasets and files without group information use a seeded record split. All questions from one record stay together. Inspect before/after accuracy, record accuracy and post-calibration ECE with `observe`. Save the adapter, tokenizer, decision head and temperature configuration together.

Use `predict` with the run ID, a new state and a questions object. Read the answer and distribution for each question from `observe.prediction` after the worker finishes. Use this operation for an exported decision adapter. [Unsloth decision models](https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth)

For model discovery use model_search with source unsloth, huggingface, ollama or lm_studio. Local app catalogs list installed inference models. Find and verify the corresponding training repository before selecting it. model_download accepts notebook and repo. model_library reports bytes and the verified runtime path. For training from random initialization choose recipe scratch and an unquantized architecture with a tokenizer; the worker exports a full model.

Users can prepare JSONL in **Datasets** from saved chats and knowledge files, review or label examples, and copy a version to a named notebook. Use the resulting runtime path for preview and training. The source index stays with the saved dataset in Agent Zero. A run trains independently of model assignment. Applying a decision adapter to a job or replacing the current chat model is a separate user choice.

Use `history` for the complete recorded events or worker log and `artifact_manifest` for the recorded file checksums. Follow the cursor examples in the [observer skill](../training-observer/SKILL.md). Use `decision_questions` with the run ID to retrieve the trained schema before testing an adapter with `predict`.
