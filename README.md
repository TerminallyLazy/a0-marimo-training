# Model Training for Agent Zero

[Download the plugin ZIP](https://github.com/TerminallyLazy/a0-marimo-training/releases/latest). Install it in **Settings → Plugins** in Agent Zero v3. Select a chat and open **Model Training** in the right sidebar. A project shares its notebooks, runs and datasets across its chats. Outside a project they belong to the selected chat.

## Train or fine-tune a model

1. **Notebook** opens the native marimo editor. Choose **Connect** to create a managed local notebook or connect one already running. For molab, choose **Open molab in Browser**, sign in, attach the GPU in the notebook header, and paste **Pair with an agent → Prompt → Copy prompt** into the canvas. Once connected, edit cells, run them and inspect their outputs in the sidebar. If marimo shows **Take over**, it has another editor attached. Use **Reconnect** after a hosted session changes. [molab runtime guide](https://docs.marimo.io/guides/molab/)
2. **Models** searches Unsloth and Hugging Face as you type. You can browse before choosing a chat. Selecting Ollama or LM Studio automatically checks Agent Zero’s configured provider URLs and the local host and container addresses. The picker shows the responding server and its installed models. For a custom URL, open **Server settings**. Choose **Download** to stage weights on the selected notebook or **Use model** to pass the repository ID to the trainer. For a local inference package such as GGUF, **Find training weights** opens a search for its source model. Confirm the architecture and publisher. You can also choose a compatible model directory already on the runtime.
3. **Datasets** builds a JSONL file from saved Agent Zero sources. You can also use your own JSONL via the **New run** form or a path on the notebook. Select **Preview examples** to inspect the examples before training.
4. **Runs → New run** supports instruction fine-tuning, continued pretraining, Unsloth decision-model fine-tuning and training a causal language model from scratch. The scratch recipe takes the selected configuration and tokenizer, initializes all weights and saves a full model. Choose the notebook, dataset and training settings, then start. Custom notebook training loops can report their own progress through the tracking cell.
5. **Artifacts** collects checkpoints, adapters and full models. For compatible language models you can compare a prompt with the base model, export merged weights or GGUF, and load the result in an inference server of your choice. Applying a model in Agent Zero is optional.

## Build a dataset from chats and knowledge

Open **Datasets → New dataset**, choose a format, and select a scope. **Current workspace** shows the current chat or project and configured knowledge. **All saved chats and knowledge** also offers other saved chats and project knowledge folders. Filter by chat, filename or project, then use **Select all shown** or select individual sources.

| Format | What becomes a training example |
| --- | --- |
| Instruction fine-tuning | A completed user prompt and final assistant reply. A knowledge passage starts as a possible answer and needs a reviewer to supply the question. |
| Training text | The text of a completed exchange or a knowledge passage, suitable for continued pretraining or training from scratch. |
| Labeled decisions | The user request or knowledge passage becomes the state. Define a choice, a yes/no question or an ordered score. Each example needs a reviewer to supply the correct answer. The state can also be edited as structured JSON to match the intended Agent Zero job. |

Choose **Build review draft**. The builder processes the selection locally, masks known credentials and common token patterns, and removes duplicate examples. It reads completed exchanges and skips internal reasoning and raw tool messages. Review source names and excerpts, edit examples, and include the rows you want. Historical assistant answers can contain mistakes. Source documents can contain sensitive text beyond the credential patterns.

**Save included examples as JSONL** creates a version with a SHA-256 digest. **Download JSONL** gives you the training file. **Source index** links each row to its original chat turn or document passage. **Copy to … and configure run** transfers that version to the selected runtime and fills in the run form. Building a draft and saving a version happen locally. With two or more source groups, the trainer keeps a chat or document entirely in training or evaluation. A single source uses a seeded row split.

## Watch a run

The dashboard updates as the worker reports measurements. Hover or tap a point to read its value. Select a point or use the sample slider to inspect one step. **Latest** resumes following the run. Toggle training and evaluation independently and select the last 25 or 100 steps for long runs. Available graphs depend on the trainer's measurements. Stop and resume supported runs at a saved checkpoint. Collect hosted checkpoints before a temporary molab session ends.

The WASM report preserves the run for interactive viewing in a browser. Extract the ZIP and serve it over HTTP. **Bundle offline runtime** includes Python and the report’s pinned dependencies. The first offline export downloads and verifies them. Later exports reuse the notebook guest’s cache. [marimo WASM hosting](https://docs.marimo.io/guides/publishing/self_host_wasm/)

## Control a run from chat

With an execution-enabled notebook selected, a parent agent or subagent can load **unsloth-training** to search for weights, preview a dataset, start a run, stop at a checkpoint, resume, evaluate and collect exports. **marimo-pair** gives an authorized agent access to notebook cells, outputs, widgets and Python. A monitor with **training-observer** can inspect progress, evaluation, the full recorded event stream and worker log, and artifact file checksums. The monitor can poll independently while the dashboard is closed.

For example, ask “Use the reviewed dataset I copied to the notebook. Run a short decision fine-tune, have a subagent monitor loss and checkpoints, then collect the adapter and report its held-out results.” The user chooses the notebook connection and GPU allocation, which private Agent Zero sources to send, and whether to apply a trained model in Agent Zero.

## Apply a model in Agent Zero

For a **chat model**, load the saved language model in an OpenAI-compatible inference server. Under **Artifacts → Chat model endpoint**, select its loaded model. The plugin verifies a completion and applies Agent Zero’s per-chat override. Model Configuration must allow chat overrides.

For a **decision model**, first use **Artifacts → Try a decision** on examples from the intended task. To make it available to Agent Zero, expand **Apply this decision model in Agent Zero**, describe the task, select the job and trained questions, set a minimum confidence, and enable **Use for agent decisions**. The selection is tied to the adapter manifest. The worker checks the exported files before loading them. Keep the original base model and tokenizer available when moving a LoRA decision adapter to another machine. To serve it independently of the notebook, use **Apply an external decision model in Agent Zero** with an Unsloth Decision API base URL and served model name. The studio probes the assigned question before saving the connection. [Unsloth decision training](https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth) · [Unsloth Decision API](https://unsloth.ai/docs/models/decision-laya)

| Assigned job | Input to the decision model |
| --- | --- |
| Verification | The goal, evidence observed so far and available verification checks |
| Tool selection | The request and available tools permitted for the acting agent |
| Retrieval | The request and sources the acting agent can access |
| Custom scoring | The text or structured state defined by the training task |

Parent agents and subagents can use the **decision-inference** skill to call the saved job. A routing model answers one trained choice question. The tool abstains when its answer is outside the supplied candidates or below the configured threshold. Agent Zero’s ordinary permission checks govern the actual tool call. Evaluate on representative held-out cases before assigning a model to a real job.

[See the release verification and synthetic training results.](docs/verification.md)

## Runtime and storage

New connections enable **Allow agent and subagent execution** by default. A user can switch this off or change it later. Reconnecting preserves the setting. Tool Access can restrict an agent to the observer skill. The adapted Pair skill lets authorized agents run Python as the notebook user. Connection tokens are stored in Agent Zero Secrets. The embedded editor uses a short-lived, isolated session. [marimo Pair skill and license](https://github.com/marimo-team/marimo-pair/tree/f7b86bdceddbeb868cdde3343cf964762438117e)

The first local notebook provisions a private Python 3.12 guest with marimo 0.26.1 and requires registry and PyPI access. Training packages install on the selected CUDA machine. A separate NVIDIA workstation can connect via its HTTPS Pair endpoint. **Notebook** reports the device visible to the kernel. The managed local notebook mounts its dedicated workspace.

Project datasets and artifacts live in the project's `model-training/` folder. Chat-only data lives under `usr/plugin_data/marimo_training/` in a directory scoped to that chat. Remote workers store resumable checkpoints, logs and manifests in `.a0-training/`. Removing the plugin removes its managed guests and retains saved notebooks, collected artifacts and run records. Stop an active hosted worker explicitly before uninstalling.

The plugin and thumbnails use the supplied marimo logo. The picker uses the Unsloth and Hugging Face marks and Ollama and LM Studio icons. Licenses for bundled charts and provider icons are in `webui/vendor/`. [Unsloth](https://github.com/unslothai/unsloth) · [Hugging Face](https://huggingface.co/brand) · [Lobe Icons](https://github.com/lobehub/lobe-icons)
