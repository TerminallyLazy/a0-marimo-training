# Release verification

## Decision-model training and use

A tiny Llama model trained for 100 steps on a paired molab NVIDIA RTX PRO 6000 Blackwell Server Edition using Unsloth 2026.12.3. The synthetic task asked which check to run for saved or loaded weights. The dataset had 120 records from ten simulated sources. Eight sources went to training and two to evaluation. Each record had a choice, a binary answer and an ordinal score.

| Measurement on 24 held-out records | Before fine-tuning | After fine-tuning |
| --- | ---: | ---: |
| Per-question accuracy | 50% | 100% |
| All three answers correct on the same record | 0% | 100% |
| Loss | 0.693 | 0.229 |

These numbers describe this synthetic task. A model intended to guide real Agent Zero work needs evaluation on examples from its intended deployment.

The trained adapter was assigned the verification job. An Agent Zero parent and subordinate each called the native skill tool with new evidence. Both recommended reloading saved weights and inspecting loaded weights. Both abstained when the predicted check was unavailable and rejected a request to use the verification model for retrieval. The test binding was cleared afterward.

Collection transferred eight adapter files, including the decision head, LoRA weights, tokenizer and calibration settings. All eight checksums matched the files in a separate restore directory. A fresh Unsloth process loaded that directory with the original base available and reproduced all three answers and their probability distributions.

## Parent and subagent control

In a separate synthetic decision fine-tune on the molab Blackwell, a parent called the native trainer to probe the GPU, preview the dataset, and start an 80-step run. A subordinate with the observer skill read live loss, gradient norm, learning rate, tokens per second and GPU memory. The parent requested a stop and the worker saved checkpoint 14. A subordinate with the trainer skill resumed that checkpoint. The parent observed step 80 and the evaluation results. The subordinate collected eight verified adapter files.

Using the 0.2.3 observer, both agents independently read the recorded history. The event stream contained 34,122 bytes and the worker log contained 33,613 bytes, each spanning three tool responses. The observer inspected checksums for the adapter and both checkpoints. Calling stop through the observer tool was rejected. The trainer also retrieved the adapter’s trained question schema. This check used the native skill tools and left decision-model assignment off.

## WebUI and framework

| Workflow | Observed result |
| --- | --- |
| Live charts | A separate 18-step GPU run delivered seven WebSocket updates. Chromium displayed six distinct loss-chart redraws and reached step 18. |
| Model picker | Both Hub catalogs returned 32 results in family searches. An exact Hugging Face link resolved to one model. The picker discovered a running Ollama server, read its installed model and passed a selected Hub model into the run form. |
| Dataset review | Chromium paged forward and back through 12 synthetic examples, including keyboard activation. Refresh showed a visible keyboard-focus outline. All three controls measured 36 pixels tall on desktop and pagination fit a 320-pixel sidebar. |
| GGUF export and use | A fine-tuned language adapter exported to an 8,102,784-byte Q4_K_M GGUF on molab. An isolated Ollama process imported the collected file and generated two tokens. |
| ZIP installation | The Agent Zero v3 installer accepted the archive on framework revision dea4ccc7. All four skill tools resolved and a fresh workspace had decision-model use turned off. |
| Offline report | Chromium opened the exported 21.6 MB report with external networking blocked, rendered the training table, and changed the selected sample. The page made no external requests. |
| Other integrations | LM Studio catalog discovery and the external Unsloth Decision API were exercised with local protocol fixtures. |

Earlier integration runs exercised local and hosted native notebook editing, reviewed chat and knowledge exports, checkpoint resume, training from scratch, language-adapter fine-tuning, and chat inference with merged weights through MLX-LM.
