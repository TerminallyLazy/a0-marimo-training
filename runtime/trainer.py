"""Runs inside the selected notebook machine. Each invocation owns one run directory."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False))
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(root):
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            files.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": digest(path),
                }
            )
    return files


def source_holdout(groups, spec):
    import random

    if any(not isinstance(group, str) or not group for group in groups):
        return None
    distinct = sorted(set(groups))
    if len(distinct) < 2:
        return None
    random.Random(spec["seed"]).shuffle(distinct)
    held = set(
        distinct[
            : max(
                1, min(len(distinct) - 1, round(len(distinct) * spec["eval_fraction"]))
            )
        ]
    )
    return (
        [i for i, g in enumerate(groups) if g not in held],
        [i for i, g in enumerate(groups) if g in held],
    )


def train(folder, spec, resume):
    import unsloth
    from unsloth import FastLanguageModel, FastDecisionModel, DecisionTrainer
    import torch
    from datasets import load_dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable to PyTorch in this runtime.")
    probe = torch.ones((16, 16), device="cuda", requires_grad=True)
    (probe @ probe).sum().backward()
    del probe
    model_path = spec["model"]
    decision = spec["recipe"] == "decision"
    field = "messages" if spec["recipe"] == "instruction" else "text"
    partition = "record"
    if not decision:
        dataset = load_dataset("json", data_files=spec["dataset"], split="train")
        if len(dataset) < 2 or field not in dataset.column_names:
            raise ValueError("Provide at least two rows with a " + field + " column.")
        groups = (
            source_holdout(dataset["_a0_source_group"], spec)
            if "_a0_source_group" in dataset.column_names
            else None
        )
        if groups:
            from datasets import DatasetDict

            split = DatasetDict(
                {"train": dataset.select(groups[0]), "test": dataset.select(groups[1])}
            )
            partition = "source"
        else:
            split = dataset.train_test_split(
                test_size=spec["eval_fraction"], seed=spec["seed"]
            )
    precision = spec["precision"]
    bf16 = (
        torch.cuda.is_bf16_supported() if precision == "auto" else precision == "bf16"
    )
    if bf16 and not torch.cuda.is_bf16_supported():
        raise ValueError("The selected device does not support bfloat16.")
    loader = FastDecisionModel if decision else FastLanguageModel
    if spec["recipe"] == "scratch":
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoTokenizer,
            set_seed,
        )

        options = {"revision": spec.get("revision") or None, "trust_remote_code": False}
        architecture = AutoConfig.from_pretrained(model_path, **options)
        if getattr(architecture, "quantization_config", None):
            raise ValueError(
                "Choose an unquantized architecture for training from scratch."
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path, **options)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        set_seed(spec["seed"])
        model = AutoModelForCausalLM.from_config(architecture, trust_remote_code=False)
    else:
        model, tokenizer = loader.from_pretrained(
            model_name=model_path,
            revision=spec.get("revision") or None,
            max_seq_length=spec["sequence"],
            dtype=torch.bfloat16 if bf16 else torch.float16,
            load_in_4bit=spec["qlora"],
            trust_remote_code=False,
        )
        model = loader.get_peft_model(
            model,
            r=spec["rank"],
            lora_alpha=spec["alpha"],
            target_modules=spec["modules"],
            lora_dropout=0,
            bias="none",
            random_state=spec["seed"],
            use_gradient_checkpointing="unsloth"
            if spec["gradient_checkpointing"]
            else False,
        )
    if decision:
        with Path(spec["dataset"]).open() as source:
            schemas = {}
            origins = []
            for line in source:
                if not line.strip():
                    continue
                record = json.loads(line)
                origins.append(record.get("_a0_source_group", ""))
                questions = record["questions"]
                if isinstance(questions, str):
                    questions = json.loads(questions)
                key = json.dumps(questions, sort_keys=True)
                if key not in schemas and len(schemas) < 128:
                    schemas[key] = questions
            write_json(folder / "decision_questions.json", list(schemas.values()))
        groups = source_holdout(origins, spec)

        def records(indices=None):
            with Path(spec["dataset"]).open() as stream:
                for i, line in enumerate(line for line in stream if line.strip()):
                    if indices is None or i in indices:
                        yield json.loads(line)

        if groups:
            training, train_report = loader.build_dataset(
                records(set(groups[0])), tokenizer, model
            )
            held, eval_report = loader.build_dataset(
                records(set(groups[1])), tokenizer, model
            )
            report = {
                **train_report,
                "skipped": train_report["skipped"] + eval_report["skipped"],
                "total": train_report["total"] + eval_report["total"],
                "truncated": train_report["truncated"] + eval_report["truncated"],
                "json_text_states": train_report["json_text_states"]
                + eval_report["json_text_states"],
                "reason": train_report.get("reason") or eval_report.get("reason"),
            }
            partition = "source"
        else:
            items, report = loader.build_dataset(records(), tokenizer, model)
            training, held = loader.split_holdout(
                items, seed=spec["seed"], fraction=spec["eval_fraction"]
            )
        if report["skipped"]:
            raise ValueError(
                f"Unsloth skipped {report['skipped']} decisions; check the dataset."
            )
        if len(held) < 2 or not training:
            raise ValueError(
                "Increase the dataset or evaluation fraction to hold out at least two records."
            )
        split = {"train": training, "test": held}
        before = loader.evaluate(model, tokenizer, held)
        write_json(
            folder / "decision_metrics.json", {"before": before, "dataset": report}
        )
    elif field == "messages":
        if not tokenizer.chat_template:
            raise ValueError(
                "Set a chat template on the base tokenizer before instruction tuning."
            )
        split = split.map(
            lambda row: {
                "text": tokenizer.apply_chat_template(
                    row["messages"], tokenize=False, add_generation_prompt=False
                )
            },
            remove_columns=dataset.column_names,
        )
    started = time.time()

    def event(kind, step, **metrics):
        import math

        row = {"kind": kind, "step": step, "time": time.time(), "total": spec["steps"]}
        row.update(
            {
                k: v
                for k, v in metrics.items()
                if isinstance(v, (str, int, float))
                and (not isinstance(v, float) or math.isfinite(v))
            }
        )
        with (folder / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    class Monitor(TrainerCallback):
        last_tokens = None
        last_time = None

        def on_log(self, args, state, control, logs=None, **kwargs):
            sample = dict(logs or {})
            free, total = torch.cuda.mem_get_info()
            now = time.monotonic()
            tokens = getattr(state, "num_input_tokens_seen", 0)
            if self.last_time is not None and tokens > self.last_tokens:
                sample["tokens_per_second"] = (tokens - self.last_tokens) / max(
                    0.001, now - self.last_time
                )
            self.last_time, self.last_tokens = now, tokens
            try:
                sample["gpu_percent"] = torch.cuda.utilization()
            except (ImportError, RuntimeError, AttributeError):
                pass
            event(
                "metrics",
                state.global_step,
                vram_used=total - free,
                vram_total=total,
                elapsed=round(time.time() - started, 1),
                **sample,
            )

        def on_step_end(self, args, state, control, **kwargs):
            if (folder / "stop").exists():
                control.should_save = True
                control.should_training_stop = True

        def on_save(self, args, state, control, **kwargs):
            name = f"checkpoint-{state.global_step}"
            checkpoint = folder / name
            if not (checkpoint / "trainer_state.json").is_file():
                raise RuntimeError("Checkpoint did not finish writing")
            write_json(folder / (name + ".manifest.json"), manifest(checkpoint))
            event("checkpoint", state.global_step, name=name)

    cadence = min(spec["save_steps"], spec["steps"])
    import inspect

    config = dict(
        output_dir=str(folder),
        per_device_train_batch_size=spec["batch"],
        gradient_accumulation_steps=spec["accumulation"],
        max_steps=spec["steps"],
        learning_rate=spec["learning_rate"],
        seed=spec["seed"],
        logging_steps=1,
        save_strategy="steps",
        save_steps=cadence,
        eval_strategy="steps",
        eval_steps=cadence,
        fp16=not bf16,
        bf16=bf16,
        report_to="none",
        gradient_checkpointing=spec["gradient_checkpointing"],
        include_num_input_tokens_seen=True,
    )
    if decision:
        from transformers import TrainingArguments

        arguments = TrainingArguments(**config)
        trainer_class = DecisionTrainer
    else:
        config[
            "max_length"
            if "max_length" in inspect.signature(SFTConfig).parameters
            else "max_seq_length"
        ] = spec["sequence"]
        arguments = SFTConfig(dataset_text_field="text", **config)
        trainer_class = SFTTrainer
    trainer = trainer_class(
        model=model,
        processing_class=tokenizer,
        args=arguments,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        callbacks=[Monitor()],
    )
    write_json(
        folder / "environment.json",
        {
            "holdout_by": partition,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "unsloth": unsloth.__version__,
            "base": model_path,
            "model_commit": getattr(
                getattr(model, "config", None), "_commit_hash", None
            ),
            "data_sha256": digest(Path(spec["dataset"])),
            "train_rows": len(split["train"]),
            "eval_rows": len(split["test"]),
        },
    )
    trainer.train(resume_from_checkpoint=str(folder / resume) if resume else None)
    if (folder / "stop").exists():
        return "stopped"
    if decision:
        after = loader.evaluate(model, tokenizer, held)
        calibration = loader.calibrate(model, tokenizer, held)
        write_json(
            folder / "decision_metrics.json",
            {
                "before": before,
                "after": after,
                "calibration": calibration,
                "dataset": report,
            },
        )
        event(
            "evaluation",
            trainer.state.global_step,
            accuracy=after["accuracy"],
            ece=calibration["ece"],
            eval_loss=after["loss"],
        )
    artifact = "model" if spec["recipe"] == "scratch" else "adapter"
    target = folder / artifact
    model.save_pretrained(target)
    tokenizer.save_pretrained(target)
    write_json(folder / (artifact + ".manifest.json"), manifest(target))
    event("export", trainer.state.global_step, name=artifact)
    return "completed"


def export(folder, spec, action):
    if action == "predict":
        from unsloth import FastDecisionModel

        model, tokenizer = FastDecisionModel.from_pretrained(
            model_name=str(folder / "adapter"),
            max_seq_length=spec["sequence"],
            load_in_4bit=spec["qlora"],
        )
        FastDecisionModel.for_inference(model)
        request = json.loads((folder / "request.json").read_text())
        result = FastDecisionModel.predict(
            model, tokenizer, request["state"], request["questions"]
        )
        write_json(folder / "prediction.json", result)
        return
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(folder / "adapter"), max_seq_length=spec["sequence"]
    )
    if action == "compare":
        FastLanguageModel.for_inference(model)
        prompt = (folder / "prompt.txt").read_text()
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        def generate():
            output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
            return tokenizer.decode(
                output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
            )

        with model.disable_adapter():
            base = generate()
        write_json(
            folder / "comparison.json",
            {"prompt": prompt, "base": base, "tuned": generate()},
        )
    else:
        target = folder / action
        if action == "gguf":
            # Select the complete converter release, including its Python modules.
            tag = os.environ.setdefault(
                "UNSLOTH_LLAMA_CPP_CONVERTER_TAG", "b12966-mix-e49c75f"
            )
            if sys.flags.safe_path:
                # molab omits the script directory from sys.path. Give the converter
                # just its own verified modules while preserving Python safe-path mode.
                from unsloth_zoo.llama_cpp import _stage_converter_sources

                sources = os.environ.get(
                    "UNSLOTH_LLAMA_CPP_SCRIPTS_DIR"
                ) or _stage_converter_sources(tag)
                if not sources:
                    raise ValueError(
                        f"Could not stage the llama.cpp converter for {tag}."
                    )
                os.environ["UNSLOTH_LLAMA_CPP_SCRIPTS_DIR"] = str(sources)
                paths = [
                    str(sources),
                    *os.environ.get("PYTHONPATH", "").split(os.pathsep),
                ]
                os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
            with tempfile.TemporaryDirectory(dir=folder, prefix=".convert-") as temp:
                stage = Path(temp)
                result = model.save_pretrained_gguf(
                    str(stage / "merge"), tokenizer, quantization_method="q4_k_m"
                )
                output = Path(result["gguf_directory"]).resolve()
                weights = sorted(output.glob("*.gguf"))
                if not weights:
                    raise ValueError("Unsloth produced no GGUF weights.")
                ready = stage / "weights"
                ready.mkdir()
                for weight in weights:
                    with weight.open("rb") as stream:
                        if stream.read(4) != b"GGUF":
                            raise ValueError(f"Invalid GGUF file: {weight.name}")
                    shutil.move(weight, ready / weight.name)
                previous = stage / "previous"
                if target.exists():
                    target.rename(previous)
                try:
                    ready.rename(target)
                except OSError:
                    if previous.exists():
                        previous.rename(target)
                    raise
        else:
            model.save_pretrained_merged(
                str(target), tokenizer, save_method="merged_16bit"
            )
        write_json(folder / (action + ".manifest.json"), manifest(target))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "action", choices=["train", "resume", "gguf", "merged", "compare", "predict"]
    )
    parser.add_argument("checkpoint", nargs="?", default="")
    args = parser.parse_args()
    folder = args.folder.resolve()
    inherited = os.environ.pop("A0_TRAIN_LOCK_FD", None)
    lock = (
        os.fdopen(int(inherited), "a")
        if inherited
        else (folder / ".worker.lock").open("a")
    )
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = json.loads((folder / "spec.json").read_text())

    def state(status, detail=""):
        write_json(
            folder / "state.json",
            {
                "status": status,
                "time": time.time(),
                "pid": os.getpid(),
                "detail": detail,
                "action": args.action,
            },
        )

    try:
        state("preparing")
        env = folder.parents[1] / "trainer-env"
        python = env / "bin/python"
        if Path(sys.prefix).resolve() != env.resolve():
            import shutil
            import site
            from importlib import metadata

            if not shutil.which("nvidia-smi"):
                raise ValueError(
                    "Attach a CUDA GPU to this notebook and reconnect before training."
                )
            with (env.parent / ".packages.lock").open("a") as packages:
                fcntl.flock(packages, fcntl.LOCK_EX)
                if not (env / ".ready-2026.12.3").exists():
                    if not python.exists():
                        subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "venv",
                                "--system-site-packages",
                                str(env),
                            ],
                            check=True,
                        )
                    library = subprocess.check_output(
                        [
                            str(python),
                            "-c",
                            "import sysconfig; print(sysconfig.get_path('purelib'))",
                        ],
                        text=True,
                    ).strip()
                    (Path(library) / "notebook-runtime.pth").write_text(
                        "\n".join(site.getsitepackages()) + "\n"
                    )
                    pins = []
                    for name in ("torch", "torchvision"):
                        try:
                            version = metadata.version(name)
                        except metadata.PackageNotFoundError:
                            continue
                        pins.append(name + "==" + version.split("+")[0])
                    constraints = env / "runtime-constraints.txt"
                    constraints.write_text("\n".join(pins) + "\n")
                    subprocess.run(
                        [
                            str(python),
                            "-m",
                            "pip",
                            "install",
                            "--disable-pip-version-check",
                            "--constraint",
                            str(constraints),
                            "unsloth==2026.12.3",
                            "unsloth-zoo==2026.12.2",
                        ],
                        check=True,
                    )
                    (env / ".ready-2026.12.3").touch()
            os.set_inheritable(lock.fileno(), True)
            os.environ["A0_TRAIN_LOCK_FD"] = str(lock.fileno())
            os.execv(str(python), [str(python), __file__, *sys.argv[1:]])
        state("running")
        if args.action in {"train", "resume"}:
            status = train(folder, spec, args.checkpoint)
        else:
            export(folder, spec, args.action)
            status = "completed"
        state(status)
    except Exception as exc:
        traceback.print_exc()
        state("failed", str(exc)[-1600:])
        raise


if __name__ == "__main__":
    main()
