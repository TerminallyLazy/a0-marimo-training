"""Serve one exported decision adapter privately on its notebook machine."""

import json
import os
import socket
import sys
from pathlib import Path


def serve(folder, address):
    from unsloth import FastDecisionModel

    spec = json.loads((folder / "spec.json").read_text())
    model, tokenizer = FastDecisionModel.from_pretrained(
        model_name=str(folder / "adapter"),
        max_seq_length=spec["sequence"],
        load_in_4bit=spec["qlora"],
    )
    FastDecisionModel.for_inference(model)
    with socket.socket(socket.AF_UNIX) as server:
        address.unlink(missing_ok=True)
        server.bind(str(address))
        os.chmod(address, 0o600)
        server.listen(8)
        server.settimeout(300)
        while True:
            try:
                connection, _ = server.accept()
            except TimeoutError:
                return
            with connection:
                connection.settimeout(60)
                try:
                    with connection.makefile("rb") as stream:
                        line = stream.readline(262145)
                    if not line.endswith(b"\n") or len(line) > 262144:
                        raise ValueError("Decision request exceeded the size limit.")
                    data = json.loads(line)
                    answers = FastDecisionModel.predict(
                        model, tokenizer, data["state"], data["questions"]
                    )
                    result = {"answers": answers}
                except Exception as error:
                    result = {"error": str(error)[:480]}
                try:
                    connection.sendall(
                        json.dumps(result, allow_nan=False).encode() + b"\n"
                    )
                except OSError:
                    pass


if __name__ == "__main__":
    address = Path(sys.argv[2])
    try:
        serve(Path(sys.argv[1]), address)
    except Exception as error:
        address.with_suffix(".error").write_text(
            type(error).__name__ + ": " + str(error)[:480]
        )
        raise
    finally:
        address.unlink(missing_ok=True)
