"""Run `mdt gate` on a rented GPU via Modal, bring the receipt home.

The gate itself is unchanged: it runs inside the container, launches the HF
job as a subprocess on the GPU, proves the checkpoint, and writes a receipt.
This script only moves the code and the example data up and the report and
receipt back down.

What leaves your machine: the moons_dont_talk package, examples/, and the
generated example data. Nothing else. Cost: a T4 at Modal's list price for a
few minutes.

    modal profile activate <profile>
    modal run examples/modal_gate.py                     # tiny random GPT-2
    modal run examples/modal_gate.py --model EleutherAI/pythia-160m   # real model (downloads on Modal's side)
    modal run examples/modal_gate.py --gpu A10G
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMOTE_ROOT = "/root/mdt"
DEFAULT_GPU = "T4"
TIMEOUT_S = 1200

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", "transformers>=4.30", "tokenizers", "accelerate", "PyYAML>=6.0")
    .add_local_dir(ROOT / "src", f"{REMOTE_ROOT}/src")
    .add_local_dir(ROOT / "tests", f"{REMOTE_ROOT}/tests", ignore=["__pycache__", ".pytest_cache"])
    .add_local_dir(HERE, f"{REMOTE_ROOT}/examples", ignore=["runs", "data", "__pycache__"])
)

app = modal.App("moons-dont-talk-gate", image=image)


@app.function(gpu=DEFAULT_GPU, timeout=TIMEOUT_S)
def gate(model: str | None, lr: str) -> dict:
    return _gate_impl(model, lr)


@app.function(gpu="A10G", timeout=TIMEOUT_S)
def gate_a10g(model: str | None, lr: str) -> dict:
    return _gate_impl(model, lr)


def _gate_impl(model: str | None, lr: str) -> dict:
    import os

    ex = Path(f"{REMOTE_ROOT}/examples")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REMOTE_ROOT}/src:{REMOTE_ROOT}/tests"
    subprocess.run([sys.executable, "make_data.py"], cwd=ex, env=env, check=True)

    cfg_text = (ex / "mdt_modal.yaml").read_text(encoding="utf-8")
    cfg_text = cfg_text.replace("--lr 5e-4", f"--lr {lr}")
    if model:
        cfg_text = cfg_text.replace("--steps 500", f"--steps 500 --model {model}")
        cfg_text = cfg_text.replace("model:\n", "")  # no local model block; keep it simple
    (ex / "mdt_modal.run.yaml").write_text(cfg_text, encoding="utf-8")

    res = subprocess.run(
        [sys.executable, "-m", "moons_dont_talk.cli", "gate", "-c", "mdt_modal.run.yaml", "--json"],
        cwd=ex, env=env, capture_output=True, text=True,
    )
    payload = json.loads(res.stdout) if res.stdout.strip().startswith("{") else {"error": res.stdout}
    receipt = None
    if payload.get("receipt_path") and Path(payload["receipt_path"]).exists():
        receipt = json.loads(Path(payload["receipt_path"]).read_text(encoding="utf-8"))
    text = subprocess.run(
        [sys.executable, "-m", "moons_dont_talk.cli", "gate", "-c", "mdt_modal.run.yaml", "--no-canary", "--no-receipt"],
        cwd=ex, env=env, capture_output=True, text=True,
    ).stdout
    return {"exit_code": res.returncode, "result": payload, "receipt": receipt, "stderr_tail": res.stderr[-1500:], "plan_text": text}


@app.local_entrypoint()
def main(model: str = "", gpu: str = DEFAULT_GPU, lr: str = "5e-4"):
    fn = gate_a10g if gpu.upper() == "A10G" else gate
    out = fn.remote(model or None, lr)
    result = out["result"]
    print(f"remote gate exit {out['exit_code']} on {gpu}")
    for c in result.get("checks", []):
        print(f"  {c['status']:<11} {c['check_id']:<28} {c['detail']}")
    print("verdict:", result.get("verdict"), "| receipt:", result.get("receipt_id"))
    if out["stderr_tail"].strip():
        print("stderr tail:", out["stderr_tail"][-600:])
    if out["receipt"]:
        dest = HERE / "runs" / "modal"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / f"{out['receipt']['created_at'].replace(':', '').replace('-', '')}_receipt_{out['receipt']['receipt_id']}_{gpu}.json"
        path.write_text(json.dumps(out["receipt"], indent=2, sort_keys=True), encoding="utf-8")
        print("receipt saved:", path)
