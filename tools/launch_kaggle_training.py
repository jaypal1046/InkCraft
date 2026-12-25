"""Launch a private Kaggle batch and preserve the previous completed checkpoint."""

import argparse
import base64
import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_SLUG = "inkcraft-v2-checkpoints"
OUTPUT_FILES = ("ckpt_latest.pt", "inkcraft_v2_best.pt", "inkcraft_v2_best.npz", "run.json")
EVALUATION_FILES = ("best-evaluation.json", "best-evaluation.svg")
OPTIONAL_OUTPUT_FILES = (*EVALUATION_FILES, "baseline-evaluation.json", "baseline-evaluation.svg", "metrics.jsonl")


def cli(*args, allow_missing=False):
    result = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=300)
    output = result.stdout + result.stderr
    if allow_missing:
        if re.search(r"\b404\b", output):
            return None
        if args[1] == "status" and re.search(r"\b403\b|Permission .* was denied", output):
            # Kaggle can report a missing private resource as a permission error.
            ref = args[2]
            search = ref.split("/", 1)[1].replace("-", " ")
            owned = cli(args[0], "list", "--mine", "--search", search, "--csv")
            if not any(row and row[0] == ref for row in csv.reader(io.StringIO(owned))):
                return None
    if result.returncode:
        raise RuntimeError(output.strip())
    return output


def publish_checkpoint(work, kernel, dataset, dataset_exists):
    outputs = work / "outputs"
    outputs.mkdir()
    cli("kernels", "output", kernel, "-p", str(outputs),
        "--file-pattern", r"(^|/)(ckpt_latest\.pt|inkcraft_v2_best\.pt|inkcraft_v2_best\.npz|run\.json|metrics\.jsonl|(?:best|baseline)-evaluation\.(?:json|svg))$")
    staged = work / "checkpoint"
    staged.mkdir()
    for name in OUTPUT_FILES:
        matches = list(outputs.rglob(name))
        if len(matches) != 1 or not matches[0].stat().st_size:
            raise RuntimeError(f"Completed notebook did not return a single nonempty {name}")
        shutil.move(matches[0], staged / name)
    for name in OPTIONAL_OUTPUT_FILES:
        matches = list(outputs.rglob(name))
        if len(matches) == 1 and matches[0].stat().st_size:
            shutil.move(matches[0], staged / name)
    marker = (staged / "run.json").read_bytes()
    (staged / "dataset-metadata.json").write_text(json.dumps({
        "id": dataset, "title": "InkCraft V2 Checkpoints", "licenses": [{"name": "other"}],
        "description": "Private checkpoints from the InkCraft V2 Kaggle training workflow.",
    }), encoding="utf-8")
    if dataset_exists:
        print(cli("datasets", "version", "-p", str(staged), "-m", "Completed InkCraft training session"))
    else:
        print(cli("datasets", "create", "-p", str(staged)))

    # Wait until the published version is actually visible, not just accepted for upload.
    for _ in range(24):
        with tempfile.TemporaryDirectory(dir=work) as check:
            cli("datasets", "download", dataset, "-f", "run.json", "-p", check, "--unzip", allow_missing=True)
            direct = Path(check) / "run.json"
            if direct.is_file() and direct.read_bytes() == marker:
                return
        time.sleep(10)
    raise RuntimeError("Checkpoint dataset did not expose the uploaded run marker in time")


def build_kernel(folder, kernel, title, dataset, smoke, max_seconds=None, timeout=None):
    # Bundle only runtime source so Kaggle can run the exact checked-out revision.
    buffer = io.BytesIO()
    runtime_dirs = [ROOT, ROOT / "tools", ROOT / "inference"]
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as source:
        for path in (path for directory in runtime_dirs for path in sorted(directory.glob("*.py"))):
            source.write(path, path.relative_to(ROOT).as_posix())

    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    seconds = "240" if smoke else str(int(max_seconds) if max_seconds is not None else 13800)
    folder.mkdir()
    (folder / "train.py").write_text(f'''import base64
import io
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

out = Path("/kaggle/working/inkcraft_v2")
out.mkdir(parents=True, exist_ok=True)
args = ["--out", str(out), "--require-cuda", "--max-seconds", {seconds!r}]
if {bool(dataset)!r}:
    candidates = [p for p in Path("/kaggle/input").rglob("ckpt_latest.pt") if {DATASET_SLUG!r} in p.parts]
    if len(candidates) != 1:
        raise RuntimeError("The private checkpoint dataset must contain exactly one ckpt_latest.pt")
    checkpoint = candidates[0]
    args.extend(["--resume", str(checkpoint)])
    for name in ("inkcraft_v2_best.pt", "inkcraft_v2_best.npz"):
        shutil.copy2(checkpoint.parent / name, out / name)
    for name in {(*EVALUATION_FILES, "metrics.jsonl")!r}:
        if (checkpoint.parent / name).is_file():
            shutil.copy2(checkpoint.parent / name, out / name)
if {smoke!r}:
    args.extend(["--n_layer", "2", "--n_head", "2", "--n_embd", "64", "--batch_size", "2", "--steps_per_batch", "10"])
else:
    args.extend(["--siglip-eval", "--rewind-stale-steps", "50000"])
with tempfile.TemporaryDirectory() as directory:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:
        archive.extractall(directory)
    n_gpus = 0
    if not {smoke!r}:
        import torch
        n_gpus = torch.cuda.device_count()
    if n_gpus > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={{n_gpus}}",
               "tools/kaggle_train_v2.py", *args]
    else:
        cmd = [sys.executable, "tools/kaggle_train_v2.py", *args]
    subprocess.run(cmd, cwd=directory, check=True)
for name in {(*OUTPUT_FILES[:-1], *EVALUATION_FILES)!r}:
    if not (out / name).is_file():
        raise RuntimeError(f"Training finished without {{name}}")
(out / "run.json").write_text({json.dumps({"id": uuid.uuid4().hex})!r}, encoding="utf-8")
''', encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": kernel, "title": title, "code_file": "train.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [dataset] if dataset else [],
    }), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use a separate 5-minute GPU notebook")
    parser.add_argument("--max-seconds", type=int, default=None, help="Override production training seconds (default 13800)")
    parser.add_argument("--timeout", type=int, default=None, help="Override production Kaggle hard timeout seconds (default 14700)")
    args = parser.parse_args()
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.max_seconds is not None and args.timeout is not None and args.timeout <= args.max_seconds:
        parser.error("--timeout must be greater than --max-seconds")
    owner = os.environ.get("KAGGLE_OWNER", "").strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", owner):
        parser.error("Set KAGGLE_OWNER to your Kaggle username")

    slug = "inkcraft-training-smoke" if args.smoke else "inkcraft-weekly-training"
    title = "InkCraft Training Smoke" if args.smoke else "InkCraft Weekly Training"
    kernel = f"{owner}/{slug}"
    raw_status = cli("kernels", "status", kernel, allow_missing=True)
    status = None
    if raw_status is not None:
        match = re.search(r'has status\s+"?(?:\w+\.)?([a-z_]+)', raw_status, re.IGNORECASE)
        if match is None:
            raise RuntimeError(f"Unrecognized Kaggle notebook status: {raw_status}")
        status = match[1].lower()
    if status in {"queued", "running", "pending"}:
        print(f"{kernel} already has a {status} run")
        return
    if status not in {None, "complete", "error", "cancelled", "canceled"}:
        raise RuntimeError(f"Unexpected Kaggle notebook status: {status}")

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        checkpoint = None
        if not args.smoke:
            dataset = f"{owner}/{DATASET_SLUG}"
            exists = cli("datasets", "status", dataset, allow_missing=True) is not None
            if status == "complete":
                publish_checkpoint(work, kernel, dataset, exists)
                checkpoint = dataset
            elif exists:
                checkpoint = dataset
            elif status is not None:
                print("No completed checkpoint exists yet. Starting a fresh session.")

        folder = work / "kernel"
        build_kernel(folder, kernel, title, checkpoint, args.smoke, max_seconds=args.max_seconds, timeout=args.timeout)
        run_timeout = "300" if args.smoke else str(int(args.timeout) if args.timeout is not None else 14700)
        print(cli("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4",
                  "--timeout", run_timeout))
        print(f"Monitor https://www.kaggle.com/code/{kernel}")


if __name__ == "__main__":
    main()
