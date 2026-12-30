"""Launch a private Kaggle T4x2 DDP session for InkCraft ImageGen (VAE + SigLIP + DiT + Flow Matching)."""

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
DATASET_SLUG = "inkcraft-image-gen-checkpoints"
OUTPUT_FILES = ("ckpt_latest.pt", "samples.png", "run.json")
OPTIONAL_OUTPUT_FILES = ("metrics.jsonl",)


def cli(*args, allow_missing=False):
    result = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=300)
    output = result.stdout + result.stderr
    if allow_missing:
        if re.search(r"\b404\b", output):
            return None
        if args[1] == "status" and re.search(r"\b403\b|Permission .* was denied", output):
            ref = args[2]
            search = ref.split("/", 1)[1].replace("-", " ")
            owned = cli(args[0], "list", "--mine", "--search", search, "--csv")
            if not any(row and row[0] == ref for row in csv.reader(io.StringIO(owned))):
                return None
    if result.returncode:
        raise RuntimeError(output.strip())
    return output


def _is_valid_checkpoint(path: Path) -> bool:
    if not path.is_file() or not path.stat().st_size or not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return zf.testzip() is None and bool(zf.namelist())
    except Exception:
        return False


def publish_checkpoint(work, kernel, dataset, dataset_exists, allow_rescue=False):
    outputs = work / "outputs"
    outputs.mkdir()
    try:
        cli("kernels", "output", kernel, "-p", str(outputs),
            "--file-pattern", r"(^|/)(ckpt_latest\.pt|samples\.png|metrics\.jsonl|run\.json)$")
    except RuntimeError as exc:
        if allow_rescue:
            print(f"Could not download outputs from interrupted run: {exc}")
            return False
        raise
    staged = work / "checkpoint"
    staged.mkdir()
    required = ("ckpt_latest.pt",) if allow_rescue else OUTPUT_FILES
    optional = ("samples.png", "metrics.jsonl", "run.json") if allow_rescue else OPTIONAL_OUTPUT_FILES
    for name in required:
        matches = list(outputs.rglob(name))
        if len(matches) != 1 or not matches[0].stat().st_size:
            if allow_rescue:
                print(f"Interrupted run did not have a single nonempty {name}; skipping rescue.")
                return False
            raise RuntimeError(f"Completed notebook did not return a single nonempty {name}")
        if name == "ckpt_latest.pt" and not _is_valid_checkpoint(matches[0]):
            if allow_rescue:
                print("Interrupted run ckpt_latest.pt failed zip integrity check; skipping rescue.")
                return False
            raise RuntimeError("Completed notebook returned a corrupted ckpt_latest.pt")
        shutil.move(matches[0], staged / name)
    for name in optional:
        matches = list(outputs.rglob(name))
        if len(matches) == 1 and matches[0].stat().st_size:
            shutil.move(matches[0], staged / name)
    if allow_rescue and not (staged / "run.json").is_file():
        (staged / "run.json").write_text(json.dumps({"id": uuid.uuid4().hex, "rescued": True}), encoding="utf-8")
    marker = (staged / "run.json").read_bytes()
    (staged / "dataset-metadata.json").write_text(json.dumps({
        "id": dataset, "title": "InkCraft ImageGen Checkpoints", "licenses": [{"name": "other"}],
        "description": "Private DiT + Flow Matching checkpoints from the InkCraft ImageGen Kaggle workflow.",
    }), encoding="utf-8")
    msg = "Rescued InkCraft ImageGen checkpoint" if allow_rescue else "Completed InkCraft ImageGen session"
    if dataset_exists:
        print(cli("datasets", "version", "-p", str(staged), "-m", msg))
    else:
        print(cli("datasets", "create", "-p", str(staged)))

    for _ in range(24):
        with tempfile.TemporaryDirectory(dir=work) as check:
            try:
                cli("datasets", "download", dataset, "-f", "run.json", "-p", check, "--unzip", allow_missing=True)
            except RuntimeError as exc:
                # Newly created private Kaggle datasets can return transient 403 before becoming visible.
                if re.search(r"\b403\b|Forbidden", str(exc), re.IGNORECASE):
                    time.sleep(10)
                    continue
                raise
            direct = Path(check) / "run.json"
            if direct.is_file() and direct.read_bytes() == marker:
                return True
        time.sleep(10)
    if allow_rescue:
        print("Rescued dataset did not expose run.json in time; falling back.")
        return False
    raise RuntimeError("Checkpoint dataset did not expose the uploaded run marker in time")


DEFAULT_DATASETS = "jxie/coco_captions,pixparse/cc12m-wds,brivangl/midjourney-v6-llava,OpenDatasets/dalle-3-dataset"


def build_kernel(folder, kernel, title, dataset, smoke, max_seconds=None, timeout=None,
                 dataset_name=DEFAULT_DATASETS, image_size=256):
    buffer = io.BytesIO()
    files = sorted((ROOT / "image_gen").glob("*.py")) + [ROOT / "vectors.py", ROOT / "strokes.py"]
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())

    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    seconds = "240" if smoke else str(int(max_seconds) if max_seconds is not None else 13800)
    folder.mkdir()
    (folder / "train.py").write_text(f'''import base64
import io
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-q",
                "diffusers>=0.30", "datasets>=2.19"], check=True)

out = Path("/kaggle/working/image_gen")
out.mkdir(parents=True, exist_ok=True)
args = ["--out", str(out), "--dataset", {dataset_name!r}, "--max-seconds", {seconds!r}]
if {bool(dataset)!r}:
    candidates = [p for p in Path("/kaggle/input").rglob("ckpt_latest.pt") if {DATASET_SLUG!r} in p.parts]
    if len(candidates) != 1:
        raise RuntimeError("The private checkpoint dataset must contain exactly one ckpt_latest.pt")
    checkpoint = candidates[0]
    args.extend(["--resume", str(checkpoint)])
    for name in ("metrics.jsonl",):
        if (checkpoint.parent / name).is_file():
            shutil.copy2(checkpoint.parent / name, out / name)
if {smoke!r}:
    args.extend(["--image-size", "128", "--hidden-size", "256", "--depth", "4", "--num-heads", "4",
                 "--batch-size", "4", "--sample-every", "20", "--save-every", "20", "--print-every", "5"])
else:
    args.extend(["--image-size", {str(int(image_size))!r}, "--hidden-size", "512", "--depth", "12", "--num-heads", "8",
                 "--batch-size", "8", "--grad-accum", "4", "--sample-every", "125", "--save-every", "60", "--print-every", "10"])
with tempfile.TemporaryDirectory() as directory:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as archive:
        archive.extractall(directory)
    n_gpus = 0
    if not {smoke!r}:
        import torch
        n_gpus = torch.cuda.device_count()
    if n_gpus > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={{n_gpus}}",
               "image_gen/train.py", *args]
    else:
        cmd = [sys.executable, "image_gen/train.py", *args]
    subprocess.run(cmd, cwd=directory, check=True)
for name in {("ckpt_latest.pt", "samples.png")!r}:
    if not (out / name).is_file():
        raise RuntimeError(f"Training finished without {{name}}")
(out / "run.json").write_text({json.dumps({"id": uuid.uuid4().hex})!r}, encoding="utf-8")
sys.stdout.flush()
sys.stderr.flush()
''', encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": kernel, "title": title, "code_file": "train.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [dataset] if dataset else [],
    }), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run a separate 5-minute GPU smoke notebook")
    parser.add_argument("--max-seconds", type=int, default=None, help="Override production training seconds (default 13800)")
    parser.add_argument("--timeout", type=int, default=None, help="Override production Kaggle hard timeout seconds (default 14700)")
    parser.add_argument("--dataset", default=DEFAULT_DATASETS, help="Comma-separated HuggingFace streaming image-caption datasets")
    parser.add_argument("--image-size", type=int, default=256)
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

    slug = "inkcraft-imagegen-smoke" if args.smoke else "inkcraft-imagegen"
    title = "InkCraft ImageGen Smoke" if args.smoke else "InkCraft ImageGen"
    kernel = f"{owner}/{slug}"
    raw_status = cli("kernels", "status", kernel, allow_missing=True)
    status = None
    if raw_status is not None:
        match = re.search(r'has status\s+"?(?:\w+\.)?([a-z_]+)', raw_status, re.IGNORECASE)
        if match is None:
            raise RuntimeError(f"Unrecognized Kaggle notebook status: {raw_status}")
        status = match[1].lower()
    cancelled_statuses = {"cancelled", "canceled", "cancel_acknowledged"}
    if status in {"queued", "running", "pending", "cancel_requested"}:
        print(f"{kernel} already has a {status} run")
        return
    if status not in {None, "complete", "error", *cancelled_statuses}:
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
            elif status in {"error", *cancelled_statuses}:
                if publish_checkpoint(work, kernel, dataset, exists, allow_rescue=True):
                    checkpoint = dataset
                elif exists:
                    checkpoint = dataset
                else:
                    print("No valid ImageGen checkpoint could be rescued. Starting fresh.")
            elif exists:
                checkpoint = dataset

        folder = work / "kernel"
        build_kernel(folder, kernel, title, checkpoint, args.smoke,
                     max_seconds=args.max_seconds, timeout=args.timeout,
                     dataset_name=args.dataset, image_size=args.image_size)
        run_timeout = "300" if args.smoke else str(int(args.timeout) if args.timeout is not None else 14700)
        print(cli("kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4",
                  "--timeout", run_timeout))
        print(f"Monitor https://www.kaggle.com/code/{kernel}")


if __name__ == "__main__":
    main()
