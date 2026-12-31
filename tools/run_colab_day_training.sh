#!/usr/bin/env bash
# Single-file daytime Google Colab trainer for InkCraft ImageGen (DiT v2 + FLAN-T5-large).
#
# Never hardcode secrets in this file! Pass them from Colab Secrets:
#   KAGGLE_API_TOKEN (required when IG_SYNC_DATASET=1 or IG_SKIP_DOWNLOAD=0)
#   GITHUB_TOKEN     (optional - private repo clone / higher API limit)
#   HF_TOKEN         (optional - faster HuggingFace model/dataset downloads)
#
# Optional env overrides:
#   IG_MAX_SECONDS=12600       (default 3.5 hr for Colab free tier; e.g. 300 = 5 min test)
#   IG_INSPECT_ONLY=0          (1 = download + inspect checkpoint/metrics without training)
#   IG_SKIP_DOWNLOAD=0         (1 = skip Kaggle download, pure fresh local Colab test)
#   IG_SYNC_DATASET=1          (1 = upload updated checkpoint back to Kaggle; 0 = test only)
#   IG_ALLOW_V2_FRESH=0        (1 = allow replacing old v1 checkpoint with fresh v2)
#   IG_RUN_TESTS=1             (1 = run pytest tests/test_image_gen.py before training)
#   IG_BATCH_SIZE=8            (default 8; fits T4 15 GB easily)
#   IG_GRAD_ACCUM=8            (default 8 on 1x T4 => eff_batch=64, matching Kaggle T4x2 8x2x4)
#   IG_SAMPLE_EVERY=125
#   IG_SAVE_EVERY=60
#   IG_PRINT_EVERY=10
#   IG_SAMPLE_STEPS=24
#   IG_BRANCH=main
#   IG_REPO=jaypal1046/InkCraft
#   IG_CHECKPOINT_DATASET=jayprakashspal/inkcraft-image-gen-checkpoints
#   IG_DATASETS=jxie/coco_captions,pixparse/cc12m-wds,brivangl/midjourney-v6-llava,OpenDatasets/dalle-3-dataset
#
# Usage in a single Google Colab cell (with T4 GPU runtime enabled):
#   import os
#   from google.colab import userdata
#   for k in ("KAGGLE_API_TOKEN", "GITHUB_TOKEN", "HF_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
#       try:
#           v = userdata.get(k)
#           if v: os.environ[k] = v
#       except Exception:
#           pass
#   os.environ["IG_MAX_SECONDS"] = "12600"   # 3.5 hr (or "300" for a 5-min test)
#   os.environ["IG_SYNC_DATASET"] = "1"      # set "0" for test-only without touching Kaggle
#   !curl -fsSL https://raw.githubusercontent.com/jaypal1046/InkCraft/main/tools/run_colab_day_training.sh -o /tmp/run_colab.sh && bash /tmp/run_colab.sh

set -euo pipefail

REPO_SLUG="${IG_REPO:-jaypal1046/InkCraft}"
BRANCH="${IG_BRANCH:-main}"
CHECKPOINT_DATASET="${IG_CHECKPOINT_DATASET:-jayprakashspal/inkcraft-image-gen-checkpoints}"
DATASET_TAIL="${CHECKPOINT_DATASET##*/}"
MAX_SECONDS="${IG_MAX_SECONDS:-12600}"
INSPECT_ONLY="${IG_INSPECT_ONLY:-0}"
SKIP_DOWNLOAD="${IG_SKIP_DOWNLOAD:-0}"
SYNC_DATASET="${IG_SYNC_DATASET:-1}"
ALLOW_V2_FRESH="${IG_ALLOW_V2_FRESH:-0}"
RUN_TESTS="${IG_RUN_TESTS:-1}"

BATCH_SIZE="${IG_BATCH_SIZE:-8}"
GRAD_ACCUM="${IG_GRAD_ACCUM:-8}"
SAMPLE_EVERY="${IG_SAMPLE_EVERY:-125}"
SAVE_EVERY="${IG_SAVE_EVERY:-60}"
PRINT_EVERY="${IG_PRINT_EVERY:-10}"
SAMPLE_STEPS="${IG_SAMPLE_STEPS:-24}"
DATASETS="${IG_DATASETS:-jxie/coco_captions,pixparse/cc12m-wds,brivangl/midjourney-v6-llava,OpenDatasets/dalle-3-dataset}"

INPUT_DIR="${IG_INPUT:-/content/ig_input}/${DATASET_TAIL}"
OUTPUT_DIR="${IG_OUTPUT:-/content/ig_output}"
REPO_DIR="/content/ig_repo"
STAGE_DIR="/content/ig_stage"

echo "=== InkCraft ImageGen (DiT v2 + FLAN-T5-large) — Colab Daytime Runner ==="
echo "Repo: ${REPO_SLUG} (${BRANCH})"
echo "Checkpoint dataset: ${CHECKPOINT_DATASET}"
echo "Max seconds: ${MAX_SECONDS} ($((MAX_SECONDS / 60)) min) | Batch: ${BATCH_SIZE}x${GRAD_ACCUM} | Sync: ${SYNC_DATASET} | Inspect only: ${INSPECT_ONLY}"

# 1. Verify credentials only when Kaggle download or upload is enabled (never print secrets).
NEED_KAGGLE=0
if [[ "${SKIP_DOWNLOAD}" != "1" || "${SYNC_DATASET}" == "1" ]]; then
  NEED_KAGGLE=1
fi
if [[ "${NEED_KAGGLE}" == "1" ]]; then
  if [[ -z "${KAGGLE_API_TOKEN:-}" ]] && [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then
    echo "ERROR: Missing Kaggle credentials. Add KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY) in Colab Secrets." >&2
    echo "       (Or set IG_SKIP_DOWNLOAD=1 and IG_SYNC_DATASET=0 for a Kaggle-free smoke test.)" >&2
    exit 1
  fi
  echo "[secrets] Kaggle credentials loaded."
fi
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  echo "[secrets] GITHUB_TOKEN loaded."
fi
if [[ -n "${HF_TOKEN:-}" || -n "${HUGGINGFACE_HUB_TOKEN:-}" ]]; then
  echo "[secrets] HF_TOKEN loaded (authenticated HuggingFace downloads enabled)."
else
  echo "[secrets] No HF_TOKEN set (add HF_TOKEN in Colab Secrets for faster HF downloads)."
fi

# 2. Check GPU (skipped in inspect-only mode).
if [[ "${INSPECT_ONLY}" != "1" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  else
    echo "WARNING: No GPU detected! Switch Colab runtime to T4 GPU (Runtime -> Change runtime type -> T4 GPU)." >&2
  fi
fi

# 3. Install minimal Python dependencies.
python3 -m pip install -q --disable-pip-version-check kaggle "diffusers>=0.30" "datasets>=2.19" sentencepiece

# 4. Prepare dirs & optionally download latest checkpoint dataset from Kaggle.
mkdir -p "${OUTPUT_DIR}"
RESUME_ARG=()
if [[ "${SKIP_DOWNLOAD}" != "1" ]]; then
  echo ""
  echo "=== Step 1/4: Downloading latest checkpoint from Kaggle ==="
  rm -rf "${INPUT_DIR}"
  mkdir -p "${INPUT_DIR}"
  if kaggle datasets download -d "${CHECKPOINT_DATASET}" -p "${INPUT_DIR}" --unzip --force; then
    ls -lh "${INPUT_DIR}"
  else
    echo "WARNING: Could not download ${CHECKPOINT_DATASET}. Continuing without resume." >&2
  fi

  # 5. Inspect downloaded checkpoint & metrics.
  echo ""
  echo "=== Step 2/4: Inspecting downloaded training state ==="
  python3 - <<'PY' "${INPUT_DIR}" "${SYNC_DATASET}" "${ALLOW_V2_FRESH}"
import json, sys
from pathlib import Path
import torch

d = Path(sys.argv[1])
sync = sys.argv[2] == "1"
allow_fresh = sys.argv[3] == "1"
ckpt = d / "ckpt_latest.pt"
if ckpt.is_file():
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = st.get("config", {})
    ver = int(cfg.get("arch_version", 1))
    enc = cfg.get("text_encoder", "google/siglip2-so400m-patch14-224")
    dim = cfg.get("text_dim", "?")
    print(f"ckpt_latest.pt: arch=v{ver} | enc={enc} (dim={dim}) | step={st.get('step')} | ema_updates={st.get('ema_updates')}")
    if "best_siglip_sim" in st:
        print(f"best_siglip_sim={st.get('best_siglip_sim')} @ step {st.get('best_step')}")
    if ver != 2:
        print("NOTE: Downloaded checkpoint is arch_version=1; training will start a fresh V2 (FLAN-T5-large) run and archive metrics.jsonl.")
        if sync and not allow_fresh:
            print("ERROR: Refusing to overwrite v1 Kaggle dataset automatically. Set IG_ALLOW_V2_FRESH=1 (or IG_SYNC_DATASET=0) to proceed.", file=sys.stderr)
            sys.exit(2)
else:
    print("No ckpt_latest.pt found in downloaded folder.")

metrics = d / "metrics.jsonl"
if metrics.is_file():
    rows = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
    tr = [r for r in rows if "flow_loss" in r]
    ev = [r for r in rows if "siglip_text_sim" in r]
    if tr:
        print(f"metrics.jsonl: {len(tr)} train logs | last step {tr[-1]['step']} flow_loss={tr[-1]['flow_loss']:.4f} lr={tr[-1]['lr']:.2e}")
    if ev:
        best_e = max(ev, key=lambda r: r["siglip_text_sim"])
        print(f"evals: {len(ev)} | best={best_e['siglip_text_sim']:.4f} @ {best_e['step']} | last={ev[-1]['siglip_text_sim']:.4f} @ {ev[-1]['step']}")
PY

  if [[ -s "${INPUT_DIR}/ckpt_latest.pt" ]]; then
    RESUME_ARG=(--resume "${INPUT_DIR}/ckpt_latest.pt")
    if [[ -f "${INPUT_DIR}/metrics.jsonl" && ! -f "${OUTPUT_DIR}/metrics.jsonl" ]]; then
      cp "${INPUT_DIR}/metrics.jsonl" "${OUTPUT_DIR}/metrics.jsonl"
    fi
  fi
fi

if [[ "${INSPECT_ONLY}" == "1" ]]; then
  echo ""
  echo "Inspect-only mode enabled (IG_INSPECT_ONLY=1). Stopping before training."
  exit 0
fi

# 6. Clone repo & run tests + training.
echo ""
echo "=== Step 3/4: Cloning repo and running ImageGen training ==="
rm -rf "${REPO_DIR}"
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  git clone --depth 1 --branch "${BRANCH}" "https://x-access-token:${GITHUB_TOKEN}@github.com/${REPO_SLUG}.git" "${REPO_DIR}"
else
  git clone --depth 1 --branch "${BRANCH}" "https://github.com/${REPO_SLUG}.git" "${REPO_DIR}"
fi
git -C "${REPO_DIR}" log -n 1 --oneline

if [[ "${RUN_TESTS}" == "1" ]]; then
  (cd "${REPO_DIR}" && python3 -B -m pytest tests/test_image_gen.py -p no:cacheprovider -v)
fi

export TOKENIZERS_PARALLELISM=false
(
  cd "${REPO_DIR}"
  python3 -B image_gen/train.py \
    --out "${OUTPUT_DIR}" \
    --dataset "${DATASETS}" \
    --max-seconds "${MAX_SECONDS}" \
    --image-size 256 \
    --hidden-size 512 \
    --depth 12 \
    --num-heads 8 \
    --batch-size "${BATCH_SIZE}" \
    --grad-accum "${GRAD_ACCUM}" \
    --sample-every "${SAMPLE_EVERY}" \
    --save-every "${SAVE_EVERY}" \
    --print-every "${PRINT_EVERY}" \
    "${RESUME_ARG[@]}"
)

# 7. Validate outputs and optionally sync back to Kaggle dataset.
echo ""
echo "=== Step 4/4: Validating outputs ==="
python3 - <<'PY' "${OUTPUT_DIR}"
import json, sys, uuid, zipfile
from pathlib import Path

out = Path(sys.argv[1])
ckpt = out / "ckpt_latest.pt"
if not ckpt.is_file() or not ckpt.stat().st_size:
    raise SystemExit("ERROR: Training finished without a nonempty ckpt_latest.pt")
with zipfile.ZipFile(ckpt, "r") as zf:
    bad = zf.testzip()
    if bad is not None:
        raise SystemExit(f"ERROR: Corrupted zip member in ckpt_latest.pt: {bad}")
if not (out / "samples.png").is_file():
    raise SystemExit("ERROR: Training finished without samples.png")
(out / "run.json").write_text(json.dumps({"id": uuid.uuid4().hex}), encoding="utf-8")
print(f"Outputs valid: ckpt_latest.pt ({ckpt.stat().st_size/1e9:.2f} GB), samples.png, run.json")
PY

if [[ "${SYNC_DATASET}" == "1" ]]; then
  echo "Uploading updated checkpoint to Kaggle dataset: ${CHECKPOINT_DATASET}"
  rm -rf "${STAGE_DIR}"
  mkdir -p "${STAGE_DIR}"
  for name in ckpt_latest.pt samples.png run.json metrics.jsonl metrics_v1_archive.jsonl; do
    if [[ -f "${OUTPUT_DIR}/${name}" ]]; then
      cp "${OUTPUT_DIR}/${name}" "${STAGE_DIR}/${name}"
    fi
  done
  python3 - <<'PY' "${STAGE_DIR}" "${CHECKPOINT_DATASET}"
import json, sys
from pathlib import Path
stage, ds = Path(sys.argv[1]), sys.argv[2]
(stage / "dataset-metadata.json").write_text(json.dumps({
    "id": ds,
    "title": "InkCraft ImageGen Checkpoints",
    "licenses": [{"name": "other"}],
    "description": "Private DiT v2 + FLAN-T5-large Flow Matching checkpoints from InkCraft ImageGen.",
}), encoding="utf-8")
PY
  if kaggle datasets status "${CHECKPOINT_DATASET}" >/dev/null 2>&1; then
    kaggle datasets version -p "${STAGE_DIR}" -m "Completed InkCraft ImageGen Colab session"
  else
    kaggle datasets create -p "${STAGE_DIR}"
  fi
  rm -rf "${STAGE_DIR}"
  echo "Synced -> https://www.kaggle.com/datasets/${CHECKPOINT_DATASET}"
else
  echo "IG_SYNC_DATASET=0 — skipped Kaggle upload."
fi

rm -rf "${REPO_DIR}"
echo "Done! Latest samples: ${OUTPUT_DIR}/samples.png"
