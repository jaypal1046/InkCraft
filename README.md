# InkCraft

**InkCraft** is a compact vector-stroke transformer and **pure C++17 inference & comic-composition engine**. It generates handwriting, colored/cel-shaded drawings with line-weight technique (`Format 3`), and full multi-panel comic pages into clean SVG files—without needing a large LLM or diffusion model.

---

## Key Capabilities

1. **Zero-Python C++17 Inference & Comic Engine ([inference/cpp/inkcraft.cpp](inference/cpp/inkcraft.cpp), [inference/cpp/comic.hpp](inference/cpp/comic.hpp))**
   - `inkcraft.exe write` — handwriting generation in any writer style (`hand.npz`)
   - `inkcraft.exe draw` — V1 monochrome (`format 1/2`) and V2 colored/filled (`format 3`) drawings
   - `inkcraft.exe comic` — 4-layer comic page composer (Background → Masked Characters → FX → Handwritten Speech Bubbles)
2. **Comic V2 (`Format 3`: Technique + Shape/Fill + 12-Color Palette)**
   - Adds 19 per-stroke style tokens (`THIN`, `MED`, `BOLD`, `HATCH`; `STROKE`, `FILL`, `FILL_STROKE`; 12 colors) while keeping the model compact (`1.8M–8.5M` params).
3. **Automated Multi-Source Streaming & Always-On Penalization ([tools/auto_train_v2.py](tools/auto_train_v2.py), [tools/kaggle_train_v2.py](tools/kaggle_train_v2.py))**
   - Streams open-source batches (**OpenMoji**, **Open-Peeps**, **Twemoji**, **QuickDraw**), deletes raw files right after extraction, and penalizes mistakes (`incomplete`, `collapsed`, `too_sparse`, `over_drawn`, `stutter`) automatically.

---

## Build C++ Engine (Windows / Linux / macOS)

```powershell
g++ -O3 -march=native -std=c++17 inference/cpp/inkcraft.cpp -o inference/cpp/inkcraft.exe
g++ -O3 -march=native -std=c++17 -shared -DINKCRAFT_SHARED inference/cpp/inkcraft.cpp -o inference/cpp/inkcraft_core.dll
```

Or with CMake:

```powershell
cmake -S inference/cpp -B inference/cpp/build
cmake --build inference/cpp/build --config Release
```

---

## Pure C++ Usage

All outputs default to `out/`.

```powershell
# Handwriting
.\inference\cpp\inkcraft.exe write "The quick brown fox" --model hand.npz --writer sam --out out/hand.svg

# Colored & cel-shaded V2 drawing
.\inference\cpp\inkcraft.exe draw "goat|house|face very angry" --model out/comic_v2_multi/auto_v2_best.npz --source openmoji --n 2 --out out/svgs/draw.svg

# Full 4-layer comic page (no Python required)
.\inference\cpp\inkcraft.exe comic tools/sample_comic_v2.json --out out/comics/page.svg
```

---

## Automatic Kaggle GPU Training (up to 30 hrs/week)

The [GitHub Actions workflow](.github/workflows/kaggle-training.yml) submits four private Kaggle T4 GPU jobs per week. Jobs are scheduled for Monday, Tuesday, Thursday and Saturday at 01:17 India time. Each job has a 7-hour-30-minute Kaggle limit and asks the trainer to finish around 7 hours 10 minutes, leaving time to save outputs. GitHub only submits the job. Kaggle runs it even when your PC is off. GPU availability, queue times, and your remaining Kaggle quota affect actual training time.

1. Generate an API token in [Kaggle account settings](https://www.kaggle.com/settings). Confirm your account can select a T4 GPU.
2. In your GitHub repository, open **Settings → Secrets and variables → Actions**. Add the repository secret `KAGGLE_API_TOKEN` and the repository variable `KAGGLE_OWNER` with your Kaggle username.
3. Put the workflow and its source files on the GitHub default branch. Open **Actions → Kaggle training → Run workflow** to submit a separate five-minute GPU test. Check the `inkcraft-training-smoke` run on Kaggle. It should complete with `ckpt_latest.pt` and `inkcraft_v2_best.npz` in its Output tab.
4. Set the repository variable `KAGGLE_TRAINING_ENABLED` to `true` after the test passes. To start immediately, select **production** under **Run workflow**. A manual production run uses your Kaggle quota. Set the variable to `false` to pause future scheduled submissions. In an inactive public repository, GitHub can disable the schedule after 60 days without activity.

The first production job starts a new InkCraft V2 run. Before each new job, the launcher copies the preceding successful job's outputs to the private `inkcraft-v2-checkpoints` Kaggle dataset. The next job resumes from `ckpt_latest.pt`, including the optimizer and progress through the current batch. If a job fails, the next scheduled job uses the last checkpoint that reached the dataset. Get the most recent export from **Output** on the `inkcraft-weekly-training` Kaggle run. Use `inkcraft_v2_best.npz` for local C++ inference.

To launch a time-limited run manually from a Kaggle environment with the source files, Internet access and a T4 GPU:

```bash
python tools/kaggle_train_v2.py --require-cuda --max-seconds 25800 --out /kaggle/working/inkcraft_v2
```

For a manual resume, add `--resume /path/to/ckpt_latest.pt`. Copy the matching best-model exports into the output directory if you want to keep them when a resumed run scores lower.

---

## Custom Character Training & Tests

Run the local checks from the project root with `python -m pip install -e .`. Start with a few clean line-art SVGs in `data/hero_check/`. Use absolute `M`/`L` paths or polylines, with transforms applied. The packer uses the filename as the prompt, so `standing_front_001.svg` becomes `standing front`.

```powershell
python tools/train_character.py pack --svg_dir data/hero_check --out out/hero_check/hero.sketch.parquet
python tools/train_character.py inspect --data out/hero_check/hero.sketch.parquet --overfit --grid 0.015 --max_seq_length 512 --preview out/hero_check/reference.svg
python -u tools/train_character.py train --data out/hero_check/hero.sketch.parquet --overfit --grid 0.015 --max_seq_length 512 --steps 300 --batch_size 2 --out out/hero_check
python tools/train_character.py test --model out/hero_check/characters.npz --source hero --prompts "standing front|standing side" --seed 5 --n 1 --out out/hero_check/generated.svg
```

Compare `reference.svg` with `generated.svg` before scaling up. Adjust the prompt list to match your drawings. The overfit run learns all supplied examples with augmentation and holdout disabled. Its output checks whether the model can learn the targets. To measure generalization on a larger dataset, run `loop` with separate original drawings held out for validation.

Kaggle's existing `inkcraft_v2_best.npz` is an optional Format 3 inference baseline. Keep `ckpt_latest.pt` if you want to resume that V2 experiment. The local line-art workflow can start from scratch with the commands above.

```powershell
python -m pytest
```
