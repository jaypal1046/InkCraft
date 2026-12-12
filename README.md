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

## Training From Scratch on Kaggle GPU (30 hrs/week)

Run [tools/kaggle_train_v2.py](tools/kaggle_train_v2.py) in a Kaggle notebook with GPU enabled (`T4` / `P100`):

```bash
python tools/kaggle_train_v2.py --out /kaggle/working/inkcraft_v2 --batches 120 --batch_items 24 --steps_per_batch 150 --batch_size 32
```

- Automatically streams batches from **OpenMoji**, **Open-Peeps**, **Twemoji**, and **QuickDraw** and deletes raw files after each batch.
- Uses CUDA mixed precision (`float16`) and **always-on mistake penalization**.
- Saves `ckpt_latest.pt` after each eval so you can resume seamlessly across weekly sessions:

```bash
python tools/kaggle_train_v2.py --out /kaggle/working/inkcraft_v2 --resume /kaggle/working/inkcraft_v2/ckpt_latest.pt
```

- Download `/kaggle/working/inkcraft_v2/inkcraft_v2_best.npz` and run it locally with `.\inference\cpp\inkcraft.exe`.

---

## Custom Character Training & Tests

```powershell
# Pack B/W comic image grids or SVGs -> closed-loop training with quality pointers
python tools/train_character.py pack-img --image sheet.jpg --rows 3 --cols 3 --out data/characters/cast.sketch.parquet
python -u tools/train_character.py loop --data data/characters/cast.sketch.parquet --penalize --out out/cast

# Run test suite
python -m pytest
```
