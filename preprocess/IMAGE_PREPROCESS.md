# Image Preprocessing for Uni-MuMER

This document describes the standalone CLI [`preprocess/prepare_hmer_images.py`](./prepare_hmer_images.py) that reproduces the image standardization pipeline used to construct the Uni-MuMER training and evaluation datasets (`data.zip`).

## 1. Per-Dataset Provenance & Preprocessing Summary

The image sizes and formats in `data.zip` largely follow established HMER community benchmarks (such as **CoMER**, **PosFormer/MNE**, and the official **MathWriting** / **Im2LaTeXv2** releases), with lightweight standardization added for VLM compatibility (mainly unifying black-background bitmaps to white-background images and rendering InkML-only benchmarks).

| Dataset | Upstream Source / Convention Followed | Uni-MuMER Image Step | Output Format & Size |
|---|---|---|---|
| **CROHME 2014 / 2016 / 2019** | Follows **CoMER**'s standard `CROHME.zip` (`images.pkl` / binary `[0, 255]` black-bg `.bmp`). Resolution is **not** changed relative to CoMER. *(Note: TC11's `IMG/` folder instead puts formulas on `1010×1010` padded canvases.)* | Unpack `images.pkl` and invert (`cv2.bitwise_not`) to white-background `.jpg` (`crohme-pkl` / `invert`). | Grayscale (`L`) `.jpg`, exact CoMER dimensions (median ~`300×99`). |
| **MNE** | Follows the **PosFormer / MNE** binary `[0, 255]` black-bg `.bmp` release. Resolution is **not** changed. | Invert (`cv2.bitwise_not`) to white-background `.jpg` (`invert`). | Grayscale (`L`) `.jpg`, exact original MNE dimensions. |
| **HME100K** | Follows **CoMER**'s fixed-height preprocessing (`cv2.IMREAD_GRAYSCALE` + proportional resize to `H = 120` with `cv2.INTER_AREA`). | Convert resized grayscale image to 3-channel RGB (`cv2.COLOR_GRAY2RGB`) and save `.jpg` (`hme100k`). *(~93% of raw HME100K test images have `H < 120`, so most are upscaled to `120`; ~7% with `H > 120` are downscaled.)* | RGB `.jpg`, fixed `H = 120` (median ~`491×120`). |
| **CROHME 2023** | Official **TC11 CROHME 2023** provides both online traces (`INKML/`) and offline scanned paper images (`IMG/`). We render from the official `INKML/` track. | Render `.inkml` via `matplotlib` (`figsize=(6.4, 4.8)`, `dpi=100`, `linewidth=2.0`, `aspect='equal'`, `axis='off'`, `bbox_inches='tight'`) and save white-bg `.jpg` (`crohme2023-inkml`). | Grayscale (`L`) `.jpg`, `W ≤ 515` and `H ≤ 389` (median `515×156`). |
| **MathWriting** | Official Google **MathWriting 2024** only distributes `.inkml` strokes. Directly follows Google's official `mathwriting_code_examples.ipynb` `render_ink` recipe (Apache-2.0). | Render `.inkml` via `pycairo` (`margin=10`, `stroke_width=3.0`, 1 pixel per InkML unit, no resizing) (`mathwriting-inkml`). | RGB `.png`, native InkML coordinate size. |
| **Im2LaTeXv2** | Directly uses the official **Im2LaTeXv2** `basic/` grayscale PNG images (`img2-grey`). | None (used as-is). | Grayscale (`L`) `.png`, original Im2LaTeXv2 `basic/` size. |

> **Note on GitHub vs. Google Drive / HuggingFace `data.zip`:** The compact `data.zip` committed directly in the GitHub repo contains `CROHME/{2014,2016,2019}`; the full `data.zip` hosted on Google Drive / HuggingFace contains all six benchmarks above.

---

## 2. Qwen2.5-VL Internal Image Processing (Training vs. Evaluation)

In addition to dataset-level image preparation, the Qwen2.5-VL visual processor (`Qwen2VLImageProcessor` / `qwen_vl_utils.vision_process.smart_resize`) performs built-in preprocessing:

- **Channel conversion & patch alignment**: Converts grayscale (`L`) inputs to 3-channel RGB (`do_convert_rgb: true`) and rounds `(H, W)` to multiples of `28` (`patch_size=14 × merge_size=2`).
- **Training (`train/Uni-MuMER-train.yaml`, LLaMA-Factory)**: Sets `image_max_pixels: 262144` (images exceeding `262,144` pixels are downscaled by `smart_resize` while preserving aspect ratio).
- **Inference (`scripts/vllm_infer.py` + `preprocessor_config.json`)**: Uses `qwen_vl_utils.process_vision_info` with the checkpoint's default `min_pixels: 3136` and `max_pixels: 12845056` (no extra manual resize in `vllm_infer.py`). Images whose pixel area falls within `[min_pixels, max_pixels]` keep their native scale (modulo 28-pixel alignment).

For reproducible evaluation, we recommend either using the provided `data.zip` or applying the corresponding preprocessing command below so test images match the training distribution.

---

## 3. CLI Usage Examples

Install dependencies (note: `pycairo` is only needed for `mathwriting-inkml`, `matplotlib` only for `crohme2023-inkml`):

```bash
pip install opencv-python pillow numpy tqdm matplotlib pycairo
```

### CROHME 2014 / 2016 / 2019 (from CoMER `images.pkl`)

```bash
# Exact byte-for-byte reproduction of data.zip:
python preprocess/prepare_hmer_images.py crohme-pkl \
  --pkl /path/to/crohme/2014/images.pkl \
  --output-dir ./data/CROHME/2014/images \
  --exact-two-step
```

### MNE / CROHME `.bmp` (black-background bitmap → white-background JPG)

```bash
python preprocess/prepare_hmer_images.py invert \
  --input-dir /path/to/MNE/N1/img \
  --output-dir ./data/MNE/N1/images
```

### HME100K (grayscale + fixed height `H=120` + RGB)

```bash
python preprocess/prepare_hmer_images.py hme100k \
  --input-dir /path/to/HME100k/test_images \
  --output-dir ./data/HME100K/test/images \
  --height 120
```

### CROHME 2023 (render from official `TC11_CROHME23/INKML`)

```bash
python preprocess/prepare_hmer_images.py crohme2023-inkml \
  --input-dir /path/to/TC11_CROHME23/INKML/test/CROHME2023_test \
  --output-dir ./data/CROHME2023/CROHME2023_test/images
```

### MathWriting (render from official `mathwriting-2024` `.inkml`)

```bash
python preprocess/prepare_hmer_images.py mathwriting-inkml \
  --input-dir /path/to/mathwriting-2024/test \
  --output-dir ./data/MathWriting/test/images
```

---

## 4. References

- **CoMER**: https://github.com/Green-Wood/CoMER
- **PosFormer (MNE)**: https://github.com/SJTU-DeepVisionLab/PosFormer
- **HME100K**: https://github.com/Phymond/HME100K
- **CROHME 2023 (`crohmelib`)**: https://gitlab.univ-nantes.fr/crohme/crohmelib
- **MathWriting**: https://github.com/google-research/google-research/tree/master/mathwriting
- **Qwen2.5-VL**: https://github.com/QwenLM/Qwen2.5-VL
- **LLaMA-Factory**: https://github.com/hiyouga/LLaMA-Factory

