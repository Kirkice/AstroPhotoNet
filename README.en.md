<div align="center">

<img src="astrophotonet/static/logo.svg" alt="" width="96" height="96" />

# AstroPhotoNet

[简体中文](README.md) &nbsp; | &nbsp; **English**

**Deep-sky image restoration, stellar profile preservation and full-resolution diagnostics**

[Quick start](#quick-start) · [Models and weights](#models-and-weights) · [Results](#results) · [Studio](#studio) · [Diagnostics](#diagnostics) · [Data and licensing](#data-and-licensing)

</div>

[![Full field: input on the left and AstroPhotoNet V4 on the right](assets/v4/8567-overview.png)](assets/v4/8567-overview.png)

*The same field before and after processing with V4, epoch 191. Both panels use the same display scale. Click to enlarge.*

AstroPhotoNet starts with a stacked deep-sky image. It learns separate corrections for the sky background, diffuse nebulosity and stars. Global tone mapping and local detail restoration are evaluated separately, so you can check whether a darker sky came at the cost of faint stars, distorted stellar profiles or broken gradients.

**Using a Seestar? Start with a stretched RGB PNG.** The included V4 checkpoint can process a single stack without a reference image or training data. For linear data, see the [FITS workflow](#linear-fits).

> [!IMPORTANT]
> This project produces display images. Neural processing does not replace dark or flat calibration. Keep the raw exposures and linear stack for photometry and for checking whether faint structures are real.

## Quick start

### 1. Get the code

Use Git and **Python 3.10 or newer**. Skip the large training images if you only need inference. In PowerShell:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone https://github.com/Kirkice/AstroPhotoNet.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd AstroPhotoNet
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

<details>
<summary>Linux / macOS</summary>

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Kirkice/AstroPhotoNet.git
cd AstroPhotoNet
python3 -m venv .venv
source .venv/bin/activate
```

On Apple Silicon, use a native arm64 Python environment.

</details>

### 2. Install and select a device

For NVIDIA RTX acceleration, install a compatible CUDA build of PyTorch in the active environment using the [official installer guide](https://pytorch.org/get-started/locally/). Then run these commands from the repository root:

```bash
python -m pip install -e .
astrophotonet --help
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'MPS:', torch.backends.mps.is_available())"
```

`astrophotonet` and `python -m astrophotonet` are equivalent. Automatic device selection prefers **CUDA → MPS → CPU**. Override it with `--device cuda`, `--device mps` or `--device cpu`. FITS calibration, registration and stacking run on the CPU.

### 3. Process a stack

Save your stretched 8-bit or 16-bit RGB image as `light.png`, without an alpha channel.

```bash
astrophotonet denoise --task joint --checkpoint models/joint-asinh-v4-191.pt --source light.png --output output/result.png
```

The result is a **16-bit RGB PNG at the original resolution**. Inference uses overlapping tiles with `--tile 512 --halo 96` by default. If GPU memory is limited, try `--tile 384 --halo 96`. Use multiples of eight and keep `tile > 2 × halo`. Smaller tiles do not downsample the output.

<details>
<summary>No stack available? Download the LBN 777 pair only</summary>

Install [Git LFS](https://git-lfs.com/), then run:

```bash
git lfs install
git lfs pull --include="res/lbn777/*.png"
astrophotonet denoise --task joint --checkpoint models/joint-asinh-v4-191.pt --source res/lbn777/light.png --output output/lbn777-v4.png
```

Compare `light.png`, the output and `truth.png` side by side. The reference is a calibrated stack rather than an artist's edit. It is useful for examining the trade-off between noise reduction and the preservation of faint dust.

</details>

## Models and weights

| Model | Input and command | Availability | Intended use |
|---|---|---|---|
| **V4 · Joint** | Stretched RGB · `denoise --task joint` | [Epoch 191](models/joint-asinh-v4-191.pt) | First inference, fixed baseline, full-frame comparisons |
| **V6.5 · AstroPhotoNet** | Stretched RGB · `denoise --task v6` | [55 pairs · epoch 8](models/v6-nebula-55-epoch8.pt) | Regional nebula protection, faint stars and gradient diagnostics |
| V5 · AstroFusion | Stretched RGB · `denoise --task v5` | Train locally | Experiments separating restoration from style |
| **M15 · FITS** | Linear FITS stack · `infer` | [Epoch 32](models/m15-soft-tone-v2.pt) | Linear workflow and ONNX integration |

V6.5 can load V4 weights directly. New branches start with zero correction: **migration alone does not train them**. RGB PNG and FITS checkpoints are not interchangeable. The loader also recognizes V6, V6.4 and pre-rename V6.5 checkpoints.

Run the regional model directly (lowest non-EMA validation loss over 10 fine-tuning epochs):

```bash
astrophotonet denoise --task v6 --checkpoint models/v6-nebula-55-epoch8.pt --source light.png --output output/v6.png
```

### V8 · Layered neural super-resolution (experimental script)

V4–V7.2 and AstroSR **do not require diffusion weights**. Run [render.py](runs/rosette-sr/render.py) from the repository root. V8 is not part of Studio or the wheel. It requires NVIDIA CUDA; the setup below was tested on Windows with Python 3.10 and an RTX 4070.

| Required for V8 | Local path | Availability |
|---|---|---|
| V7.1 checkpoint with V6.5 backbone and scene parameters | `runs/v71-55x30/best.pt` | Not bundled, about 3.5 MiB. Supply a V7.1 checkpoint or train one below. Renaming a V6.5 checkpoint does not convert it. |
| OSEDiff general SR adapter (not the face variant) | [osediff.pkl](runs/rosette-sr/weights/osediff.pkl) | **Included in Git**, 20,072,053 bytes. Requires the base model. |
| [Stable Diffusion 2.1 Base](https://huggingface.co/Manojb/stable-diffusion-2-1-base) | `runs/rosette-sr/weights/sd/` | Download about 2.4 GiB of FP16 weights and configs separately. Preserve the directory structure. |
| V7.2 ISP | [astrophoto_isp/](astrophoto_isp/) | Included in source. No additional weights or Siril installation. |

After restoration and separation, stars receive bicubic interpolation only. The nebula passes through V7.1 and V7.2 before one OSEDiff pass. The sky receives a separate pass blended at 15% with 85% bicubic interpolation. Both passes share weights. Manual prompts replace RAM and DAPE. Real-ESRGAN, SDXL and ControlNet are not required. Generated textures are not observational data.

**Install and download** in the activated project environment. Skip the first command if compatible CUDA builds of PyTorch and torchvision are already installed. Downloads need network access; inference reads local files only.

```powershell
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e .
python -m pip install diffusers==0.33.1 transformers==4.49.0 accelerate==1.5.2 peft==0.14.0 huggingface-hub==0.29.3 tokenizers==0.21.1 safetensors==0.8.0 Pillow scipy
huggingface-cli download Manojb/stable-diffusion-2-1-base --revision 0094d483a120f3f33dafbd187ea4aa60d10de75c --local-dir runs/rosette-sr/weights/sd --include "scheduler/scheduler_config.json" "tokenizer/*.json" "tokenizer/merges.txt" "text_encoder/config.json" "text_encoder/model.fp16.safetensors" "unet/config.json" "unet/diffusion_pytorch_model.fp16.safetensors" "vae/config.json" "vae/diffusion_pytorch_model.fp16.safetensors"
```

**Supply or train V7.1**. Skip this if `best.pt` is already in place. Replace the example paths with aligned RGB pair directories containing `light.png` and `truth.png`. Validation fields must be separate from both training sets, including the backbone's. This creates a compatible checkpoint, not a reproduction of the experiment.

```powershell
astrophotonet train-v7 --task v7.1 --checkpoint models/v6-nebula-55-epoch8.pt --train pairs/field-a pairs/field-b --val pairs/field-c --run runs/v71-55x30
```

**Render** with your input path and target description. The 2× 16-bit RGB output is `runs/v8/<input parent directory name>/<input stem>/merged.png`, alongside the intermediate layers. Reusing the same output path overwrites earlier results.

```powershell
python runs/rosette-sr/render.py sd --v8 "res/M42 猎户座大星云/light.png" "Orion Nebula"
```

<details>
<summary>V8.1 · Layered SDXL + Canny ControlNet super-resolution (experimental)</summary>

V8.1 keeps the V7.1 checkpoint, built-in ISP and star protection from V8, but uses the two models below instead of SD 2.1 and OSEDiff for nebula and sky. Output: `runs/v8.1/<input parent directory name>/<input stem>/merged.png`. Generated textures are not observations.

```powershell
python runs/rosette-sr/render.py xl --v8.1 "res/M45 昴星团 IMG_8555/light.png" "Pleiades, faint blue reflection nebula and fine wisps of interstellar dust"
```

The separate `xl` mode uses [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and [Canny ControlNet Small](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0-small), about 6.8 GiB combined. It reads the fixed input `runs/rosette-model-comparison/V7.2.png`; it is not the V8 nebula branch.

```powershell
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 --revision 462165984030d82259a11f4367a4eed129e94a7b --local-dir runs/rosette-sr/weights/xl --include "scheduler/scheduler_config.json" "tokenizer*/*.json" "tokenizer*/merges.txt" "text_encoder*/config.json" "text_encoder*/model.fp16.safetensors" "unet/config.json" "unet/diffusion_pytorch_model.fp16.safetensors" "vae/config.json" "vae/diffusion_pytorch_model.fp16.safetensors"
huggingface-cli download diffusers/controlnet-canny-sdxl-1.0-small --revision edd85f64c5f87dfb6d73762949d9daca16389518 --local-dir runs/rosette-sr/weights/control --include "config.json" "diffusion_pytorch_model.fp16.safetensors"
```

</details>

**Attribution and license:** `preset/models/osediff.pkl` from [OSEDiff by Rongyuan Wu et al.](https://github.com/cswry/OSEDiff/tree/cdd3b7b04850fa9bb7faf8f2187edd279cc96507) is redistributed unchanged under the upstream [Apache 2.0 license](runs/rosette-sr/weights/LICENSE-2.0.txt), not this project's MIT license. SHA-256: `94821389ce33e2bd314e6e782547b26fcff248715993ad9c754c06f7e6c27804`. The base models and ControlNet are subject to the separate OpenRAIL++ terms on their model cards.

### V7.2 · Bundled ISP

Select V7.2 in Studio with V6.5 or V7.1 weights. No Siril installation or C compiler is required. The commands `--siril-profile` and `siril-pairs` now use the bundled processor. Filters were ported from Siril 0.99.11 with a separate Gaussian RL implementation; expect differences from Siril 1.4.

[AstroPhoto ISP](astrophoto_isp/__main__.py) also runs independently with only Python, NumPy and OpenCV. It filters the supplied frame without neural restoration or star separation. Prefer a starless image and a new output path:

```bash
python -m astrophoto_isp diffuse.png output/processed.png --profile balanced
```

```bash
astrophotonet denoise --task v7.2 --checkpoint models/v6-nebula-55-epoch8.pt --source light.png --output output/v72.png --siril-profile balanced
```

After V7.1, a separate offline process receives a starless 16-bit PNG. The masked diffuse correction is recombined before optional `--upscale 2 --quality pro`. Use stretched RGB images at least 64 pixels on each side. `balanced` uses adaptive Asinh, wavelets and colour; `detail` uses a synthetic Gaussian PSF with two RL iterations and wavelets (check ringing); `color` increases stretch and saturation; `gradient` blends a first-order background correction (avoid extended nebulosity).

```bash
astrophotonet siril-pairs --pairs "res/NGC 2237 玫瑰星云" "res/M45 昴星团" --checkpoint models/v6-nebula-55-epoch8.pt --output runs/review72
astrophotonet siril-pairs --select runs/review72 --pick 0001=balanced --pick 0002=v7.1 --output runs/picks72
astrophotonet train-v7 --task v7.1 --checkpoint models/v6-nebula-55-epoch8.pt --train runs/picks72/0001/rosette_p1/RGB --val runs/picks72/0002/m45/RGB --run runs/fit72
```

Inspect each `contact.png` and full-size candidates before choosing. `review.json` ranks candidates by clipping, dark-region residuals, contrast and stellar peak changes relative to V7.1, not absolute quality. Only explicit picks are copied to a new directory. These are pseudo-targets, not independent ground truth. The standalone processor is not differentiated: evaluate the trained ISP with `--task v7.1` on unseen real pairs. Using `v7.2` applies the bundled filters again.

### V7.1 · Adaptive rendering

Select V7.1 in Studio or run:

```bash
astrophotonet denoise --task v7.1 --checkpoint models/v6-nebula-55-epoch8.pt --source light.png --output output/v71.png
```

Starless brightness, colour differences and shape guide local blending of warm emission, blue reflection and galaxy contrast. Bright fields receive less stretch, added highlights roll off smoothly, and clusters retain their stellar brightness. This is image-based routing, not a trained object classifier.

Start with V6.5 weights. To fit a dedicated head, add `--task v7.1` to the `train-v7` command below and use a fresh run directory. Use `evaluate-png --task v7.1` for evaluation. Trained V7 and V7.1 ISP checkpoints are version-specific.

### V7 · Warm nebula (recipe B)

Select V7 in Studio with an RGB PNG, or use the CLI with RGB PNG or JPEG. The default output is a full-resolution 16-bit RGB PNG.

```bash
astrophotonet denoise --task v7 --checkpoint models/v6-nebula-55-epoch8.pt --source light.png --output output/v7.png
```

V7 separates stars after V6.5 restoration. Red excess and sky brightness gate a warm stretch, multiscale contrast and highlight grading before stellar recombination. It targets emission nebulae on dark skies. Adjust `--nebula`, `--contrast`, `--color` and `--shrink` in [0, 1]. `--overall 0` returns the input; use `--task v6` for restoration alone.

**V6.5 weights start with the recipe, not a pretrained V7 head.** To learn scene-dependent adjustments, supply aligned `light.png` and edited `truth.png` pairs from the same captures. The frozen backbone runs once per pair. Replace the example paths with distinct fields, keeping validation separate from all current and inherited training fields:

```bash
astrophotonet train-v7 --checkpoint models/v6-nebula-55-epoch8.pt --train pairs/field-a pairs/field-b --val pairs/field-c --run runs/v7-warm
```

The new run directory contains `best.pt` (lowest validation RGB MAE on fixed pixel samples) and `last.pt`. Both include the backbone and ISP. Use either for inference or `evaluate-png --task v7` on unseen fields.

## Results

### From a full field to individual stars

[![Matched crops of a dust lane, a star group with nebulosity and a faint star field](assets/v4/8567-details.png)](assets/v4/8567-details.png)

*Each panel is a 480 × 272 native-resolution crop. Top to bottom: dust lane, bright stars and gas, faint star field. Input on the left, V4 on the right.*

In `IMG_8567.jpg` (1289 × 1072), median grayscale intensity rose from 52 to 60 in the dust-lane crop and fell from 29 to 20 in the faint star field. Of 4,735 measurable input stars, 4,569 matched a detection in the output (**96.49%**). Intensities use a 0–255 display scale. They do not measure signal-to-noise ratio or absolute flux. [Stellar profile analysis, in Chinese](v5_analysis.md)

### Full-frame error on held-out fields

V4 continued from V3 epoch 164 on 31 image pairs. Validation loss on M78 selected epoch 191. The four images below were held out of model selection for that experiment. Values are normalized full-resolution RGB mean absolute error against `truth.png`. Lower is better; bold indicates the lowest error in each row.

| Held-out image | Unprocessed Light | V3 · 164 | V4 · 191 |
|---|---:|---:|---:|
| Seestar · M45, capture 1 | 0.074708 | **0.046817** | 0.048544 |
| Seestar · M45, capture 2 | 0.047299 | 0.011538 | **0.010462** |
| Moana · M45 RGB | **0.021526** | 0.042784 | 0.039904 |
| Moana · LBN 777 | **0.029385** | 0.056870 | 0.053218 |

V4 improved on V3 in three of four images. On both Moana images, the original stack remained closer to the reference than either model. These four images cover only two fields. Review the input, stellar profiles and faint gradients alongside whole-frame error before choosing a checkpoint.

## Imaging architecture

V6.5 retains the NAF-style residual U-Net from V4. It encodes the field once, predicts local corrections on tiles and combines them in full-image coordinates.

```mermaid
flowchart LR
    I[RGB stack] --> G[Scene encoder]
    I --> P[Star, sky and diffuse priors]
    P --> U[Tiled residual U-Net]
    G -->|Spatial conditioning| U
    G --> C[Asinh tone and OKLab color]
    I --> C
    U --> E[Sky, nebula and star experts]
    U --> W[Wavelet, contrast and star corrections]
    E --> S[Full-frame assembly and projection]
    W --> S
    S --> R[Bounded residual composition]
    C --> R
    R --> O[16-bit RGB PNG]
```

- **Global color.** A preview of the entire field guides tone and OKLab adjustments so that tiles share a consistent exposure.
- **Local structure.** The 19 input channels combine image data, soft masks, scene context and signal priors. Only training requires a reference image.
- **Stars and gradients.** The model treats stellar cores, wings and diffuse structures separately. The P0 experiment attenuates new wavelet-induced jumps in weak signals and penalizes out-of-range corrections before soft limiting.

[Network](astrophotonet/v6/model.py) · [Full-resolution inference](astrophotonet/v6/inference.py) · [Losses](astrophotonet/v6/losses.py) · [V6 experimental design, in Chinese](v6_plan.md)

## Studio

**AstroPhotoNet Studio** runs training, inference, comparisons and super-resolution locally without Node.js. To use the bundled pairs, fetch the Git LFS objects under `res/` first.

```bash
git lfs install
git lfs pull --include="res/**"
astrophotonet web --config configs/v6_adapter.toml --port 8877
```

Open [127.0.0.1:8877](http://127.0.0.1:8877/). If you have weights, start at step 3.

1. **Training configuration**: Check the split, sampling, losses, initial weights and run name on the node canvas.
2. **Training monitor**: Track training, validation, EMA and checkpoint writes. Compare the input, prediction, reference and residual at any saved epoch. Open a saved Joint or V6 RGB run directly in the inference view.
3. **Inference and super-resolution**: Drop or select your own 8/16-bit RGB PNG (up to 128 MiB and 40 megapixels). Select weights, device, tile settings and V6 style controls. Keep native resolution or upscale by 1.5×, 2×, 3× or 4×. Choose AstroSR alone to bypass restoration. The viewer shows the original until processing produces an output, then opens a before/after comparison.
4. **Inspect and export**: Switch between single, wipe and side-by-side views, load native resolution on demand and download separate 16-bit PNGs for restoration and upscaling. V4 and V6.5 blend branches automatically. Manual blending is available only when configuring a standalone expert in the training workspace.

Training, fusion and rendering share one job slot. Closing the browser leaves jobs running; stopping the server interrupts them. Imports and results remain in `.web/uploads/` and `.web/renders/` under the runs directory. Large upscale factors can consume substantial disk space.

For a fresh V4 run, use [`configs/joint.toml`](configs/joint.toml). Without `--config`, Studio loads the standalone RGB denoising task rather than V4.

## Paired data and training

### Data contract

Each sample directory contains two registered, identically oriented RGB images with the same dimensions. Both must already be stretched. The first analysis writes a `masks/` cache, so the data directory must be writable.

| Role | Contents | Recommendation |
|---|---|---|
| `light.png` | Light-only stack or live stack | Retain the noise and gradients expected at inference time |
| `truth.png` | Calibrated stack or finished image of the same field | Record exposure, calibration and editing differences |
| Field | Captures, crops and exposure variants of the same object | Keep the entire group in one split to avoid leakage |

See the [default RGB split](configs/rgb.toml). V6 supports reference quality grades: A receives full supervision, B is weighted by local structural agreement, C retains coarse and tonal supervision, and D is excluded via `exclude`. Relative paths in TOML resolve from the configuration file; CLI paths resolve from the working directory.

### V6.5 training routes

| Configuration | Trainable components | Peak learning rate | Run directory |
|---|---|---:|---|
| [Adapter](configs/v6_adapter.toml) | Scene, spatial and detail branches; V4 frozen | `5e-5` | `runs/v6-adapter/` |
| [Decoder](configs/v6_decoder.toml) | Final decoder level | `1e-6` | `runs/v6-decoder/` |
| [Decoder2](configs/v6_decoder2.toml) | Final two decoder levels | `3e-6` | `runs/v6-decoder2/` |
| [P0](configs/v6_p0.toml) | Final two levels with gradient protection and loss balancing | `3e-6` | `runs/v6-p0/` |

P0 uses `nebula_weight` to match signed differences between 5 and 17 pixel luminance averages away from stars, preserving faint ridges and dust lanes. With `slope_preserve = 1`, the wavelet guard suppresses only locally added contrast in high-confidence nebula and stellar regions while retaining sky denoising. Older checkpoints retain their original rendering. Start a new run with `--init-from` after changing loss weights; do not resume or compare total losses across objectives.

Train the Adapter first. The other three configurations are **parallel experiments**, each initialized from the Adapter's `best_ema.pt`. They do not depend on one another. For example, to run P0:

```bash
astrophotonet train-png --config configs/v6_adapter.toml
astrophotonet train-png --config configs/v6_p0.toml
astrophotonet denoise --task v6 --checkpoint runs/v6-p0/best_ema.pt --source light.png --preset natural --output output/p0.png
```

P0 supervises RGB slopes at 2, 4, 8, 16, 32, 64 and 128 pixels. `balance_ratio = 0.2` targets 20% of the weighted low-frequency gradient norm, not a fixed percentage of total loss. Training backpropagates `train_optimized_loss`, while validation and EMA selection use fixed weights. The checkpoint stores `wavelet_guard` for inference; P0 already enables it during `initial_validation`.

### Checkpoints and resuming

| File | Purpose |
|---|---|
| `best.pt` | Regular weights with the lowest validation loss |
| `best_ema.pt` | Independently selected moving-average weights for inference or initialization, not optimizer recovery |
| `last.pt` | Last complete epoch, AdamW, EMA, schedule and active gradient-balancing state |
| `metrics.jsonl` | Epoch losses, per-field scores, learning rate and sampled gradient norms |

```bash
astrophotonet train-png --config configs/v6_p0.toml --resume runs/v6-p0/last.pt --epochs 5
```

`--epochs 5` adds five epochs. Keep the data split and training objective unchanged. Resuming does not restart a completed cosine schedule. To change stage or loss settings, use `--init-from` with a new `--run`. Do not rank runs by total loss when their objectives differ.

## Diagnostics

### Evaluate a held-out field

The Adapter validates on M78. Decoder, Decoder2 and P0 give M78 and M45 equal weight during selection. The three M45 views together account for half of the validation score and **are no longer independent tests** for those runs. The following example uses LBN 777. Choose a new output directory.

```bash
astrophotonet compare-png --pairs res/lbn777 --model V4 models/joint-asinh-v4-191.pt --model Adapter runs/v6-adapter/best_ema.pt --model P0 runs/v6-p0/best_ema.pt --output output/holdout
```

Inspect `report.md`, `report.json`, native-resolution PNGs and matched crops. Ask three questions:

1. Did reducing background noise also erase faint nebulosity?
2. Are faint-star matches, centroids and FWHM stable? Did dark rings appear around bright stars?
3. Did smooth regions acquire new intensity steps, bands or clipped colors? Compare against Light first, then the reference.

### Trace a change to its processing stage

```bash
astrophotonet diagnose-png --checkpoint runs/v6-adapter/best_ema.pt --pairs res/denoise/M78 --output output/trace-m78
```

`diagnose-png` can inspect training or validation images. It uses the `natural` preset and records intermediate results around tone mapping, color grading, RGB projection, wavelets and soft limiting. `report.json` includes added and removed jumps, high-frequency Tanh saturation and shadow compression.

| Artifact | Interpretation |
|---|---|
| `jumps.png` | Red: added; blue: removed; yellow: retained. Edges are matched by position and direction, then dilated for display |
| `gradient.png` | Maximum RGB slope error in smooth reference regions; white at 0.02 and above |
| `tanh95.png` / `shoulder.png` / `deep.png` | Absolute high-frequency gain at 0.95, entry into soft limiting, and residual response derivative below 0.1 |
| `*.npy` | Unclipped HWC RGB float32 values. Residual PNGs use mid-gray for zero and 4× gain for visibility |

> A full trace of one 4656 × 3520 image can occupy about 2 GB. Start with one field. Detected jumps are diagnostic leads, not a count of visible bands.

## Additional workflows

<details>
<summary>Layer decomposition, independent RGB denoising and offline upscaling</summary>

```bash
astrophotonet decompose --source light.png --output output/layers
astrophotonet superres --source light.png --scale 2 --quality pro --output output/upscaled.png
```

Neither command requires model weights. Decomposition exports stars, candidate nebulosity, sky, soft masks and reconstruction error. Add the three layers directly without reapplying the masks. A low reconstruction error does not guarantee physical separation. To upscale after restoration, pass `--upscale 2` to `denoise`.

[`configs/denoise.toml`](configs/denoise.toml) trains the standalone `full` model. For layer-specific experiments, generate masks with `masks`, train `sky`, `nebula` and `stars` experts separately and combine them with `fuse`. Use `astrophotonet <command> --help` for options.

</details>

### AstroFusion V5

V5 separates restoration, style and joint fine-tuning. It uses a distinct 24-channel input and a stellar bypass. Train with [`v5_restore.toml`](configs/v5_restore.toml), [`v5_style.toml`](configs/v5_style.toml) and [`v5_joint.toml`](configs/v5_joint.toml), in that order. No pretrained V5 weights are included. [V4 vs. V5 review, in Chinese](v5_analysis.md)

### Linear FITS

Use `infer` for a linear stack. The included M15 checkpoint was trained and checked only on this globular cluster. It is not a general-purpose Seestar model.

```bash
astrophotonet infer --source source.fits --checkpoint models/m15-soft-tone-v2.pt --baseline output/baseline.png --output output/m15.png
```

<details>
<summary>Reproduce M15 calibration, registration, training and ONNX export</summary>

Use entry **044 M15** in the [download index](deep_sky_downloads.md). Place the two ZIP archives and `M15.jpg` in `datasets/044_M15/` without extracting the archives. This reduced-resolution example exercises the workflow:

```bash
astrophotonet stack-rgb --lights datasets/044_M15/M15_60sec_1x1_RGB.zip --calibration datasets/044_M15/Calibration_Masters_G90.zip --output datasets/044_M15/source_bin8.fits --bin 8
astrophotonet prepare --source datasets/044_M15/source_bin8.fits --target datasets/044_M15/M15.jpg --field M15 --align --max-side 512 --output datasets/044_M15/pair_preview
astrophotonet train --config configs/train.toml
python -m pip install -e ".[onnx]"
astrophotonet export-onnx --checkpoint runs/m15_config/last.pt --output output/astrophotonet.onnx
```

`stack-rgb` expects monochrome exposures taken through separate R/G/B filters, not Bayer frames. Start at `prepare` if you already have a linear stack. For native resolution use `--bin 1` and omit `--max-side`. For a real validation run, remove `train_only` from the [FITS configuration](configs/train.toml) and specify separate validation fields.

The ONNX graph contains only the fixed-size, six-channel tile network. External runtimes must reproduce [input preprocessing](astrophotonet/images.py) and [post-stitch star protection and coverage fading](astrophotonet/postprocess.py).

</details>

## Data and licensing

The main project uses the [MIT License](LICENSE). The standalone tool in `astrophoto_isp/` is [GPL-3.0-or-later](astrophoto_isp/LICENSE.md), not MIT. Redistribute it with the notices, licence and corresponding source as required by the GPL. Third-party images, calibration frames and datasets retain their original terms. The pairs below were registered and stacked from **Moana Project** exposures licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Field and paired images | Source | Pair construction |
|---|---|---|
| [LBN 777](res/lbn777/) | [Baby Eagle](https://erellaz.com/moana/open-datasets/baby-eagle/) | Same 131 RGB lights; reference calibrated with a 120 s master dark and RGB flats |
| [M8](res/m8_t1p1/) | [Lagoon Nebula](https://erellaz.com/moana/open-datasets/lagoon-nebula/) | T1P1 only, 54 RGB lights; reference calibrated with a 120 s master dark and RGB flats |
| [Rosette Nebula](res/rosette_p1/) | [Rosette Nebula](https://erellaz.com/moana/open-datasets/rosette-nebula/) | P1 only, 61 × 300 s RGB; reference calibrated with a master dark and RGB flats |
| [NGC 7000](res/ngc7000/) | [Cygnus Wall](https://erellaz.com/moana/open-datasets/ngc-7000/) | 45 min light-only vs. 23 h 30 min calibrated stack; SII / Hα / OIII, excluded from natural-color RGB training |

M15 training data: [Moana Project · M15](https://erellaz.com/moana/open-datasets/m15/), subject to the [project's data terms](https://erellaz.com/moana/open-datasets/). See the [download index](deep_sky_downloads.md) and [CSV catalogue](deep_sky_pairs.csv) for additional exposures and corresponding finished images.

---

Developer check: `python -m unittest discover -s tests -v`. The Windows directory symlink test requires Developer Mode or equivalent privileges. Keep local `runs/`, `output/`, raw exposures and unlicensed material out of commits.
