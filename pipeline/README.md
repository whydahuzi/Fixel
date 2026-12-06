# Fixel inference pipeline

Fixel turns an object-furnished top-view floor plan into a textured, house-level GLB. Start from a supplied plan or generate a color-coded structural plan and furnish it with the optional image-generation scripts. See the [Fixel project page](https://whydahuzi.github.io/Fixel/).

| Stage | Input | Output per floor plan |
| --- | --- | --- |
| 1. SAM3 | Furnished top-view image | `mask/`, `center_rgb/`, `square_rgb/`, `segmented_rgb/`, `img_without_masks.png` |
| 2. Object enhancement | Centered object crops | `sr/` |
| 3. Structure | Semantic floor plan and floor texture | `render_base.glb`, `render.png` |
| 4. Object lifting | Enhanced crops and optional matched isometric crops | `3dmodel/*.glb` |
| 5. Alignment and export | Masks, object GLBs and base GLB | `placements.json`, `build_metadata.json` and the assembled scene GLB |

## Installation

Use Linux with an NVIDIA CUDA GPU for TRELLIS.2 and silhouette alignment. The TRELLIS.2 reference environment uses Python 3.10, PyTorch 2.6 and CUDA 12.4. Install Blender 4.5 and make OpenCV importable from Blender's own Python. Its bundled Python can install OpenCV after `-m ensurepip`. Use the Python path reported by Blender in place of `<blender-python>`.

```bash
blender -b --python-expr 'import sys; print(sys.executable); print(sys.version)'
<blender-python> -m ensurepip
<blender-python> -m pip install opencv-python-headless
blender -b --python-exit-code 1 --python-expr 'import cv2; print(cv2.__version__)'
```

From the Fixel repository root, create an image-tools environment and a separate SAM3 environment. In the latter, install a compatible [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/) for your machine before installing the SAM3 requirements.

```bash
python3 -m venv .venv/images
.venv/images/bin/python -m pip install -r pipeline/requirements-images.txt

conda create -n fixel-sam python=3.12 pip
conda activate fixel-sam
python -m pip install -r pipeline/requirements-sam.txt
export SAM_PYTHON="$(command -v python)"
```

This stage uses the Transformers integration. See the [SAM 3 source repository](https://github.com/facebookresearch/sam3) and the [Transformers model documentation](https://huggingface.co/docs/transformers/model_doc/sam3). Accept access to [SAM 3 on Hugging Face](https://huggingface.co/facebook/sam3) and authenticate with `hf auth login` in the SAM environment, or set `SAM3_MODEL_DIR` to a local Transformers-format SAM3 checkpoint. `SAM_DEVICE` can override device selection.

Install upstream TRELLIS.2. Apply the [included Fixel patch](lifting/trellis2-fixel.patch) in a clean checkout if you plan to use Fixel's single-view LoRA or paired-view cross-attention. The base-model path works with upstream alone. The patch is pinned to the upstream revision used to prepare it. See the [TRELLIS.2 installation guide](https://github.com/microsoft/TRELLIS.2/tree/5565d240c4a494caaf9ece7a554542b76ffa36d3#installation).

```bash
export TRELLIS_ROOT="$PWD/.deps/TRELLIS.2"
git clone --recursive https://github.com/microsoft/TRELLIS.2.git "$TRELLIS_ROOT"
git -C "$TRELLIS_ROOT" checkout 5565d240c4a494caaf9ece7a554542b76ffa36d3
git -C "$TRELLIS_ROOT" submodule update --init --recursive

# Optional, for Fixel's adapted models
git -C "$TRELLIS_ROOT" apply --check "$PWD/pipeline/lifting/trellis2-fixel.patch"
git -C "$TRELLIS_ROOT" apply "$PWD/pipeline/lifting/trellis2-fixel.patch"

# Run this in the TRELLIS.2 checkout with Conda initialized
(cd "$TRELLIS_ROOT" && source ./setup.sh --new-env --basic --flash-attn \
  --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm)

conda activate trellis2
python -m pip install -r pipeline/requirements-assembly.txt
# Install PyTorch3D using the upstream instructions for your Torch/CUDA.
# Add PEFT for either Fixel adaptation mode.
python -m pip install peft==0.18.1
export TRELLIS_PYTHON="$(command -v python)"
export FIXEL_PYTHON="$PWD/.venv/images/bin/python"
export BLENDER_BIN=blender
```

Install [PyTorch3D](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) in the TRELLIS.2 environment before stage 5. Configure access to the pretrained TRELLIS.2 model and its feature-extractor weights following upstream instructions. `TRELLIS_MODEL` can point to a local checkpoint directory.

Set `OPENROUTER_API_KEY` in your environment to enable the stage 2 image editing API and optional image-generation commands. These commands send the input images to OpenRouter. They use the Gemini image model configured in each script.

## Run on a floor plan

Place furnished `.png`, `.jpg` or `.jpeg` images under `inputs/`. The geometric input uses red walls (`#FF0000`), purple windows (`#8000FF`) and gold doors (`#FFD700`). If your furnished image changes the structure colors, place a separate color-coded plan beside it with the same stem and an `_raw` suffix, for example `room.png` and `room_raw.png`. Both images must share the same framing and dimensions. Use orthographic images with the furniture footprints visible.

```bash
bash run_pipeline.sh inputs runs/intermediate runs/scenes
```

Each input's relative path is preserved under the work and scene directories. For example, `inputs/home/room.png` yields `runs/scenes/home/room.glb`. Inputs sharing a path before the extension are ambiguous and are rejected.

Use `START_STAGE` and `END_STAGE` to run a range or resume with the expected intermediate files already in place.

```bash
START_STAGE=4 bash run_pipeline.sh inputs runs/intermediate runs/scenes
```

Stages 1, 2 and 4 reuse existing segmentation, enhanced images and object GLBs. Use a fresh work directory when changing inputs, model weights or inference mode. If you have a prepared floor texture, put it in the per-scene work directory as `inpaint.png`, `inpaint.jpg` or `inpaint.jpeg`. Otherwise stage 3 uses `img_without_masks.png`. `FIXEL_DOOR_TEXTURE_DIR` optionally points to a user-supplied texture directory. Set `FIXEL_RENDER_QUALITY` to `fast`, `balanced`, `high` or `ultra` to control silhouette alignment.

## Optional generation and enhancement

Generate a structural plan, then furnish it. The scripts accept `--prompt-file` to replace their bundled prompts. Pair each furnished result with its structural input using the `_raw` convention above.

```bash
"$FIXEL_PYTHON" pipeline/images/generate_floor_plan.py --num-images 1 --output-dir runs/structure
"$FIXEL_PYTHON" pipeline/images/final_floor_plan.py --input-dir runs/structure --output-dir inputs
```

Use the optional semantic enhancement path after stage 1 if you want Qwen3-VL to produce per-object prompts. It needs a Python environment with Qwen3-VL support in Transformers, compatible PyTorch, Accelerate and FlashAttention 2. Set `QWEN_PYTHON` to that environment's Python, or use the SAM environment after adding the dependencies.

```bash
scene=runs/intermediate/room
"$QWEN_PYTHON" pipeline/images/qwen_vl_3.py \
  --center_rgb_dir "$scene/center_rgb" --square_rgb_dir "$scene/square_rgb" --output_dir "$scene"
"$FIXEL_PYTHON" pipeline/images/vlm_json2_sr.py \
  --sam_json "$scene/sr_prompt_results.json" --out_dir "$scene/sr"
START_STAGE=3 bash run_pipeline.sh inputs runs/intermediate runs/scenes
```

For Fixel's single-view adaptation, set `FIXEL_LORA_DIR` to a compatible PEFT adapter directory. The reference selector applies it to the SAM3 crop stems ending in `_lora` (chairs and tables). For paired views, use the same object stems in `sr/` and `iso/` and provide the paired-view PEFT adapter and parallel cross-attention checkpoint.

```bash
"$FIXEL_PYTHON" pipeline/images/generate_iso_image.py \
  --in_dir "$scene/sr" --out_dir "$scene/iso" --qwen_json "$scene/sr_prompt_results.json"
export FIXEL_LORA_DIR=/path/to/peft-adapter
export FIXEL_PARALLEL_CHECKPOINT=/path/to/cross_attn_iso.bin
START_STAGE=3 bash run_pipeline.sh inputs runs/intermediate runs/scenes
```

Dataset contents, experiment outputs and learned Fixel weights are separate from this source release. TRELLIS.2's license is included with the [upstream adaptation patch](lifting/trellis2-fixel.patch). [TRELLIS.2 MIT license](lifting/TRELLIS.2-LICENSE).
