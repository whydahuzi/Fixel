# Fixel: A Plausible 2D-to-3D Top-View Floor Plan Generation Framework

Project homepage for **Fixel** - a framework that converts text prompts or designer-provided
top-view floorplans into complete house-level 3D scenes.

**Live page:** https://whydahuzi.github.io/Fixel/

## Highlights

- **Top-view as scene interface** - room topology, object footprints and spatial relations in one occlusion-light image.
- **Progressive layout parsing** - color-coded structural generation + SAM-Agent instance segmentation + semantics-guided enhancement.
- **Top-view-aware 3D lifting** - TRELLIS.2 adapted with LoRA on a compositional top-view dataset, plus parallel cross-attention with auxiliary isometric views.
- **Layout-aligned assembly** - procedural walls/floors/doors/windows and translation/scale/yaw recovery for every generated mesh.

## Repository layout

```
index.html            # project page
css/, js/             # page styling & interactions
pipeline/             # inference code and setup guide
run_pipeline.sh       # five-stage inference entry point
assets/
  models/             # web-optimized generated GLB scenes (interactive viewer)
  videos/             # intro video + turntable renderings of generated scenes
  images/             # input floorplans, scene renders, figures
```

The interactive viewer uses [`<model-viewer>`](https://modelviewer.dev/); GLBs are quantized
(KHR_mesh_quantization) with 1024px WebP textures for web delivery.

## Local preview

```bash
python -m http.server 8000
# open http://localhost:8000
```

## Inference code

Run Fixel on a color-coded top-view floor plan to segment furniture, enhance the object crops, build the room structure, lift objects with TRELLIS.2, and export the assembled GLB. The [pipeline guide](pipeline/README.md) covers installation, inputs, checkpoints, and how to resume individual stages.

```bash
bash run_pipeline.sh inputs runs/intermediate runs/scenes
```

## Acknowledgments

Fixel builds on these upstream projects.

- **TRELLIS.2** generates textured object meshes. [Source](https://github.com/microsoft/TRELLIS.2) · [Model](https://huggingface.co/microsoft/TRELLIS.2-4B) · [Upstream license](pipeline/lifting/TRELLIS.2-LICENSE)
- **Segment Anything Model 3 (SAM 3)** provides instance segmentation through Hugging Face Transformers. [Source](https://github.com/facebookresearch/sam3) · [Model and access](https://huggingface.co/facebook/sam3) · [Upstream license](https://github.com/facebookresearch/sam3/blob/main/LICENSE)
- **Blender** builds the room structure and assembles the scene. **PyTorch3D** renders silhouettes for pose alignment. [Blender](https://www.blender.org/) · [PyTorch3D](https://github.com/facebookresearch/pytorch3d)
- **Qwen3-VL** provides optional object-aware prompts. [Source](https://github.com/QwenLM/Qwen3-VL) · [Model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

## License

Materials on this page are provided solely for academic and research purposes.

## A personal note

The idea for Fixel took shape in late 2025, and the core framework was largely in place by early 2026. At the time, agents’ 3D capabilities were still fairly limited. By mid-2026, advances in both capability and generalization had already made it difficult to compare Fixel directly with the 3D agents of that period.

Fixel was the first computer vision project I led independently, from the initial idea through implementation. I’m keeping this repository as a record of that work and of the time I spent on it. A few things still feel unfinished. I also remember how happy I was doing the research.
