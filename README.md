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

## License

Materials on this page are provided solely for academic and research purposes.
