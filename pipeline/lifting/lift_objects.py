"""Lift per-instance object crops to textured GLBs with TRELLIS.2."""

import argparse
import os
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def images_by_stem(directory):
    if not directory.is_dir():
        raise SystemExit(f"Image directory does not exist: {directory}")
    images = {}
    for image in sorted(directory.iterdir()):
        if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS:
            if image.stem in images:
                raise SystemExit(f"Duplicate image stem in {directory}: {image.stem}")
            images[image.stem] = image
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_folder", type=Path, required=True)
    parser.add_argument("--output_folder", type=Path, required=True)
    parser.add_argument("--model", default="microsoft/TRELLIS.2-4B")
    parser.add_argument("--lora", type=Path, help="PEFT adapter directory")
    parser.add_argument("--iso_folder", type=Path, help="Matching isometric crops for paired-view inference")
    parser.add_argument("--parallel_checkpoint", type=Path, help="Parallel cross-attention weights")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if bool(args.iso_folder) != bool(args.parallel_checkpoint):
        parser.error("--iso_folder and --parallel_checkpoint must be used together")
    if args.iso_folder and not args.lora:
        parser.error("Paired-view inference requires --lora")
    if args.lora and not args.lora.is_dir():
        parser.error(f"LoRA directory does not exist: {args.lora}")
    if args.parallel_checkpoint and not args.parallel_checkpoint.is_file():
        parser.error(f"Parallel checkpoint does not exist: {args.parallel_checkpoint}")

    images = images_by_stem(args.input_folder)
    iso_images = images_by_stem(args.iso_folder) if args.iso_folder else {}
    if args.iso_folder:
        missing = images.keys() - iso_images.keys()
        if missing:
            parser.error(f"Missing isometric images: {', '.join(sorted(missing))}")
    args.output_folder.mkdir(parents=True, exist_ok=True)
    pending = []
    for stem, image in images.items():
        out = args.output_folder / f"{stem}.glb"
        if args.overwrite or not out.is_file() or not out.stat().st_size:
            pending.append((image, out))
    if not pending:
        print("No object meshes to generate.")
        return

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import o_voxel
    from PIL import Image

    if args.iso_folder:
        from trellis2.pipelines.trellis2_image_to_3d_lora_parallel_cross_attn import (
            Trellis2ImageTo3DPipeline,
        )
    elif args.lora:
        from trellis2.pipelines.trellis2_image_to_3d_lora_ss import Trellis2ImageTo3DPipeline
    else:
        from trellis2.pipelines import Trellis2ImageTo3DPipeline

    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(args.model)
    pipeline.cuda()

    for source, out in pending:
        print(f"Lifting {source.name}", flush=True)
        with Image.open(source) as image:
            options = {"image": image.copy(), "pipeline_type": "512"}
        if args.iso_folder:
            with Image.open(iso_images[source.stem]) as image_iso:
                options["image_iso"] = image_iso.convert("RGB")
            options["lora_ckpt"] = str(args.lora)
            options["ckpt_parallel_path"] = str(args.parallel_checkpoint)
        elif args.lora:
            options["ckpt_dir"] = str(args.lora) if source.stem.endswith("_lora") else None

        mesh = pipeline.run(**options)[0]
        mesh.simplify(16777216)
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=51200,
            texture_size=4096,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
        )
        temporary = out.with_suffix(".tmp.glb")
        glb.export(temporary, extension_webp=True)
        temporary.replace(out)


if __name__ == "__main__":
    main()
