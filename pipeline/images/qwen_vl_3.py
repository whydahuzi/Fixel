import argparse
import json
from pathlib import Path
import os
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


DEFAULT_MODEL_PATH = "Qwen/Qwen3-VL-8B-Instruct"
VALID_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Batch process paired images from center_rgb and square_rgb folders, "
            "then save all generated information into a JSON file."
        )
    )
    parser.add_argument("--center_rgb_dir", required=True, type=Path, help="Path to the center_rgb folder")
    parser.add_argument("--square_rgb_dir", required=True, type=Path, help="Path to the square_rgb folder")
    parser.add_argument("--output_dir", required=True, type=Path, help="Directory to save the output JSON")
    parser.add_argument(
        "--model-path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Qwen3-VL model ID or local checkpoint directory",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="sr_prompt_results.json",
        help="Output JSON filename inside output_dir",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum number of generated tokens per image pair",
    )
    return parser.parse_args()


def load_model_and_processor(model_path: str):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def build_messages(first_image_path: Path, second_image_path: Path):
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": str(first_image_path),
                },
                {
                    "type": "image",
                    "image": str(second_image_path),
                },
                {
                    "type": "text",
                    "text": (
                        "The first image is a segmented top-view image of a single furniture object. "
                        "The second image is a square crop centered on the same object and includes surrounding environment. "
                        "Your task is to identify the furniture in the first image and describe its basic features. "
                        "Focus on the first image, and use the second image only as auxiliary context. "
                        "Do not describe the surrounding room unless necessary for identifying the furniture.\n\n"
                        "Please output the result in the following JSON format only:\n"
                        "{\n"
                        '  "furniture_category": "",\n'
                        '  "basic_features": "",\n'
                        '  "shape": "",\n'
                        '  "color_or_material": "",\n'
                        '  "top_view_clues": "",\n'
                        '  "confidence": "high/medium/low"\n'
                        "}\n\n"
                        "Keep each field concise. "
                        "If some attribute cannot be determined from the image, write 'Unknown'. "
                        "Return valid JSON only, with no markdown code fence and no extra explanation."
                    ),
                },
            ],
        }
    ]


def safe_json_loads(text: str):
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, str(exc)


def build_sr_prompt(info: dict) -> str:
    furniture_category = info.get("furniture_category", "Unknown")
    basic_features = info.get("basic_features", "Unknown")
    shape = info.get("shape", "Unknown")
    color_or_material = info.get("color_or_material", "Unknown")
    top_view_clues = info.get("top_view_clues", "Unknown")

    return (
        f"The image shows a {furniture_category} from a top-view perspective. "
        f"Basic features: {basic_features}. "
        f"Shape: {shape}. "
        f"Color or material: {color_or_material}. "
        f"Top-view clues: {top_view_clues}.\n\n"
        "Please perform high-fidelity super-resolution on this image. "
        "Strictly preserve the original object identity, structure, layout, silhouette, viewpoint, and spatial boundaries. "
        "Do not add new objects or nonexistent parts. "
        "Do not alter the furniture category. "
        "Do not hallucinate unsupported textures or structures. "
        "Use the semantic description only as weak guidance to recover faithful fine details. "
        "The final output should be sharper, clearer, and fully consistent with the input image."
    )


def get_negative_prompt() -> str:
    return (
        "do not change object category, do not alter layout, do not modify viewpoint, "
        "do not add extra furniture, do not hallucinate new structures, "
        "do not generate unsupported textures, do not oversmooth, do not distort boundaries"
    )


def collect_image_pairs(center_dir: Path, square_dir: Path):
    center_files = {
        path.name: path
        for path in center_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_SUFFIXES
    }
    square_files = {
        path.name: path
        for path in square_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VALID_SUFFIXES
    }

    common_names = sorted(center_files.keys() & square_files.keys())
    missing_in_square = sorted(center_files.keys() - square_files.keys())
    missing_in_center = sorted(square_files.keys() - center_files.keys())

    pairs = [(name, center_files[name], square_files[name]) for name in common_names]
    return pairs, missing_in_square, missing_in_center


def process_single_pair(
    model,
    processor,
    first_image_path: Path,
    second_image_path: Path,
    max_new_tokens: int,
):
    messages = build_messages(first_image_path, second_image_path)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    raw_result = output_text[0].strip()
    parsed_result, parse_error = safe_json_loads(raw_result)

    if parsed_result is None:
        parsed_result = {
            "furniture_category": "Unknown",
            "basic_features": "Unknown",
            "shape": "Unknown",
            "color_or_material": "Unknown",
            "top_view_clues": "Unknown",
            "confidence": "low",
        }

    return {
        "image_path": str(first_image_path),
        "context_image_path": str(second_image_path),
        "furniture_info": parsed_result,
        "sr_prompt": build_sr_prompt(parsed_result),
        "negative_prompt": get_negative_prompt(),
        "raw_model_output": raw_result,
        "parse_error": parse_error,
    }


def main():
    args = parse_args()
    center_dir = args.center_rgb_dir
    square_dir = args.square_rgb_dir
    output_dir = args.output_dir
    save_path = output_dir / args.output_name

    if os.path.exists(save_path):
        raise FileExistsError(f"Output file already exists: {save_path}. Please choose a different name or remove the existing file.")


    if not center_dir.is_dir():
        raise FileNotFoundError(f"center_rgb folder not found: {center_dir}")
    if not square_dir.is_dir():
        raise FileNotFoundError(f"square_rgb folder not found: {square_dir}")

    pairs, missing_in_square, missing_in_center = collect_image_pairs(center_dir, square_dir)
    if not pairs:
        raise ValueError("No same-named image pairs were found between the two folders.")

    model, processor = load_model_and_processor(args.model_path)

    results = []
    for index, (name, first_image_path, second_image_path) in enumerate(pairs, start=1):
        print(f"[{index}/{len(pairs)}] Processing {name}")
        result = process_single_pair(
            model=model,
            processor=processor,
            first_image_path=first_image_path,
            second_image_path=second_image_path,
            max_new_tokens=args.max_new_tokens,
        )
        result["file_name"] = name
        results.append(result)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_data = {
        "center_rgb_dir": str(center_dir),
        "square_rgb_dir": str(square_dir),
        "total_pairs": len(results),
        "missing_in_square_rgb": missing_in_square,
        "missing_in_center_rgb": missing_in_center,
        "results": results,
    }

    with open(save_path, "w", encoding="utf-8") as file:
        json.dump(save_data, file, ensure_ascii=False, indent=2)

    print(f"Saved {len(results)} results to: {save_path}")


if __name__ == "__main__":
    main()
