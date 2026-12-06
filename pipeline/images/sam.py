import os
import argparse

import numpy as np
import torch
from PIL import Image
from dataclasses import dataclass
from typing import List
import cv2
from transformers import Sam3Processor, Sam3Model


device = os.environ.get("SAM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
HF_SAM3_ID = os.environ.get(
	"SAM3_MODEL_DIR",
	"facebook/sam3",
)

prompts = [
	"Bed",
	"Toilet",
	"Sofa",
	"Chair",
	"Table",
	"Shelf",
	"Plant",
	"Bathtub",
	"Washing machine",
	"Bathroom vanity",
	"Cabinet",
	"kitchen fixtures",
]

sam_threshold = float(os.environ.get("SAM_THRESHOLD", "0.5"))
min_mask_area = int(os.environ.get("MIN_MASK_AREA", "200"))


def apply_mask_rgb(image_rgb: np.ndarray, mask01: np.ndarray, background: int = 0) -> np.ndarray:
	out = np.full_like(image_rgb, fill_value=background)
	m = mask01 > 0
	out[m] = image_rgb[m]
	return out


def crop_square_around_mask(image_rgb: np.ndarray, mask01: np.ndarray, pad: int = 0) -> np.ndarray:
	h, w = mask01.shape
	coords = np.argwhere(mask01 > 0)
	if coords.size == 0:
		return image_rgb[0:1, 0:1].copy()

	y_min, x_min = coords.min(axis=0)
	y_max, x_max = coords.max(axis=0)
	cy = int((y_min + y_max) // 2)
	cx = int((x_min + x_max) // 2)

	box_h = int(y_max - y_min + 1)
	box_w = int(x_max - x_min + 1)
	base = max(box_h, box_w)
	side = int(np.ceil(base * 1.1)) + 2 * int(pad)
	side = max(1, side)
	half = side // 2

	y1 = max(0, cy - half)
	x1 = max(0, cx - half)
	y2 = min(h, y1 + side)
	x2 = min(w, x1 + side)

	y1 = max(0, y2 - side)
	x1 = max(0, x2 - side)

	return image_rgb[y1:y2, x1:x2].copy()


def crop_bbox_around_mask(image_rgb: np.ndarray, mask01: np.ndarray) -> np.ndarray:
	coords = np.argwhere(mask01 > 0)
	if coords.size == 0:
		return image_rgb[0:1, 0:1].copy()
	y_min, x_min = coords.min(axis=0)
	y_max, x_max = coords.max(axis=0)
	return image_rgb[y_min : y_max + 1, x_min : x_max + 1].copy()


@dataclass
class MaskRecord:
	prompt: str
	idx_in_prompt: int
	mask: np.ndarray  # (H,W) uint8 0/1
	area: int


def get_masks_from_sam(processor, model, image_pil, text_prompt, threshold=0.5):
	"""Get raw instance masks before conditional convex hull completion."""

	inputs = processor(images=image_pil, text=text_prompt, return_tensors="pt").to(device)
	with torch.no_grad():
		outputs = model(**inputs)

	target_sizes = [image_pil.size[::-1]]
	results_list = processor.post_process_instance_segmentation(
		outputs,
		threshold=threshold,
		mask_threshold=threshold,
		target_sizes=target_sizes,
	)
	if not isinstance(results_list, (list, tuple)) or len(results_list) == 0:
		raise RuntimeError("post_process_instance_segmentation returned nothing")

	results = results_list[0]
	if "masks" not in results:
		raise RuntimeError("post_process_instance_segmentation result has no 'masks' key")

	masks = results["masks"]
	if isinstance(masks, torch.Tensor):
		masks_np = masks.detach().cpu().numpy()
	else:
		masks_np = np.asarray(masks)

	if masks_np.ndim == 4 and masks_np.shape[1] == 1:
		masks_np = masks_np[:, 0, :, :]
	elif masks_np.ndim == 2:
		masks_np = masks_np[np.newaxis, :, :]

	if masks_np.dtype.kind in ("f",):
		masks_bool = masks_np > threshold
	else:
		masks_bool = masks_np.astype(bool)

	masks01 = masks_bool.astype(np.uint8)

	kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
	processed: List[np.ndarray] = []
	for k in range(masks01.shape[0]):
		m = (masks01[k] > 0).astype(np.uint8) * 255
		if int(m.sum()) == 0:
			processed.append((m // 255).astype(np.uint8))
			continue

		m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel_close, iterations=1)

		num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
		if num_labels > 1:
			areas = stats[1:, cv2.CC_STAT_AREA]
			best = 1 + int(np.argmax(areas))
			m = np.where(labels == best, 255, 0).astype(np.uint8)

		processed.append((m > 0).astype(np.uint8))

	return np.stack(processed, axis=0) if processed else masks01


def mask_contains(outer01: np.ndarray, inner01: np.ndarray) -> bool:
	inner = inner01 > 0
	if not bool(inner.any()):
		return False
	outer = outer01 > 0
	return not bool(np.logical_and(inner, np.logical_not(outer)).any())


def convex_hull_fill(mask01: np.ndarray) -> np.ndarray:
	m = (mask01 > 0).astype(np.uint8) * 255
	if int(m.sum()) == 0:
		return mask01.astype(np.uint8)

	cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	hull_mask = np.zeros_like(m)
	if cnts:
		for cnt in cnts:
			hull = cv2.convexHull(cnt)
			cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)
	return (hull_mask > 0).astype(np.uint8)


def conditional_convex_hull_completion(records: List[MaskRecord]) -> None:
	n = len(records)
	if n == 0:
		return

	masks = [r.mask for r in records]
	areas = [int((m > 0).sum()) for m in masks]

	for i in range(n):
		if areas[i] == 0:
			continue

		mi = masks[i]
		has_contained_other = False
		for j in range(n):
			if i == j:
				continue
			if areas[j] == 0:
				continue
			if mask_contains(mi, masks[j]):
				has_contained_other = True
				break

		if not has_contained_other:
			new_m = convex_hull_fill(mi)
			records[i].mask = new_m
			records[i].area = int((new_m > 0).sum())


def resolve_pairwise_overlaps_by_area(records: List[MaskRecord]) -> None:
	n = len(records)
	if n == 0:
		return

	masks = [(r.mask > 0).copy() for r in records]
	init_areas = [int(m.sum()) for m in masks]

	for i in range(n):
		for j in range(i + 1, n):
			mi = masks[i]
			mj = masks[j]
			if not bool(mi.any()) or not bool(mj.any()):
				continue

			ov = np.logical_and(mi, mj)
			if not bool(ov.any()):
				continue

			ai, aj = init_areas[i], init_areas[j]
			if ai < aj:
				mj[ov] = False
			elif aj < ai:
				mi[ov] = False
			else:
				mj[ov] = False

	for i in range(n):
		records[i].mask = masks[i].astype(np.uint8)
		records[i].area = int(masks[i].sum())


def main(img_path, generated_dir):
	out_cluster_dir = generated_dir

	if os.path.exists(os.path.join(out_cluster_dir, "img_without_masks.png")):
		print(f"Target file already exists. Skipping: {out_cluster_dir}")
		return

	os.makedirs(out_cluster_dir, exist_ok=True)
	print("loading SAM3 model & processor (this may take a while)...")
	processor = Sam3Processor.from_pretrained(HF_SAM3_ID)
	model = Sam3Model.from_pretrained(HF_SAM3_ID).to(device)
	model.eval()
	print("SAM3 loaded on", device)

	orig_pil = Image.open(img_path).convert("RGB")
	orig_rgb = np.asarray(orig_pil)

	all_records: List[MaskRecord] = []
	for p in prompts:
		print(f"\n=== SAM3 segment with prompt: {p} ===")
		masks = get_masks_from_sam(processor, model, orig_pil, p, threshold=sam_threshold)
		print(f"Prompt '{p}' candidate masks: {masks.shape[0]}")
		for idx, mask in enumerate(masks):
			m = (mask > 0).astype(np.uint8)
			area = int(m.sum())
			if area < min_mask_area:
				continue
			all_records.append(MaskRecord(prompt=p, idx_in_prompt=idx, mask=m, area=area))


	# Step 1 & 2
	conditional_convex_hull_completion(all_records)
	resolve_pairwise_overlaps_by_area(all_records)

	# Step 3: final area filtering (after overlap removal)
	all_records = [
		r
		for r in all_records
		if int((r.mask > 0).sum()) >= min_mask_area
	]

	# Save (same as tmp_2.py)
	seg_dir = os.path.join(out_cluster_dir, "segmented_rgb")
	center_dir = os.path.join(out_cluster_dir, "center_rgb")
	sq_dir = os.path.join(out_cluster_dir, "square_rgb")
	mask_dir = os.path.join(out_cluster_dir, "mask")
	os.makedirs(seg_dir, exist_ok=True)
	os.makedirs(center_dir, exist_ok=True)
	os.makedirs(sq_dir, exist_ok=True)
	os.makedirs(mask_dir, exist_ok=True)

	saved = 0
	for cid, r in enumerate(all_records):
		fused = r.mask
		fused_area = int((fused > 0).sum())
		# all_records has been filtered; this is a safety guard
		if fused_area < min_mask_area:
			continue

		safe_label = "".join(
			ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(r.prompt)
		).strip("_")
		if not safe_label:
			safe_label = "unknown"

		if str(r.prompt) in ["Chair", "Table"]:
			safe_label += "_lora"

		seg_rgb = apply_mask_rgb(orig_rgb, fused, background=0)
		Image.fromarray(seg_rgb).save(os.path.join(seg_dir, f"{cid}_{safe_label}.png"))

		mask_img = (fused > 0).astype(np.uint8) * 255
		Image.fromarray(mask_img).save(os.path.join(mask_dir, f"{cid}_{safe_label}.png"))

		center_rgb = crop_bbox_around_mask(seg_rgb, fused)
		Image.fromarray(center_rgb).save(os.path.join(center_dir, f"{cid}_{safe_label}.png"))

		sq_rgb = crop_square_around_mask(orig_rgb, fused, pad=0)
		Image.fromarray(sq_rgb).save(os.path.join(sq_dir, f"{cid}_{safe_label}.png"))
		saved += 1

	# Save one extra image: original image with all final masks removed
	combined_mask = np.zeros(orig_rgb.shape[:2], dtype=bool)
	for r in all_records:
		combined_mask |= (r.mask > 0)

	img_without_masks = orig_rgb.copy()
	img_without_masks[combined_mask] = 0
	Image.fromarray(img_without_masks).save(os.path.join(out_cluster_dir, "img_without_masks.png"))

	print(f"Saved masks: {saved}")
	print("Output dir:", out_cluster_dir)


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--img_path", required=True)
	parser.add_argument("--generated_dir", required=True)
	args = parser.parse_args()
	main(args.img_path, args.generated_dir)
