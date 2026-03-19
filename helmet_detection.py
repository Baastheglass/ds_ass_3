"""
Helmet detector training script.

Steps:
- Convert Pascal VOC annotations (helmet_dataset/annotations) to YOLO format.
- Split into train/val sets with paired images/labels.
- Train a small YOLOv8 detector (pretrained) to locate helmets vs. no-helmet.

Requirements:
- pip install ultralytics
"""

import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


DATA_ROOT = Path("helmet_dataset")
ANNOTATIONS = DATA_ROOT / "annotations"
IMAGES = DATA_ROOT / "images"
OUTPUT_ROOT = Path("helmet_yolo")
VAL_SPLIT = 0.1
SEED = 42
IMG_SIZE = 640
EPOCHS = 50
BATCH = 16
MODEL_WEIGHTS = "yolov8s.pt"  # balanced speed/accuracy

CLASS_NAMES = ["With Helmet", "Without Helmet"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def parse_voc(xml_path: Path):
	tree = ET.parse(xml_path)
	root = tree.getroot()
	filename = root.findtext("filename")
	size = root.find("size")
	width = int(size.findtext("width"))
	height = int(size.findtext("height"))
	boxes = []
	for obj in root.findall("object"):
		cls_name = obj.findtext("name")
		if cls_name not in CLASS_TO_ID:
			continue
		bbox = obj.find("bndbox")
		xmin = float(bbox.findtext("xmin"))
		ymin = float(bbox.findtext("ymin"))
		xmax = float(bbox.findtext("xmax"))
		ymax = float(bbox.findtext("ymax"))
		boxes.append((CLASS_TO_ID[cls_name], xmin, ymin, xmax, ymax))
	return filename, width, height, boxes


def voc_to_yolo(box, img_w: float, img_h: float):
	cls_id, xmin, ymin, xmax, ymax = box
	w = xmax - xmin
	h = ymax - ymin
	cx = xmin + w / 2.0
	cy = ymin + h / 2.0
	return (
		cls_id,
		cx / img_w,
		cy / img_h,
		w / img_w,
		h / img_h,
	)


def prepare_yolo_split():
	xml_files = sorted(ANNOTATIONS.glob("*.xml"))
	rng = random.Random(SEED)
	rng.shuffle(xml_files)
	n_val = max(1, int(len(xml_files) * VAL_SPLIT))
	val_set = set(xml_files[:n_val])
	train_set = set(xml_files[n_val:])

	for subset, files in [("train", train_set), ("val", val_set)]:
		(img_dir := OUTPUT_ROOT / subset / "images").mkdir(parents=True, exist_ok=True)
		(lbl_dir := OUTPUT_ROOT / subset / "labels").mkdir(parents=True, exist_ok=True)
		for xml_path in files:
			filename, w, h, boxes = parse_voc(xml_path)
			if not boxes:
				continue
			src_img = IMAGES / filename
			dst_img = img_dir / filename
			shutil.copy2(src_img, dst_img)
			labels = [voc_to_yolo(b, w, h) for b in boxes]
			label_path = lbl_dir / f"{xml_path.stem}.txt"
			with label_path.open("w", encoding="utf-8") as f:
				for cls_id, cx, cy, bw, bh in labels:
					f.write(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

	data_yaml = OUTPUT_ROOT / "helmet.yaml"
	data_yaml.write_text(
		"""
train: ./helmet_yolo/train/images
val: ./helmet_yolo/val/images
nc: 2
names: ["With Helmet", "Without Helmet"]
""".strip()
	)
	print(f"Prepared YOLO dataset at {OUTPUT_ROOT.resolve()} (train: {len(train_set)}, val: {len(val_set)})")
	return data_yaml


def train_detector(data_yaml: Path):
	try:
		from ultralytics import YOLO
	except ImportError as exc:
		raise SystemExit("pip install ultralytics") from exc

	model = YOLO(MODEL_WEIGHTS)
	model.train(
		data=str(data_yaml),
		epochs=EPOCHS,
		imgsz=IMG_SIZE,
		batch=BATCH,
		project="helmet_runs",
		name="yolov8s-helmet",
		workers=4,
	)
	metrics = model.val(data=str(data_yaml), imgsz=IMG_SIZE, batch=BATCH)
	print(metrics)


def main():
	data_yaml = prepare_yolo_split()
	train_detector(data_yaml)


if __name__ == "__main__":
	main()
