import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox


@dataclass
class CropRegion:
    x: int
    y: int
    w: int
    h: int

    def as_dict(self) -> Dict[str, int]:
        return {"x": int(self.x), "y": int(self.y), "w": int(self.w), "h": int(self.h)}


class PairXrayComparator:
    def __init__(self) -> None:
        self.annotation_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        self.diff_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    def load_image(self, image_path: str) -> np.ndarray:
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        return image

    def find_phone_regions(self, image: np.ndarray) -> Tuple[CropRegion, CropRegion]:
        height, width = image.shape[:2]
        half = width // 2
        left_half = image[:, :half]
        right_half = image[:, half:]

        left_region = self.find_largest_subject(left_half, x_offset=0)
        right_region = self.find_largest_subject(right_half, x_offset=half)
        return left_region, right_region

    def find_largest_subject(self, image: np.ndarray, x_offset: int = 0) -> CropRegion:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 242, 255, cv2.THRESH_BINARY_INV)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        min_height = int(image.shape[0] * 0.55)
        min_width = int(image.shape[1] * 0.35)
        best_region: Optional[CropRegion] = None
        best_area = -1

        for idx in range(1, num_labels):
            x, y, w, h, area = stats[idx]
            if h < min_height or w < min_width:
                continue
            score = area
            if score > best_area:
                best_area = score
                pad = 8
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(image.shape[1], x + w + pad)
                y1 = min(image.shape[0], y + h + pad)
                best_region = CropRegion(x_offset + x0, y0, x1 - x0, y1 - y0)

        if best_region is not None:
            return best_region

        return CropRegion(x_offset, 0, image.shape[1], image.shape[0])

    def build_annotation_mask(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]

        red1 = cv2.inRange(hsv, (0, 60, 40), (15, 255, 255))
        red2 = cv2.inRange(hsv, (160, 60, 40), (179, 255, 255))
        green = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))

        colorful = cv2.bitwise_or(cv2.bitwise_or(red1, red2), green)
        colorful = cv2.bitwise_or(colorful, cv2.inRange(saturation, 70, 255))
        colorful = cv2.bitwise_and(colorful, cv2.inRange(value, 30, 255))
        colorful = cv2.morphologyEx(colorful, cv2.MORPH_DILATE, self.annotation_kernel)
        return colorful

    def normalize_gray(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        return gray

    def align_images(
        self,
        reference: np.ndarray,
        target: np.ndarray,
        reference_ignore_mask: np.ndarray,
        target_ignore_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ref_gray = self.normalize_gray(reference)
        tgt_gray = self.normalize_gray(target)

        if ref_gray.shape != tgt_gray.shape:
            tgt_gray = cv2.resize(tgt_gray, (ref_gray.shape[1], ref_gray.shape[0]))
            target = cv2.resize(target, (ref_gray.shape[1], ref_gray.shape[0]))
            target_ignore_mask = cv2.resize(
                target_ignore_mask, (ref_gray.shape[1], ref_gray.shape[0]), interpolation=cv2.INTER_NEAREST
            )

        valid_mask = cv2.bitwise_not(cv2.bitwise_or(reference_ignore_mask, target_ignore_mask))
        valid_mask[:20, :] = 0
        valid_mask[-20:, :] = 0
        valid_mask[:, :20] = 0
        valid_mask[:, -20:] = 0

        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)

        try:
            _, warp = cv2.findTransformECC(
                ref_gray,
                tgt_gray,
                warp,
                cv2.MOTION_EUCLIDEAN,
                criteria,
                inputMask=valid_mask,
                gaussFiltSize=5,
            )
        except cv2.error:
            warp = np.eye(2, 3, dtype=np.float32)

        aligned_target = cv2.warpAffine(
            target,
            warp,
            (reference.shape[1], reference.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        aligned_target_mask = cv2.warpAffine(
            target_ignore_mask,
            warp,
            (reference.shape[1], reference.shape[0]),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )

        return aligned_target, aligned_target_mask

    def build_difference_mask(
        self,
        reference: np.ndarray,
        target: np.ndarray,
        ignore_mask: np.ndarray,
    ) -> Tuple[np.ndarray, List[Dict[str, int]]]:
        ref_gray = self.normalize_gray(reference)
        tgt_gray = self.normalize_gray(target)

        ref_edges = cv2.Canny(ref_gray, 40, 120)
        tgt_edges = cv2.Canny(tgt_gray, 40, 120)
        ref_grad_x = cv2.Sobel(ref_gray, cv2.CV_32F, 1, 0, ksize=3)
        ref_grad_y = cv2.Sobel(ref_gray, cv2.CV_32F, 0, 1, ksize=3)
        tgt_grad_x = cv2.Sobel(tgt_gray, cv2.CV_32F, 1, 0, ksize=3)
        tgt_grad_y = cv2.Sobel(tgt_gray, cv2.CV_32F, 0, 1, ksize=3)
        ref_grad = cv2.magnitude(ref_grad_x, ref_grad_y)
        tgt_grad = cv2.magnitude(tgt_grad_x, tgt_grad_y)
        structure_mask = ((np.maximum(ref_grad, tgt_grad) > 18).astype(np.uint8) * 255)
        structure_mask = cv2.morphologyEx(structure_mask, cv2.MORPH_DILATE, np.ones((5, 5), np.uint8))

        intensity_diff = cv2.absdiff(ref_gray, tgt_gray)
        edge_diff = cv2.absdiff(ref_edges, tgt_edges)

        intensity_diff = cv2.bitwise_and(intensity_diff, intensity_diff, mask=cv2.bitwise_not(ignore_mask))
        edge_diff = cv2.bitwise_and(edge_diff, edge_diff, mask=cv2.bitwise_not(ignore_mask))
        intensity_diff = cv2.bitwise_and(intensity_diff, intensity_diff, mask=structure_mask)
        edge_diff = cv2.bitwise_and(edge_diff, edge_diff, mask=structure_mask)

        _, intensity_bin = cv2.threshold(intensity_diff, 28, 255, cv2.THRESH_BINARY)
        _, edge_bin = cv2.threshold(edge_diff, 50, 255, cv2.THRESH_BINARY)

        diff_mask = cv2.bitwise_or(intensity_bin, edge_bin)
        diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_CLOSE, self.diff_kernel)
        diff_mask = cv2.dilate(diff_mask, self.diff_kernel, iterations=1)
        diff_mask = cv2.bitwise_and(diff_mask, cv2.bitwise_not(ignore_mask))

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(diff_mask, connectivity=8)
        boxes: List[Dict[str, int]] = []
        min_area = max(40, int(reference.shape[0] * reference.shape[1] * 0.00008))
        border_margin = 24

        filtered = np.zeros_like(diff_mask)
        for idx in range(1, num_labels):
            x, y, w, h, area = stats[idx]
            if area < min_area:
                continue
            if w < 6 or h < 6:
                continue
            if area / float(w * h) < 0.08:
                continue
            if x <= border_margin or y <= border_margin:
                continue
            if x + w >= reference.shape[1] - border_margin or y + h >= reference.shape[0] - border_margin:
                continue

            filtered[y : y + h, x : x + w] = 255
            boxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "area": int(area)})

        boxes.sort(key=lambda item: item["area"], reverse=True)
        return filtered, boxes

    def crop(self, image: np.ndarray, region: CropRegion) -> np.ndarray:
        return image[region.y : region.y + region.h, region.x : region.x + region.w].copy()

    def visualize(
        self,
        source_image: np.ndarray,
        right_region: CropRegion,
        boxes: List[Dict[str, int]],
        ignored_mask: np.ndarray,
    ) -> np.ndarray:
        canvas = source_image.copy()
        if ignored_mask.shape[:2] != (right_region.h, right_region.w):
            ignored_mask = cv2.resize(ignored_mask, (right_region.w, right_region.h), interpolation=cv2.INTER_NEAREST)

        for box in boxes:
            x0 = right_region.x + box["x"]
            y0 = right_region.y + box["y"]
            x1 = x0 + box["w"]
            y1 = y0 + box["h"]
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 165, 255), 6)

        mask_rgb = np.zeros_like(canvas)
        mask_rgb[right_region.y : right_region.y + right_region.h, right_region.x : right_region.x + right_region.w, 2] = (
            ignored_mask
        )
        canvas = cv2.addWeighted(canvas, 1.0, mask_rgb, 0.18, 0)
        return canvas

    def compare(self, image_path: str, output_dir: str) -> Dict:
        image = self.load_image(image_path)
        left_region, right_region = self.find_phone_regions(image)

        left_crop = self.crop(image, left_region)
        right_crop = self.crop(image, right_region)

        left_mask = self.build_annotation_mask(left_crop)
        right_mask = self.build_annotation_mask(right_crop)

        aligned_right, aligned_right_mask = self.align_images(left_crop, right_crop, left_mask, right_mask)
        ignore_mask = cv2.bitwise_or(left_mask, aligned_right_mask)
        ignore_mask = cv2.dilate(ignore_mask, self.annotation_kernel, iterations=1)

        diff_mask, boxes = self.build_difference_mask(left_crop, aligned_right, ignore_mask)

        output_root = Path(output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem

        aligned_path = output_root / f"{stem}_aligned_right.png"
        diff_mask_path = output_root / f"{stem}_diff_mask.png"
        ignore_mask_path = output_root / f"{stem}_ignore_mask.png"
        visual_path = output_root / f"{stem}_visualization.png"
        result_path = output_root / f"{stem}_result.json"

        cv2.imwrite(str(aligned_path), aligned_right)
        cv2.imwrite(str(diff_mask_path), diff_mask)
        cv2.imwrite(str(ignore_mask_path), ignore_mask)
        cv2.imwrite(str(visual_path), self.visualize(image, right_region, boxes, ignore_mask))

        result = {
            "source_image": str(Path(image_path).resolve()),
            "left_region": left_region.as_dict(),
            "right_region": right_region.as_dict(),
            "difference_count": len(boxes),
            "differences": boxes,
            "outputs": {
                "aligned_right": str(aligned_path.resolve()),
                "diff_mask": str(diff_mask_path.resolve()),
                "ignore_mask": str(ignore_mask_path.resolve()),
                "visualization": str(visual_path.resolve()),
            },
        }

        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        result["outputs"]["result_json"] = str(result_path.resolve())
        return result


def choose_input_interactively() -> Tuple[Optional[str], Optional[str]]:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    choice = messagebox.askyesnocancel(
        "选择输入",
        "选择“是”以挑选单张图片，选择“否”以挑选整个文件夹，选择“取消”退出。",
        parent=root,
    )

    image_path: Optional[str] = None
    input_dir: Optional[str] = None

    if choice is True:
        image_path = filedialog.askopenfilename(
            parent=root,
            title="选择一张成对 X 光图片",
            filetypes=[
                ("Image Files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("All Files", "*.*"),
            ],
        )
        image_path = image_path or None
    elif choice is False:
        input_dir = filedialog.askdirectory(parent=root, title="选择包含图片的文件夹")
        input_dir = input_dir or None

    root.destroy()
    return image_path, input_dir


def collect_image_paths(input_dir: Path, pattern: Optional[str]) -> List[Path]:
    if pattern:
        return sorted(path for path in input_dir.glob(pattern) if path.is_file())

    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() in image_extensions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare paired X-ray images in a single sheet.")
    parser.add_argument("--image", help="Path to a combined left-reference/right-inspection image.")
    parser.add_argument("--input-dir", help="Directory of combined images for batch comparison.")
    parser.add_argument("--glob", help="Glob pattern used with --input-dir. Defaults to all common image files.")
    parser.add_argument("--output-dir", default="outputs/pair_compare", help="Directory for comparison outputs.")
    args = parser.parse_args()

    comparator = PairXrayComparator()
    image_path = args.image
    input_dir = args.input_dir

    if not image_path and not input_dir:
        image_path, input_dir = choose_input_interactively()
        if not image_path and not input_dir:
            print("No input selected.")
            return

    if image_path:
        result = comparator.compare(image_path, args.output_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if input_dir:
        input_dir_path = Path(input_dir)
        image_paths = collect_image_paths(input_dir_path, args.glob)
        if not image_paths:
            pattern_desc = args.glob if args.glob else "common image extensions"
            raise ValueError(f"No images matched {pattern_desc} in {input_dir_path}")

        summary_rows: List[Dict[str, object]] = []
        for image_path in image_paths:
            result = comparator.compare(str(image_path), args.output_dir)
            summary_rows.append(
                {
                    "image": str(image_path.resolve()),
                    "difference_count": result["difference_count"],
                    "result_json": result["outputs"]["result_json"],
                    "visualization": result["outputs"]["visualization"],
                }
            )
            print(f"[done] {image_path.name}: {result['difference_count']} differences")

        output_root = Path(args.output_dir)
        output_root.mkdir(parents=True, exist_ok=True)
        summary_path = output_root / "summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8-sig") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=["image", "difference_count", "result_json", "visualization"])
            writer.writeheader()
            writer.writerows(summary_rows)

        print(f"Batch summary saved to {summary_path.resolve()}")
        return

    print("No input selected.")
    sys.exit(1)


if __name__ == "__main__":
    main()
