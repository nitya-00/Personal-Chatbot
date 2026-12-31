"""Synthetic-only checks for notebook OCR preprocessing and segmentation.

These tests create all images and outputs in a temporary directory. They do not
load a model, read personal inputs, inspect notebook outputs, or use a network.
"""

import ast
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "src" / "handwritten_ocr" / "scripts"


def notebook_code(name, contains):
    """Extract code source only; notebook saved outputs are not returned."""
    result = subprocess.run(
        ["jq", "-r", '.cells[] | select(.cell_type == "code") | .source | join("")', str(SCRIPTS / name)],
        check=True, capture_output=True, text=True,
    )
    source = result.stdout
    if contains not in source:
        raise AssertionError(f"Expected function not found in {name}")
    return source


def extract_function(source, name):
    tree = ast.parse(source)
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


class SyntheticNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cv2

        source = notebook_code("line_segmentation.ipynb", "def extract_ruled_page_lines")
        names = {"_group_adjacent_rows", "_body_box", "_find_rule_rows", "extract_ruled_page_lines"}
        parsed = ast.parse(source)
        functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {"np": np, "cv2": cv2, "Path": Path, "json": json}
        exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), "<synthetic segmentation>", "exec"), namespace)
        cls.segment = staticmethod(namespace["extract_ruled_page_lines"])

        ocr = notebook_code("test_trocr.ipynb", "def prepare_ocr_image")
        function = extract_function(ocr, "prepare_ocr_image")
        ocr_scope = {"Image": Image}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "<synthetic preprocessing>", "exec"), ocr_scope)
        cls.prepare = staticmethod(ocr_scope["prepare_ocr_image"])

    def test_nonoverlapping_crops_keep_context_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory(prefix="trocr-test-") as temp:
            root = Path(temp)
            page = Image.new("RGB", (3472, 4624), "white")
            draw = ImageDraw.Draw(page)
            font = ImageFont.load_default(size=72)
            expected = ["The garden has three trees.", "A small bird is singing.", "We walked beside the river."]
            for i in range(8):
                y = 650 + i * 132
                draw.line((320, y, 3040, y), fill=(145, 145, 145), width=3)
                if i < len(expected):
                    draw.text((420, y - 78), expected[i], font=font, fill="black")
            page_path = root / "synthetic.png"
            page.save(page_path)
            output = root / "crops"
            lines = self.segment(page_path, output)
            self.assertEqual(len(lines), len(expected))
            for a, b in zip(lines, lines[1:]):
                self.assertLessEqual(a["bbox"]["top"] + a["bbox"]["height"], b["bbox"]["top"])
            for item in lines:
                self.assertTrue(item["requires_review"])
                self.assertTrue((output / item["crop_file"]).is_file())
                self.assertTrue((output / item["context_file"]).is_file())
            manifest = json.loads((output / "line_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["skipped_bands"])
            self.assertTrue(all("reason" in band and "top" in band and "bottom" in band for band in manifest["skipped_bands"]))
            with self.assertRaises(FileExistsError):
                self.segment(page_path, output)

    def test_preprocessing_is_opt_in_and_rejects_empty_or_invalid_input(self):
        source = Image.new("RGB", (200, 60), "white")
        draw = ImageDraw.Draw(source)
        draw.rectangle((70, 15, 85, 45), fill="black")
        self.assertIs(self.prepare(source, "none"), source)
        cleaned = self.prepare(source, "synthetic_threshold")
        self.assertLess(cleaned.width, source.width)
        self.assertEqual(np.asarray(cleaned).min(), 0)
        with self.assertRaises(ValueError):
            self.prepare(Image.new("RGB", (50, 50), "white"), "synthetic_threshold")
        with self.assertRaises(ValueError):
            self.prepare(source, "unknown")

    def test_whitespace_trim_preserves_original_ink_pixels(self):
        source = Image.new("RGB", (500, 80), (240, 238, 235))
        draw = ImageDraw.Draw(source)
        draw.rectangle((210, 20, 230, 60), fill=(40, 35, 30))
        trimmed = self.prepare(source, "whitespace_trim")
        self.assertLess(trimmed.width, source.width)
        self.assertEqual(trimmed.height, source.height)
        pixels = np.asarray(trimmed)
        self.assertTrue(np.any(np.all(pixels == (40, 35, 30), axis=2)))
        self.assertTrue(np.any(np.all(pixels == (240, 238, 235), axis=2)))

    def test_faint_synthetic_ink_is_preserved_for_review(self):
        with tempfile.TemporaryDirectory(prefix="trocr-faint-") as temp:
            root = Path(temp)
            page = Image.new("RGB", (3472, 4624), "white")
            draw = ImageDraw.Draw(page)
            font = ImageFont.load_default(size=72)
            for i in range(8):
                y = 650 + i * 132
                draw.line((320, y, 3040, y), fill=(165, 165, 165), width=3)
                if i == 0:
                    draw.text((420, y - 78), "Faint pencil test.", font=font, fill=(130, 130, 130))
            image_path = root / "faint.png"
            page.save(image_path)
            lines = self.segment(image_path, root / "crops")
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0]["requires_review"])
            self.assertTrue(lines[0]["used_faint_ink_fallback"])

    def test_dark_rule_does_not_hide_faint_synthetic_text(self):
        with tempfile.TemporaryDirectory(prefix="trocr-rule-") as temp:
            root = Path(temp)
            page = Image.new("RGB", (3472, 4624), "white")
            draw = ImageDraw.Draw(page)
            font = ImageFont.load_default(size=72)
            for i in range(8):
                y = 650 + i * 132
                draw.line((320, y, 3040, y), fill=(80, 80, 80), width=3)
                if i == 0:
                    draw.text((420, y - 78), "Light pencil test.", font=font, fill=(130, 130, 130))
            image_path = root / "dark_rule.png"
            page.save(image_path)
            lines = self.segment(image_path, root / "crops")
            self.assertEqual(len(lines), 1)
            crop = np.asarray(Image.open(root / "crops" / lines[0]["crop_file"]).convert("L"))
            self.assertGreater(int(((crop >= 120) & (crop < 145)).sum()), 1000)
            self.assertTrue(lines[0]["requires_review"])

    def test_half_resolution_ruled_page(self):
        with tempfile.TemporaryDirectory(prefix="trocr-scaled-") as temp:
            root = Path(temp)
            page = Image.new("RGB", (1736, 2312), "white")
            draw = ImageDraw.Draw(page)
            font = ImageFont.load_default(size=36)
            for i in range(8):
                y = 325 + i * 66
                draw.line((160, y, 1520, y), fill=(120, 120, 120), width=2)
                if i < 2:
                    draw.text((210, y - 39), ["First small line.", "Second small line."][i], font=font, fill="black")
            image_path = root / "scaled.png"
            page.save(image_path)
            lines = self.segment(image_path, root / "crops")
            self.assertEqual(len(lines), 2)
            self.assertLessEqual(lines[0]["bbox"]["top"] + lines[0]["bbox"]["height"], lines[1]["bbox"]["top"])

    def test_detached_pen_mark_is_not_cut_from_line(self):
        with tempfile.TemporaryDirectory(prefix="trocr-pen-") as temp:
            root = Path(temp)
            page = Image.new("RGB", (3472, 4624), "white")
            draw = ImageDraw.Draw(page)
            for i in range(8):
                y = 650 + i * 132
                draw.line((320, y, 3040, y), fill=(160, 160, 160), width=3)
            # Synthetic handwritten-style strokes: detached dot, body and descender.
            draw.ellipse((480, 565, 488, 573), fill="black")
            draw.line([(484, 594), (479, 620), (492, 632), (510, 610), (530, 625), (538, 658)], fill="black", width=6)
            image_path = root / "pen.png"
            page.save(image_path)
            lines = self.segment(image_path, root / "crops")
            self.assertEqual(len(lines), 1)
            box = lines[0]["bbox"]
            self.assertLessEqual(box["top"], 565)
            self.assertGreater(box["top"] + box["height"], 658)

    def test_skewed_ruled_page_with_shadow_does_not_merge_lines(self):
        with tempfile.TemporaryDirectory(prefix="trocr-skew-") as temp:
            root = Path(temp)
            pixels = np.full((4624, 3472, 3), 245, dtype=np.uint8)
            pixels[:, 1800:3100] = 150
            page = Image.fromarray(pixels)
            draw = ImageDraw.Draw(page)
            font = ImageFont.load_default(size=72)
            text = ["A synthetic first line.", "Another synthetic line.", "A third synthetic line."]
            for i in range(14):
                y = 650 + i * 144
                draw.line((320, y + 15, 3040, y - 15), fill=(95, 95, 95), width=3)
                if i < len(text):
                    draw.text((450, y - 80), text[i], font=font, fill="black")
            path = root / "skewed.png"
            page.save(path)
            lines = self.segment(path, root / "crops")
            self.assertEqual(len(lines), len(text))
            self.assertTrue(all(line["bbox"]["height"] < 250 for line in lines))
            self.assertTrue(all(a["bbox"]["top"] + a["bbox"]["height"] <= b["bbox"]["top"] for a, b in zip(lines, lines[1:])))

    def test_sideways_page_can_be_oriented_before_segmentation(self):
        with tempfile.TemporaryDirectory(prefix="trocr-rotate-") as temp:
            root = Path(temp)
            page = Image.new("RGB", (1736, 2312), "white")
            draw = ImageDraw.Draw(page)
            font = ImageFont.load_default(size=36)
            for i in range(8):
                y = 325 + i * 66
                draw.line((160, y, 1520, y), fill=(120, 120, 120), width=2)
                if i < 2:
                    draw.text((210, y - 39), ["First sample line.", "Second sample line."][i], font=font, fill="black")
            original = root / "upright.png"
            sideways = root / "sideways.png"
            page.save(original)
            page.rotate(-90, expand=True).save(sideways)
            upright_lines = self.segment(original, root / "upright_crops")
            sideways_lines = self.segment(sideways, root / "rotated_crops", rotation_degrees=90)
            self.assertEqual([line["bbox"] for line in sideways_lines], [line["bbox"] for line in upright_lines])
            manifest = json.loads((root / "rotated_crops" / "line_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["rotation_degrees"], 90)
            with self.assertRaises(ValueError):
                self.segment(sideways, root / "invalid", rotation_degrees=45)


if __name__ == "__main__":
    unittest.main()
