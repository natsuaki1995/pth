"""Offline CPU regression tests. Run with python -B -m unittest discover -s tests."""

import json
import subprocess
import sys
import unittest
from io import BytesIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, JpegImagePlugin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import aki_mode as aki  # noqa: E402
from aki_common import SRGB_ICC_BYTES  # noqa: E402
from detail_filter import smooth_detail  # noqa: E402


class AkiTests(unittest.TestCase):
    def test_legacy_and_new_invocations_stay_separate(self):
        self.assertTrue(aki.legacy_cli(["in", "--full", "out"]))
        self.assertTrue(aki.legacy_cli(["in", "-1", "0", "20", "30", "out", "4,8,9,13"]))
        self.assertFalse(aki.legacy_cli(["in", "out", "--crop", "0", "0", "20", "30"]))
        self.assertFalse(aki.legacy_cli(["in", "out", "--desktop"]))
        self.assertFalse(aki.legacy_cli(["in", "--full", "out", "--mode", "direct"]))

    def test_tile_weights_cover_odd_widths(self):
        for length in (1, 127, 128, 129, 257, 971, 3001):
            total = np.zeros(4 * length, dtype=np.float32)
            for start, end, lo, hi, weights in aki.segments(length, 128):
                self.assertTrue(0 <= start <= lo < hi <= end <= length)
                self.assertEqual(start % 2, 0)
                total[4 * lo : 4 * hi] += weights
            np.testing.assert_allclose(total, 1, atol=1e-6)

    def test_eye_protection_spans_strip_boundary_without_highlights(self):
        rng = np.random.default_rng(23)
        src = rng.uniform(0.2, 0.32, size=(258, 96, 3)).astype(np.float32)
        plain, _ = smooth_detail(src, [])
        protected, info = smooth_detail(src, [(21, 108, 72, 148)])
        self.assertEqual(info["eye_hits"], [0])
        self.assertEqual(info["eye_boxes_protected"], 1)
        for rows in (slice(108, 128), slice(128, 148)):
            roi = np.s_[rows, 21:72]
            error = np.abs(protected[roi] - src[roi]).mean()
            self.assertLess(error, np.abs(plain[roi] - src[roi]).mean())
        np.testing.assert_array_equal(protected[:40], plain[:40])

    def test_glints_require_evidence_in_both_images(self):
        original = np.full((15, 15, 3), 40, dtype=np.uint8)
        original[6, 8] = 254
        eye = [(0, 0, 60, 60)]
        enlarged = np.full((60, 60, 3), 40 / 255, dtype=np.float32)
        self.assertEqual(aki.glints(enlarged, Image.fromarray(original), eye), [])
        enlarged[25, 33] = 225 / 255
        self.assertEqual(aki.glints(enlarged, Image.new("RGB", (15, 15)), eye), [])
        changes = aki.glints(enlarged, Image.fromarray(original), eye)
        self.assertEqual([p["crop_xy"] for p in changes], [[8, 6]])
        self.assertGreater(changes[0]["after"], changes[0]["before"])
        self.assertLessEqual(changes[0]["after"], changes[0]["source"])

    def test_routes(self):
        for size, mode, model, branch, output in [
            ((125, 200), "auto", "n0", "4x", (500, 800)),
            ((1000, 500), "auto", "n0", "4x", (4000, 2000)),
            ((500, 1001), "auto", "n0", "supersample", (1998, 4000)),
            ((2999, 1), "auto", "n0", "supersample", (4000, 1)),
            ((3000, 1500), "auto", "n0", "direct", (4000, 2000)),
            ((5000, 2500), "restore", "n0", "supersample", (4000, 2000)),
            ((3000, 1500), "auto", "n-1", "supersample", (4000, 2000)),
        ]:
            with self.subTest(size=size, mode=mode, model=model):
                self.assertEqual(aki.route(size, mode, model), (branch, output))

    def test_coordinates(self):
        size, crop = (460, 320), (70, 30, 260, 260)
        self.assertEqual(aki.geometry(size, None, [], []), ((0, 0, *size), []))
        eye, scaled = (113, 91, 151, 118), (172, 244, 324, 352)
        self.assertEqual(aki.geometry(size, crop, [eye], []), (crop, [scaled]))
        self.assertEqual(aki.geometry(size, crop, [], [scaled]), (crop, [scaled]))
        for box, eyes, eyes4 in [
            ((0, 0, 461, 320), [], []),
            ((5, 5, 0, 1), [], []),
            (crop, [(69, 91, 151, 118)], []),
            (crop, [], [(0, 0, 1041, 1040)]),
        ]:
            with self.subTest(box=box, eyes=eyes, eyes4=eyes4), self.assertRaises(ValueError):
                aki.geometry(size, box, eyes, eyes4)

    def test_capped_eye_projection(self):
        image = Image.new("RGB", (3200, 80))
        result, info = aki.process(
            image, (0, 0, 3200, 80), [(64, 32, 256, 128)], "auto", "n0", ROOT
        )
        self.assertEqual(result.size, (4000, 100))
        self.assertEqual(info["eyes_output"], [[20, 10, 80, 40]])

    def check_exports(self, out):
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        with Image.open(out / "aki.png") as png:
            png.load()
            self.assertEqual((png.format, png.mode), ("PNG", "RGB"))
            icc, size = png.info["icc_profile"], png.size
            self.assertTrue(icc)
        self.assertEqual(Path(report["files"]["png"]).name, "aki.png")
        full = (out / "aki.jpg").read_bytes()
        for key, name, limit in [
            ("jpg100", "aki.jpg", None),
            ("jpg499", "aki_499kb.jpg", 499_000),
            ("jpg1mb", "aki_1mb.jpg", 1_000_000),
            ("jpg2mb", "aki_2mb.jpg", 2_000_000),
            ("jpg5mb", "aki_5mb.jpg", 5_000_000),
        ]:
            with self.subTest(name=name):
                self.assertEqual(Path(report["files"][key]).name, name)
                data = (out / name).read_bytes()
                with Image.open(out / name) as jpg:
                    jpg.load()
                    self.assertEqual(jpg.format, "JPEG")
                    self.assertEqual(jpg.info["icc_profile"], icc)
                    self.assertEqual(JpegImagePlugin.get_sampling(jpg), 0)
                    quality = 100 if limit is None else report[key]["quality"]
                    self.assertTrue(90 <= quality <= 100)
                    ref = BytesIO()
                    Image.new("RGB", (8, 8)).save(ref, "JPEG", quality=quality, subsampling=0)
                    with Image.open(ref) as probe:
                        self.assertEqual(jpg.quantization, probe.quantization)
                    if limit is None:
                        self.assertEqual(jpg.size, size)
                        continue
                    meta = report[key]
                    self.assertEqual((meta["size"], meta["bytes"]), (list(jpg.size), len(data)))
                    self.assertLessEqual(len(data), limit)
                    edge = max(jpg.size)
                    self.assertLessEqual(edge, max(size))
                    self.assertEqual(
                        jpg.size, tuple(max(1, round(n * edge / max(size))) for n in size)
                    )
                    if len(full) <= limit:
                        self.assertEqual(meta["quality"], 100)
                        self.assertTrue(data == full, "Q100 fits and must be preserved")
        return report

    def test_direct_cli_exif_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "input.png", Path(tmp) / "new output"
            image = Image.new("RGB", (64, 40), "navy")
            image.paste("gold", (9, 18, 25, 30))
            exif = Image.Exif()
            exif[274] = 6  # Rotate 90 degrees clockwise before interpreting coordinates.
            image.save(src, exif=exif)
            args = [
                sys.executable,
                "-B",
                str(ROOT / "aki_mode.py"),
                str(src),
                str(out),
                "--mode",
                "direct",
                "--crop",
                "4",
                "7",
                "28",
                "46",
                "--eye",
                "6",
                "8",
                "32",
                "53",
            ]
            result = subprocess.run(args, cwd=tmp, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = self.check_exports(out)
            self.assertEqual(report["route"], "direct")
            self.assertEqual(report["actual_box"], [4, 7, 28, 46])
            self.assertEqual(report["eyes_output"], [[8, 4, 112, 184]])
            expected = image.transpose(Image.Transpose.ROTATE_270).crop((4, 7, 32, 53))
            with Image.open(out / "aki.png") as png:
                self.assertEqual(png.size, (112, 184))
                expected = expected.resize(png.size, Image.Resampling.LANCZOS)
                self.assertEqual(png.tobytes(), expected.tobytes())
            (out / "aki.jpg").write_bytes(b"do not replace")
            retry = subprocess.run(args, cwd=tmp, capture_output=True, timeout=30)
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual((out / "aki.jpg").read_bytes(), b"do not replace")

    def test_compression_limits(self):
        # A tiny flat image only exercises Q100 copies. Force the smaller budgets to bind.
        pixels = Random(7).randbytes(800 * 512 * 3)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "limited"
            aki.publish(Image.frombytes("RGB", (800, 512), pixels), out, {}, SRGB_ICC_BYTES)
            self.assertGreater((out / "aki.jpg").stat().st_size, 1_000_000)
            self.check_exports(out)


if __name__ == "__main__":
    unittest.main()
