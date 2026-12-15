"""只在临时目录测试，不访问用户桌面。"""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import aki_desktop


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.desktop = self.root / "Desktop"
        self.desktop.mkdir()
        self.files = {}
        for key, name in {
            "png": "aki.png",
            "jpg100": "aki.jpg",
            "jpg499": "aki_499kb.jpg",
            "jpg1mb": "aki_1mb.jpg",
            "jpg2mb": "aki_2mb.jpg",
            "jpg5mb": "aki_5mb.jpg",
        }.items():
            path = self.root / name
            path.write_bytes(key.encode())
            self.files[key] = str(path)

    def check_delivery(self, result, stem):
        self.assertEqual(result.keys(), self.files.keys())
        for key, value in result.items():
            name = Path(self.files[key]).name.replace("aki", stem, 1)
            self.assertEqual(Path(value), self.desktop / name)
            self.assertEqual(Path(value).read_bytes(), key.encode())

    def test_requires_existing_desktop(self):
        with (
            patch.object(aki_desktop, "_windows_desktop", return_value=self.desktop),
            patch.object(Path, "home", return_value=self.root),
        ):
            self.assertEqual(aki_desktop.desktop_directory(), self.desktop)
            self.desktop.rmdir()
            with self.assertRaises(NotADirectoryError):
                aki_desktop.desktop_directory()
            self.assertFalse(self.desktop.exists())

    def test_any_collision_renumbers_the_group(self):
        self.check_delivery(aki_desktop.deliver(self.files, self.desktop), "aki")
        old = self.desktop / "aki-02_5mb.jpg"
        old.write_bytes(b"keep")
        self.check_delivery(aki_desktop.deliver(self.files, self.desktop), "aki-03")
        self.assertEqual(old.read_bytes(), b"keep")
        self.assertEqual(len(list(self.desktop.iterdir())), 13)

    def test_concurrent_collision(self):
        old = self.desktop / "aki_499kb.jpg"
        old.write_bytes(b"keep")
        with patch("aki_desktop.os.path.lexists", return_value=False):
            result = aki_desktop.deliver(self.files, self.desktop)
        self.check_delivery(result, "aki-02")
        self.assertEqual(old.read_bytes(), b"keep")
        self.assertEqual(len(list(self.desktop.iterdir())), 7)

    def test_missing_source_rolls_back(self):
        Path(self.files["jpg5mb"]).unlink()
        with self.assertRaises(FileNotFoundError):
            aki_desktop.deliver(self.files, self.desktop)
        self.assertEqual(list(self.desktop.iterdir()), [])

    def test_corruption_rolls_back_but_keeps_replacement(self):
        copy = shutil.copyfileobj
        replacement = self.root / "replacement"
        replacement.write_bytes(b"keep")
        replaced = self.desktop / "aki.png"

        def corrupt(src, dst):
            if Path(dst.name).name == "aki_1mb.jpg":
                replacement.replace(replaced)
                dst.write(b"x" * len(src.read()))
            else:
                copy(src, dst)

        with patch("aki_desktop.shutil.copyfileobj", side_effect=corrupt):
            with self.assertRaisesRegex(OSError, "校验失败"):
                aki_desktop.deliver(self.files, self.desktop)
        self.assertEqual(list(self.desktop.iterdir()), [replaced])
        self.assertEqual(replaced.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
