#!/usr/bin/env python3
"""Run the TP3 port checks with a local copy of the pinned inputs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("port-tp3-v130.py")
CHECKOUT = Path(sys.argv.pop(1))


class PortTest(unittest.TestCase):
    def run_port(self, checkout, out):
        return subprocess.run([sys.executable, "-B", SCRIPT, checkout, out],
                              capture_output=True, text=True, check=False)

    def test_review_inventory_and_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "review"
            result = self.run_port(CHECKOUT, out)
            self.assertEqual(2, result.returncode, result.stderr)
            files = json.loads((out / "report.json").read_bytes())["files"]
            self.assertEqual(47, len(files))
            self.assertEqual(7, sum(item["status"] == "conflict" for item in files.values()))
            for name, item in files.items():
                folder = "conflicts" if item["conflicts"] else "overlay"
                data = (out / folder / name).read_bytes()
                self.assertEqual(item["conflicts"], data.count(b"<<<<<<< v130\n"))
            root = (out / "overlay/zig/src/core/root.zig").read_text()
            self.assertIn("pub const checkpoint_plan =", root)
            self.assertIn("pub const spill =", root)
            self.assertIn("_ = spill;", root)
            prompt = (out / "overlay/zig/src/server/prompt.zig").read_text()
            self.assertIn("const prompt = try renderChat(", prompt)
            self.assertIn("test \"expandedLen maps placeholder positions", prompt)
            self.assertIn(".key = key.items", prompt)
            self.assertIn("TF_DS_IMAGE_CACHE", prompt)
            self.assertNotIn(">>>>>>> pb2", prompt)
            self.assertEqual(1, self.run_port(CHECKOUT, out).returncode)

    def test_wrong_input_stops_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake"
            recipes = fake / "tensorfold/variants/recipes"
            recipes.mkdir(parents=True)
            (recipes / "k2a.json").write_text("{}")
            out = Path(tmp) / "out"
            result = self.run_port(fake, out)
            self.assertEqual(1, result.returncode)
            self.assertIn("unexpected SHA-256", result.stderr)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
