#!/usr/bin/env python3
"""Run the TP3 port checks with a local copy of the pinned inputs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("port-tp3-v130.py")
CHECKOUT = Path(sys.argv.pop(1))


class PortTest(unittest.TestCase):
    def run_port(self, checkout, out, *args):
        return subprocess.run([sys.executable, "-B", SCRIPT, checkout, out, *args],
                              capture_output=True, text=True, check=False)

    def test_review_inventory_and_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "review"
            result = self.run_port(CHECKOUT, out, "--materialize")
            self.assertEqual(0, result.returncode, result.stderr)
            files = json.loads((out / "report.json").read_bytes())["files"]
            self.assertEqual(48, len(files))
            self.assertEqual(11, sum(item["status"] == "resolved" for item in files.values()))
            for name, item in files.items():
                self.assertEqual(0, item["conflicts"], name)
                data = (out / "overlay" / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"])
                self.assertEqual(data, (out / "source" / name).read_bytes())
                self.assertEqual(item["conflicts"], data.count(b"<<<<<<< v130\n"))
            self.assertFalse((out / "conflicts").exists())
            manifest = json.loads((CHECKOUT / "tensorfold/variants/recipes/v130.json").read_bytes())
            self.assertTrue((out / "kit/build-fatbins/dsv41_ops.fatbin").is_file())
            self.assertTrue((out / "kit/prefill-1.3.0/auxiliary/experts_ragged.cubin").is_file())
            source = out / "source"
            actual = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
            self.assertEqual(set(manifest["source_files"]) | set(files), actual)
            ds = source / "zig/src/families/dsv41"
            self.assertIn("rank_wire = 10, snap_drop_many = 11, extent_move = 12",
                          (ds / "lanes.zig").read_text())
            usage = next(line for line in (ds / "lanes_main.zig").read_text().splitlines()
                         if line.startswith("const usage"))
            for option in ("--prompt-context", "--spill-dir", "--spill-staging-mib"):
                self.assertIn(option, usage)
            link = (ds / "link.zig").read_text()
            for operation in ("recvWithin", "recvDeadline", "sendDeadline"):
                self.assertIn(f"pub fn {operation}(", link)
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
