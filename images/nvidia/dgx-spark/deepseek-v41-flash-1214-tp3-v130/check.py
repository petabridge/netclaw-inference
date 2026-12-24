"""Validate candidate build, launcher inputs and every new kernel. No GPU required."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "dependency.lock.json").read_bytes())


def require(ok, what):
    if not ok:
        raise ValueError(f"Candidate verification failed for {what}")


def verify(path, expected):
    require(not path.is_symlink() and path.is_file(), path)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, path)
    return raw


def check(root, libraries):
    runtime = root / "srv/ds41f-tensorfold"
    docs = root / "usr/share/doc/ds41f-tp3-v130"
    binaries = runtime / "bin-1.3.0-pb"
    recipe = root / "opt/ds41f/recipe/tensorfold/variants/recipes/v130-pb-1214.json"
    verify(root / "opt/ds41f/recipe/tensorfold/launch.py", PINS["qualification_launcher_sha256"])
    spec = json.loads(verify(recipe, PINS["recipe_manifest_sha256"]))
    receipt = json.loads((binaries / "BUILD.json").read_bytes())
    expected = {
        "schema": "ds41f.native-build.v1",
        "recipe": spec["recipe"],
        "version": spec["release_version"],
        "adaptive_learning": spec["adaptive_learning"],
        "source_tree_sha256": PINS["source_tree_sha256"],
        "source_archive_sha256": PINS["source_archive_sha256"],
        "recipe_manifest_sha256": PINS["recipe_manifest_sha256"],
        "model_requests": 0,
        "gpu_qualified_on_this_build_host": False,
    }
    for field, value in expected.items():
        require(receipt[field] == value, field)
    require(set(receipt["binaries"]) == {"tf-dsv41-lanes", "tensorfold-native"}, "binary names")
    for name, record in receipt["binaries"].items():
        path = binaries / name
        raw = verify(path, record["sha256"])
        require(raw[:6] == b"\x7fELF\x02\x01" and raw[18:20] == b"\xb7\x00", f"{name} ARM64")
        if libraries:
            result = subprocess.run(["ldd", str(path)], capture_output=True, text=True, check=True)
            require("not found" not in result.stdout + result.stderr, name)
    require(len(receipt["cpu_checks"]) == 6, "CPU suite count")
    for i, check in enumerate(receipt["cpu_checks"], 1):
        require(check["step"] == i and check["exit_code"] == 0, f"build step {i}")
        verify(docs / f"build-{i}.log", check["sha256"])
    payload = json.loads(verify(docs / "PAYLOAD.json", PINS["payload_manifest_sha256"]))
    require(payload["archive_sha256"] == PINS["payload_archive_sha256"], "native payload")
    files = payload["files"]
    kernel = "404-midm-l10.cubin"
    require(files[f"kernel/{kernel}"] == PINS["midm_sha256"], "B kernel digest")
    verify(runtime / "kit/cubins" / kernel, PINS["midm_sha256"])
    kit = runtime / "kit"
    names = {name for name in files if name.startswith("prefill-1.3.0/")}
    actual = {p.relative_to(kit).as_posix() for p in (kit / "prefill-1.3.0").rglob("*") if p.is_file()}
    require(names and names == actual, "prefill inventory")
    for name in names:
        verify(kit / name, files[name])
    print(f"Verified both ARM64 binaries, build logs, B kernel and {len(names)} prefill files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="verify a staged filesystem without loading libraries")
    args = parser.parse_args()
    check(args.root or Path("/"), libraries=args.root is None)
