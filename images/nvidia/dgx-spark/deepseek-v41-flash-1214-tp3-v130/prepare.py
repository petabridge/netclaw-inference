"""Register the offline 1214 port as a local recipe for the pinned upstream builder."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(tf, stage, root):
    pins = json.loads(Path(__file__).with_name("dependency.lock.json").read_bytes())
    variants = tf / "variants"
    recipe = variants / "recipes/v130.json"
    report = json.loads((stage / "report.json").read_bytes())
    if (report["upstream"] != pins["upstream_commit"]
            or digest(recipe.read_bytes()) != pins["upstream_manifest_sha256"]
            or report["source_tree_sha256"] != pins["source_tree_sha256"]):
        raise ValueError("Source pins differ")
    spec = json.loads(recipe.read_bytes())
    for field in ("measured_as", "source_commit", "private_source_manifest_sha256", "recorded_binaries"):
        spec.pop(field, None)
    spec.update(recipe="v130-pb-1214", release_version="1.3.0-pb", recorded_binaries={},
                provenance="Petabridge 1214 source port. No inherited GPU qualification.",
                source_tree_sha256=report["source_tree_sha256"],
                petabridge={"base_recipe": "v130", "base_recipe_sha256": pins["upstream_manifest_sha256"],
                            "upstream_commit": report["upstream"]})
    for name, record in report["files"].items():
        if record["conflicts"] or not name.startswith("zig/") or ".." in Path(name).parts:
            raise ValueError(f"Unusable overlay: {name}")
        data = (stage / "overlay" / name).read_bytes()
        sha = digest(data)
        if sha != record["sha256"]:
            raise ValueError(f"Overlay digest differs: {name}")
        obj = f"objects/{sha}.zig"
        (variants / obj).write_bytes(data)
        spec["overlays"][name] = {"object": obj, "sha256": sha}
        spec["source_files"][name] = sha
    actual = digest(json.dumps(spec["source_files"], sort_keys=True, separators=(",", ":")).encode())
    if actual != pins["source_tree_sha256"]:
        raise ValueError("Reconstructed source tree differs")
    raw = (json.dumps(spec, sort_keys=True, indent=2) + "\n").encode()
    if digest(raw) != pins["recipe_manifest_sha256"]:
        raise ValueError("Unexpected candidate manifest " + digest(raw))
    with (variants / "recipes/v130-pb-1214.json").open("xb") as handle:
        handle.write(raw)
    # Only the auxiliary B kernel comes from the release tarball.
    release = tf / "tp3/v130"
    archive = release / "native-linux-arm64.tar.gz"
    if digest(archive.read_bytes()) != pins["payload_archive_sha256"]:
        raise ValueError("Native release archive differs")
    member = "kernel/404-midm-l10.cubin"
    with tarfile.open(archive) as stream:
        candidates = [m for m in stream if m.name == member]
        if len(candidates) != 1 or not candidates[0].isfile():
            raise ValueError(f"Expected a single regular file for {member}")
        binary = stream.extractfile(candidates[0]).read()
    if digest(binary) != pins["midm_sha256"]:
        raise ValueError("B kernel differs")
    # Upstream applies the registered objects to a fresh copy of the common base.
    root.mkdir()
    (root / "404-midm-l10.cubin").write_bytes(binary)
    (root / "kit").symlink_to((stage / "kit").resolve(), target_is_directory=True)


if __name__ == "__main__":
    prepare(*(Path(v) for v in sys.argv[1:]))
