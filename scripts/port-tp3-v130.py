#!/usr/bin/env python3
"""Stage a source-only three-way port. No upstream code or binaries are executed."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

IMAGE = Path(__file__).resolve().parents[1] / "images/nvidia/dgx-spark/deepseek-v41-flash-1017-tensorfold"
sys.path.insert(0, str(IMAGE / "pb1"))
import make_recipe as pb  # noqa: E402

COMMIT = "cede58cb9607f80edc945678387d8f87ae6221db"
V130 = "c1e8200c58fe8095e2aac799a8dd95ac58f5e1609cf9072c7197a67e9c95f354"
PROFILE = "b50c908de4fd956f3e9688cf990d3016997270d15fc8fff583fcf29cb758c619"
PAYLOAD = "a43d14f134b21854ed18e1f5c2ab46c44fe156fa3660003669c5880b0a036413"


def checked(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected SHA-256 for {name}")
    return data


def manifest(path, expected):
    return json.loads(checked(path.read_bytes(), expected, path))


def upstream(tf):
    variants = tf / "variants"
    old = manifest(variants / "recipes/k2a.json", pb.K2A_JSON_SHA256)
    new = manifest(variants / "recipes/v130.json", V130)
    release = tf / "tp3/v130"
    profile = manifest(release / "profile.json", PROFILE)
    payload = manifest(release / "PAYLOAD.json", PAYLOAD)
    if payload["source_tree_sha256"] != pb.tree_digest(new["source_files"]):
        raise ValueError("v130 native source differs from its payload manifest")
    if old["base_archive_sha256"] != new["base_archive_sha256"]:
        raise ValueError("recipes no longer share a source archive")
    archive = tf / "artifacts/tensorfold-source.tar.gz"
    checked(archive.read_bytes(), new["base_archive_sha256"], archive)
    print(f"TP3 {profile['version']} native {payload['native_version']} "
          f"{profile['arm']} prefill={profile['prefill_chunk_tokens']} pool={profile['pool_tokens']}")
    return variants, archive, old, new


def source(variants, archive, spec, name):
    if name in spec["overlays"]:
        data = (variants / spec["overlays"][name]["object"]).read_bytes()
    else:
        member = archive.getmember(name)
        if not member.isfile():
            raise ValueError(f"not a regular file: {name}")
        data = archive.extractfile(member).read()
    return checked(data, spec["source_files"][name], name)


def merge(current, base, downstream):
    with tempfile.TemporaryDirectory() as tmp:
        paths = [Path(tmp) / key for key in ("v130", "k2a", "pb2")]
        for path, data in zip(paths, (current, base, downstream)):
            path.write_bytes(data)
        result = subprocess.run(
            ["git", "merge-file", "-p", "-L", "v130", "-L", "k2a", "-L", "pb2", *paths],
            cwd=tmp, stdout=subprocess.PIPE, check=False)
        if not 0 <= result.returncode <= 127:
            result.check_returncode()
        return result.stdout, result.returncode


def resolve_prompt(current, downstream):
    # Guard both complete inputs and the exact source reviewed for the 1214 port.
    checked(current, "5f4fdfccbdecfe93d05367c7b43662a386e939b741f9859cfadd419ea376e3e1", "v130 prompt.zig")
    checked(downstream, "9ba9beda814cc7f58f7a88eb2fb2db8e7300c0cac28d6b747c0df3eb2d8ea2ba", "pb2 prompt.zig")
    v = current.splitlines(keepends=True)
    p = downstream.splitlines(keepends=True)
    lines = [
        *p[:67],        # 1214 render options and history
        *v[62:64],      # expand positions after image preparation
        *p[68:84],      # image cache opt-out and pictureId
        *v[69:109],     # expandedLen, its tests and the spans signature
        *p[92:94],      # key and placement buffers
        *v[110:113],    # no second history-length calculation
        *p[99:117],     # key per text token or image payload position
        b"    return .{ .ids = out.items, .images = placed.items, .key = key.items };\n",
        *v[127:],
    ]
    return checked(b"".join(lines), "667f240994d5bcb51260548dc4b038f1df61c371b285b2edcb2cb4c321dbb6e7",
                   "resolved prompt.zig")


def resolve_root(data):
    # v130 and pb2 export independent modules at the same insertion point.
    checked(data, "ed15f3db104ec4ec4f078a164c082209ebf56675943d7b9376d8732434ac39ef", "core/root.zig merge")
    return b"".join(line for line in data.splitlines(keepends=True)
                    if line not in (b"<<<<<<< v130\n", b"=======\n", b">>>>>>> pb2\n"))


def port(tf, out):
    variants, archive, old, new = upstream(tf)
    directory = IMAGE / "pb1/overlay"
    names = {p.relative_to(directory).as_posix() for p in directory.rglob("*.zig")}
    if names != set(pb.OVERLAYS).union(pb.NEW_FILES):
        raise ValueError("overlay inventory differs from make_recipe.py")
    for protected in (tf.parent.resolve(), IMAGE.resolve()):
        if out.resolve().is_relative_to(protected):
            raise ValueError(f"output must be outside {protected}")
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    with tarfile.open(archive) as stream:
        for name in sorted(names):
            data = (directory / name).read_bytes()
            conflicts = 0
            if name in pb.NEW_FILES:
                if name in old["source_files"] or name in new["source_files"]:
                    raise ValueError(f"new file collides with upstream: {name}")
                status = "added"
            else:
                base = source(variants, stream, old, name)
                checked(base, pb.OVERLAYS[name], name)
                current = source(variants, stream, new, name)
                status = "unchanged-base"
                if name == "zig/src/server/prompt.zig":
                    data = resolve_prompt(current, data)
                    status = "resolved"
                elif current != base:
                    data, conflicts = merge(current, base, data)
                    status = "conflict" if conflicts else "merged"
                    if conflicts and name == "zig/src/core/root.zig":
                        data = resolve_root(data)
                        conflicts, status = 0, "resolved"
            folder = "conflicts" if conflicts else "overlay"
            dest = out / folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            report[name] = dict(status=status, conflicts=conflicts, sha256=pb.digest(data))
            print(f"{status:14} {conflicts:2} {name}")
    blocked = sum(bool(r["conflicts"]) for r in report.values())
    (out / "report.json").write_text(json.dumps(dict(upstream=COMMIT, files=report), indent=2) + "\n")
    print(f"{blocked} of {len(report)} files require conflict resolution. No build or qualification.")
    return 2 if blocked else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help=f"LakyFx TP3 checkout at {COMMIT}")
    parser.add_argument("output", type=Path, help="new directory outside the checkout")
    args = parser.parse_args()
    try:
        sys.exit(port(args.checkout / "tensorfold", args.output))
    except (OSError, KeyError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.exit(f"port failed: {exc}")
