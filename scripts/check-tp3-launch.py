#!/usr/bin/env python3
"""Adapt the pinned K2a launcher in an isolated image and check all three ranks offline.

Run with --install TENSORFOLD_DIR --runtime RUNTIME_ROOT in a fresh candidate layer.
Use --check TENSORFOLD_DIR --runtime RUNTIME_ROOT to repeat the read-only checks.
No weights, GPU driver, sockets or server processes are needed. The existing launcher
retains its receipt and model checks. Only an explicit loopback test configuration
can run the candidate. Never mark a smoke test as passed here.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile

VARIANT = "pb-1214-v130-p3m-pc3"
ADAPTED = "9ca730435d754da5e2c25296b13cc3de8dbfa91f26ff027fe602c61fd052183e"
BASE = "8b59eb300bae1248d94eba827ad40de213858ec13d6c0fa2ac7d4a64ccc94081"
PATCH = "3531cca6b13592f7c2b4ebe8abf23e00f39ad49acbff1c2f7f2c2855ca44edd1"
PROFILE = "e47624c8db72db54a1d6f0c8ec808c7e16af74a7480f820fc4ffe3d12e871206"
RECIPE = "60d53023f11d6ba1b8dc4f693ff3669ae08c84508db2d0de61e9d0594782ebe0"
KERNELS = {
    "cubins/404-midm-l10.cubin": "86fc60fc849de1a293c7f7e76a3140416eba54944aa72eaaaa58f485681d51f7",
    "prefill-1.3.0/aot/aot.json": "26e1d216a947901da1c69d75e8c2570b9068cf2a72fb2d85d2653414462fa8be",
    "prefill-1.3.0/auxiliary/experts_ragged.cubin": "401d66291bc838575090f568184ec76533a3aec0bbd2f50ac9ba03a84d06b033",
}

# Keep the original launcher's rank validation, checkpoint verification, profile
# selection and switchless wrapper interface. Never use the stock 1017 defaults.
HOOK = b"""    if variant == 'pb-1214-v130-p3m-pc3':
        env.update(profile['runtime_environment'])
        prefill = kit / 'prefill-1.3.0'
        env['TENSORFOLD_CUDA_KERNELS'] = str(prefill / 'aot')
        env['TF_DS_PREFILL_RAGGED_CUBIN'] = str(prefill / 'auxiliary/experts_ragged.cubin')
        if rank != 0:
            argv += ['--prompt-context', str(profile['follower_prompt_context_tokens'])]
"""


# Explicit opt-in in the rank topology, never a process-wide environment switch.
GATE = b"        if not profile['qualified_pool'] and not profile.get('serving_smoke_qualified'):\n"
QUALIFICATION = b"""        if 'qualification_only' in config:
            if (variant != 'pb-1214-v130-p3m-pc3' or config['qualification_only'] != variant
                    or benchmark or config.get('api_host') != '127.0.0.1'
                    or str(config.get('api_port')) != '18000' or str(config.get('master_port')) != '39551'):
                raise ValueError('Unsafe TP3 qualification topology')
        elif not profile['qualified_pool'] and not profile.get('serving_smoke_qualified'):
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"wrong digest for {path}")
    return data


def adapt(raw):
    marker = b"    if validate_files:\n"
    require(raw.count(marker) == 1, "launcher validation hook changed")
    require(raw.count(GATE) == 1, "launcher qualification gate changed")
    return raw.replace(marker, HOOK + marker).replace(GATE, QUALIFICATION)


def check_qualification(launcher, config, rank):
    isolated = dict(config, qualification_only=VARIANT, api_port=18000, master_port=39551)
    for override in [dict(api_host="0.0.0.0"), dict(api_port=8000), dict(master_port=29551),
                     dict(qualification_only=True), dict(qualification_only="other")]:
        try:
            launcher.command({**isolated, **override}, VARIANT, rank, validate_files=True)
        except ValueError as exc:
            if str(exc) != "Unsafe TP3 qualification topology":
                raise
        else:
            raise ValueError("unsafe topology accepted")
    # Even an explicit qualification must reach the original model checks.
    # This build-only fixture never has model data mounted.
    try:
        launcher.command(isolated, VARIANT, rank, validate_files=True)
    except FileNotFoundError as exc:
        root = Path(config["ranks"][rank]["root"])
        require(exc.args == (root / "weights/models/TF29-1214/config.json",), "unexpected missing file")
    else:
        raise ValueError("qualification accepted absent weights")
    argv, env = launcher.command(isolated, VARIANT, rank)
    require(env["TF_TP_PORT"] == "39551", "wrong qualification rendezvous port")
    if rank == 0:
        require(argv[argv.index("--host") + 1] == "127.0.0.1" and argv[argv.index("--port") + 1] == "18000",
                "wrong qualification endpoint")


def simulate(tf, root, *, verify_receipt=False, building=False):
    spec = importlib.util.spec_from_file_location("launch", tf / "launch.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    # Synthetic local-only topology. The lab coordinator supplies all real values.
    devices = [f"fake{i}" for i in range(4)]
    masks = [[0, 3, 12], [3, 0, 12], [3, 12, 0]]
    config = dict(master_address="127.0.0.1", api_host="127.0.0.1", master_port=1, api_port=2,
                  nccl_interface="lo", nccl_address_range="127.0.0.0/8", nccl_hcas=devices,
                  ranks=[dict(rank=i, root=str(root), rdma_devices=devices, gid_index=0,
                              peer_masks=mask) for i, mask in enumerate(masks)])
    for i, mask in enumerate(masks):
        if verify_receipt:
            # The pinned launcher checks BUILD.json and both executable hashes
            # before rejecting the unqualified profile, without touching weights.
            try:
                launcher.command(config, VARIANT, i, validate_files=True)
            except ValueError as exc:
                if str(exc) != "This profile has neither recorded pool nor serving smoke qualification":
                    raise
            else:
                raise ValueError("unqualified candidate unexpectedly passed the serving gate")
        if building:
            check_qualification(launcher, config, i)
        argv, env = launcher.command(config, VARIANT, i)
        binary = "tf-dsv41-lanes" if i else "tensorfold-native"
        require(argv[0] == str(root / "bin-1.3.0-pb" / binary), "wrong executable")
        require(str(root / "weights/models/TF29-1214") in argv, "wrong checkpoint")
        # launch-switchless.py applies the NIC override, reply cap and spill options.
        require(not any(x.startswith(("--max-tokens", "--spill-")) for x in argv), "wrapper conflict")
        require(not any(k.startswith(("TF_DS_SPILL_", "TF_SPILL_")) for k in env), "spill conflict")
        option = "--prompt-context" if i else "--context"
        require(argv.count(option) == 1 and argv[argv.index(option) + 1] == "401408", "workspace mismatch")
        prefill = root / "kit/prefill-1.3.0"
        expected = {
            "TF_TP_WORLD": "3", "TF_DS_POOL_TOKENS": "3000000", "TF_DS_ROUND_ROWS": "48",
            "TF_DS_STREAMS": "12", "TF129_PROFILE": "1", "TF404_VARIANT": "b",
            "TF404_POLICY_CONTROL": "0", "TF_DS_TP4_LAYOUT": "legacy", "TF_DS_NEIGHBOR_RDMA": "0",
            "TF_RDMA_PEER_MASKS": ",".join(map(str, mask)), "NCCL_IB_MERGE_NICS": "0",
            "TF_DS_RANK_CACHE": str(root / "weights/rank-cache/TF29-1214"),
            "TENSORFOLD_CUDA_KERNELS": str(prefill / "aot"),
            "TF_DS_PREFILL_RAGGED_CUBIN": str(prefill / "auxiliary/experts_ragged.cubin"),
        }
        for key, value in expected.items():
            require(env.get(key) == value, f"rank {i} wrong {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--install", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    tf = (args.install or args.check).resolve()
    root = args.runtime.resolve()
    path = tf / "launch.py"
    profile = tf / "profiles" / f"{VARIANT}.json"
    checked(tf / "variants/patch.py", PATCH)
    checked(tf / "variants/recipes/v130-pb-1214.json", RECIPE)
    for name, digest in KERNELS.items():
        checked(root / "kit" / name, digest)
    if args.install:
        raw = adapt(checked(path, BASE))
        template = checked(Path(__file__).with_name("check-tp3-launch-profile.json"), PROFILE)
        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp)
            (staging / "profiles").mkdir()
            (staging / "profiles" / profile.name).write_bytes(template)
            (staging / "launch.py").write_bytes(raw)
            simulate(staging, root)
        with profile.open("xb") as handle:
            handle.write(template)
        path.write_bytes(raw)
    checked(profile, PROFILE)
    require(checked(path, ADAPTED).count(HOOK) == 1, "candidate hook mismatch")
    sys.path.insert(0, str(tf.parent))
    simulate(tf, root, verify_receipt=True, building=bool(args.install))
    print("TP3 candidate launcher validated for all ranks. No accelerator qualification.")


if __name__ == "__main__":
    main()
