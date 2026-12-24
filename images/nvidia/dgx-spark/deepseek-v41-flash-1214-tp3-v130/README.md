# Flash 1214 on the TP3 1.3.0 source port

This disabled image definition packages the locally adapted TensorFold native
1.2.9 engine from the upstream TP3 1.3.0 release. The existing image definition
and production deployment are unchanged. The upstream 1017 gateway and model
profile are incompatible with this 1214 checkpoint.

## Build inputs

The [source port](../../../../docs/tp3-v130-port.md) verifies the shared source
archive and overlays. The builder reconstructs a separate `v130-pb-1214` recipe,
applies it against a fresh archive, runs the upstream Zig host suite and four
ReleaseSafe suites, and compiles ARM64 executables. The runtime installs those
executables and their own build receipt into `bin-1.3.0-pb`. Only the extra
404 B kernel comes from the native binary release archive.

The digest-pinned [K2a image](../deepseek-v41-flash-1017-tensorfold/README.md)
provides the 1214 encoder, base kernel kit, Pillow, CUDA libraries, NCCL, RDMA,
rank export tools and 10M RoPE tables. The new prefill kernels are in
`kit/prefill-1.3.0`. The launcher patch applies only to
`pb-1214-v130-p3m-pc3`. The final layer checks both receipts, all new kernels,
linked libraries and argument generation on three synthetic ranks. The old
receipt remains separate. The default command verifies the candidate and exits.

## Verification

Use a Linux checkout with LF line endings. From the repository root, run
the validation and Dockerfile checks without publishing anything.

```bash
./scripts/validate-repository.sh
docker buildx build --check --platform linux/arm64 \
  -f images/nvidia/dgx-spark/deepseek-v41-flash-1214-tp3-v130/Dockerfile .
```

The repository manifest disables CI builds and promotion. After review on
`master`, an ARM64 builder can run this local image check.

```bash
image="tp3-local:sha-$(git rev-parse --short=12 HEAD)"
docker buildx build --platform linux/arm64 --load -t "$image" \
  -f images/nvidia/dgx-spark/deepseek-v41-flash-1214-tp3-v130/Dockerfile .
docker run --rm --network none "$image"
docker run --rm --network none "$image" python3 -B /opt/ds41f/check-tp3-launch.py \
  --check /opt/ds41f/recipe/tensorfold --runtime /srv/ds41f-tensorfold
```

## Isolated GPU qualification

Use the [manual candidate workflow](../../../../docs/tp3-qualification-image.md)
from master. Keep all three ranks on one image digest. Drain the serving ranks
before starting this test. Use verified rank caches, an isolated writable spill
generation and the standard switchless wrapper. Set these four top-level keys
in a separate copy of the three-rank topology on all nodes.

```json
{
  "qualification_only": "pb-1214-v130-p3m-pc3",
  "api_host": "127.0.0.1",
  "api_port": 18000,
  "master_port": 39551
}
```

In each test container use the mounted lab wrapper and topology. Supply
`RANK` as 0, 1 or 2. Omit `--run` to inspect arguments without executing.

```bash
python3 -B /run/qualification/launch-switchless.py \
  --config /run/qualification/cluster.json \
  --variant pb-1214-v130-p3m-pc3 --rank "${RANK:?}" --run
```

Only the head's loopback interface serves the test API. The worker rendezvous
still requires connectivity between the ranks. The candidate rejects normal
serving, benchmark control, other ports and public API binds. This opt-in
retains the receipt, executable, topology, RoPE, model, template, Engram and
rank cache checks. It leaves both qualification flags false.

Compare 1214 tokenization, tool calls, image history, cancellation,
disk restore and memory headroom before measuring cached and cold prefill,
decode under concurrent long prompts, and end-to-end throughput. Refer to
the [port notes](../../../../docs/tp3-v130-port.md) for the wire and block-size
changes. No model weights or lab addresses are included.
