# DeepSeek Flash TP3 1.3.0 source port

The [disabled candidate image](../images/nvidia/dgx-spark/deepseek-v41-flash-1214-tp3-v130/README.md)
uses this port with a separate recipe and 1214 launch profile. The active
image and release pipeline stay on k2a-pb2. Do not deploy the review output.

Use Python 3.10+ and Git. From this repository, create a separate input checkout
and choose a fresh output directory. The script reads local files only.

```bash
repo=https://github.com/LakyFx/deepseek-v41-flash-exl3-tp3-tp4-spark.git
commit=cede58cb9607f80edc945678387d8f87ae6221db
git init ../tp3-input
git -C ../tp3-input remote add origin "$repo"
git -C ../tp3-input fetch --depth=1 --filter=blob:none origin "$commit"
git -C ../tp3-input sparse-checkout set --no-cone '/LICENSE*' '/tensorfold/variants/' \
  '/tensorfold/artifacts/kernel-files.json' '/tensorfold/artifacts/tensorfold-kernels.tar.gz' \
  '/tensorfold/prefill-128/MANIFEST.json' '/tensorfold/prefill-128/payload.tar.gz' \
  '/tensorfold/artifacts/tensorfold-source.tar.gz' '/tensorfold/tp3/v130/*.json' \
  '/tensorfold/tp3/v130/LICENSE*' '/tensorfold/tp3/v130/NOTICE.md' \
  '/tensorfold/tp3/v130/IMAGE-CACHE-CREDITS.txt'
git -C ../tp3-input -c core.autocrlf=false checkout --detach "$commit"
python3 -B scripts/test-port-tp3-v130.py ../tp3-input
python3 -B scripts/port-tp3-v130.py ../tp3-input ../tp3-review --materialize
```

Exit 2 means unresolved source conflicts. Exit 1 means a failed check or input
error. Discard incomplete output after any input error. For a complete run,
`report.json` lists every pb2 file, its result digest and conflict count.
Review `overlay/` and `conflicts/` separately. Even a clean merge can change
a caller's assumptions. The tool never writes a production recipe.

## What changed

Upstream's TP3 release packages native 1.2.9 with gateway 1.3.0. Its profile
selects TF351-1017, 7M KV tokens and 4,096-token logical prefill chunks.
The native binary bundle targets a different checkpoint. Keep the local
TF29-1214 weights, tokenizer, vision routing bias and 3M pool for comparisons.

Both recipes share the frozen source archive and the original k2a manifest.
The tool pins both recipe manifests, the profile and the native payload
manifest. It verifies the source archive and each source file it reads.
It uses Git to merge v130 and our pb2 edits against their common k2a file.
The complete output contains 48 overlays, including an upstream image fixture.
The port checks the SHA-256 of the combined source manifest before staging
the kernel kit. The kit and prefill archives have separate digest and member
checks. Omit `--materialize` to skip the source and kernel trees.

## Decisions for 1214

- Keep the 1214 prompt renderer, expanded image history and caller-owned
  image keys. Missing keys bypass reuse. Preserve salted request isolation,
  parked restores and reservation accounting for in-flight reads.
- Retain checkpoint planning and the spill tier. Logical checkpoint cuts
  use 4,096 tokens. Each physical block covers 2,048 tokens, so a checkpoint
  may begin halfway through a logical chunk. Replay clipping is required.
  An explicit TF_DS_REPLAY_FLOOR setting other than 1 fails startup.
- Keep rank_wire at 10 and use 11 for snap_drop_many and 12 for extent_move.
  All ranks must change together. Disable pressure relocation for spill-backed
  placement so it cannot bypass generation checks.
- Keep startup deadline frames and spill reply deadlines distinct. The
  follower parser accepts both prompt context and disk spill options.

## Local qualification

Run under Linux with Zig 0.17.0. These commands build local executables only.

```bash
cd ../tp3-review/source
zig build test -j3 --summary all
zig test zig/src/core/lanes/adaptive.zig -O ReleaseSafe
zig test zig/src/core/lanes/refresh_budget.zig -O ReleaseSafe
zig test zig/src/families/dsv41/sampling.zig -O ReleaseSafe -lc
zig test zig/src/families/dsv41/penalty_pool.zig -O ReleaseSafe -lc
zig build native dsv41-tools -j3 -Dtarget=aarch64-linux-gnu \
  -Dfatbins="$PWD/../kit/build-fatbins" --prefix "$PWD/../cross" --summary all
# Provide projection shapes from a matching rank index for the optional audit.
zig build tp3-cuda-check tp3-aot-check -Daudit-cubins="$PWD/../kit/cubins" \
  -Daot-manifest="$PWD/../kit/prefill-1.3.0/aot/aot.json" \
  -Dprojection-shapes="$PWD/../shape.json" --summary all
```

On the reviewed source, 667 host tests passed and one skipped. The four
ReleaseSafe suites passed all 41 tests. The ARM64 server, rank checker and
lanes executable compiled. The initial run found a packing mismatch and
a loopback bind failure in rank_wire. The rerun after the packing fix passed.
The random-port test may still encounter a busy port.

For the audit, group dense rank-0 EXL3 strips (keys ending in `|tr`, excluding
`.experts.`) by the pair `k = shape[0] * 16` and `n = shape[1] * 16`.
Write `{"projections":[{"k":512,"n":128,"k2":[16]}]}` with all pairs and
their distinct `shape[2] / 8` values. The 1214 rank-0 audit covered 12 shapes,
96 expert calls and 132 dense calls, with 732 mock CUDA launches.

## Remaining release work

After review on master, build the candidate on ARM64 and verify the complete
image. Preserve the current image for rollback. Compare 1214 token IDs,
tool calls and image
responses. Check all ranks for spill agreement, resume and cancellation.
Measure cold and cached prefill, decode during long prompts and memory headroom
on the same three Sparks. No accelerator results exist for this port.

Retain upstream's root license, TensorFold and ExLlamaV3 licenses, notices,
image-cache credits and source headers with any redistributed source.
See the [upstream notice](https://github.com/LakyFx/deepseek-v41-flash-exl3-tp3-tp4-spark/blob/cede58cb9607f80edc945678387d8f87ae6221db/tensorfold/tp3/v130/NOTICE.md).
