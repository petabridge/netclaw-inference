# DeepSeek Flash TP3 1.3.0 source port

This is a review workspace for the Flash 1214 port. The image, build recipe,
launch profile and release pipeline stay on k2a-pb2. Do not deploy the output.

Use Python 3.10+ and Git. From this repository, create a separate input checkout
and choose a fresh output directory. The script reads local files only.

```bash
repo=https://github.com/LakyFx/deepseek-v41-flash-exl3-tp3-tp4-spark.git
commit=cede58cb9607f80edc945678387d8f87ae6221db
git init ../tp3-input
git -C ../tp3-input remote add origin "$repo"
git -C ../tp3-input fetch --depth=1 --filter=blob:none origin "$commit"
git -C ../tp3-input sparse-checkout set --no-cone '/LICENSE*' '/tensorfold/variants/' \
  '/tensorfold/artifacts/tensorfold-source.tar.gz' '/tensorfold/tp3/v130/*.json' \
  '/tensorfold/tp3/v130/LICENSE*' '/tensorfold/tp3/v130/NOTICE.md' \
  '/tensorfold/tp3/v130/IMAGE-CACHE-CREDITS.txt'
git -C ../tp3-input -c core.autocrlf=false checkout --detach "$commit"
python3 -B scripts/test-port-tp3-v130.py ../tp3-input
python3 -B scripts/port-tp3-v130.py ../tp3-input ../tp3-review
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
Two reviewed resolutions preserve the independent exports in `core/root.zig`
and the 1214 prompt path in `server/prompt.zig`. The latter keeps the pb2
image key, v130 history mapping and its span tests. An input change to either
resolution requires a new review.

Of 47 targets, 20 are new, 15 have unchanged bases, three merge cleanly and
two have reviewed resolutions. Seven files still require attention.

| File under zig/src | Conflicts | Review |
| --- | ---: | --- |
| core/lane_host.zig | 5 | Reconcile the pb2 image key with v130 image_key before tests. Preserve interleave and parked restores. |
| core/prompt_cache.zig | 5 | Reconcile live retention and disk tier admission. |
| families/dsv41/lanes.zig | 14 | Check image resume, prefill boundaries and worker frames. |
| families/dsv41/model.zig | 3 | Check graph retirement, read-ahead joins and spill layout. |
| families/dsv41/link.zig | 2 | Keep bounded peer reads and partial-frame tests. |
| families/dsv41/lanes_main.zig | 1 | Check rank flags and environment handling. |
| families/dsv41/native.zig | 1 | Reconcile snapshot hooks and replay. |

Before any candidate build, resolve all files and pin a new recipe and kernel
inputs. Run the Zig CPU tests and compare 1214 token IDs, tool calls and
image responses. Check all ranks for spill agreement, resume and cancellation.
Measure cold and cached prefill, decode during long prompts and memory headroom
on the same three Sparks. No accelerator results exist for this port.

Retain upstream's root license, TensorFold and ExLlamaV3 licenses, notices,
image-cache credits and source headers with any redistributed source.
See the [upstream notice](https://github.com/LakyFx/deepseek-v41-flash-exl3-tp3-tp4-spark/blob/cede58cb9607f80edc945678387d8f87ae6221db/tensorfold/tp3/v130/NOTICE.md).
