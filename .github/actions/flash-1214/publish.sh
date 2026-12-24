#!/bin/bash
set -euo pipefail

if [[ $# != 0 || "$GITHUB_REF" != refs/heads/master || "$GITHUB_EVENT_NAME" != workflow_dispatch ||
      ! "$GITHUB_SHA" =~ ^[a-f0-9]{40}$ || "$PUBLISH_CANDIDATE" != true ]]; then
  echo "Require a manual master dispatch with candidate publication enabled." >&2
  exit 1
fi

repository=ghcr.io/petabridge/tensorfold-deepseek-v4-1-flash-1214-v130-gb10
target="$repository:sha-${GITHUB_SHA:0:12}"
source_layout="oci:$RUNNER_TEMP/flash"
expected="$(jq -er '."containerimage.digest"' "$RUNNER_TEMP/build-metadata.json")"
[[ "$expected" =~ ^sha256:[a-f0-9]{64}$ ]]
manifest_digest() {
  skopeo inspect --raw "$1" | skopeo manifest-digest /dev/stdin
}
test "$(manifest_digest "$source_layout")" = "$expected"

# Never treat an auth failure or an unavailable registry as a missing tag.
if existing="$(manifest_digest "docker://$target" 2>"$RUNNER_TEMP/lookup.err")"; then
  if [[ "$existing" != "$expected" ]]; then
    echo "Refusing to replace $target at $existing." >&2
    exit 1
  fi
elif grep -Eiq 'manifest unknown|name unknown|MANIFEST_UNKNOWN|NAME_UNKNOWN' "$RUNNER_TEMP/lookup.err"; then
  skopeo copy --all --preserve-digests "$source_layout" "docker://$target"
else
  cat "$RUNNER_TEMP/lookup.err" >&2
  exit 1
fi
test "$(manifest_digest "docker://$target")" = "$expected"
printf '### Flash 1214 qualification candidate\n\n    %s\n    %s@%s\n' \
  "$target" "$repository" "$expected" >> "$GITHUB_STEP_SUMMARY"
