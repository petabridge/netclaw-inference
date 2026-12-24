#!/bin/bash
set -euo pipefail
if [[ $# != 0 ]]; then echo "Usage: $0" >&2; exit 2; fi
export RUNNER_TEMP GITHUB_STEP_SUMMARY
RUNNER_TEMP="$(mktemp -d)"
trap 'rm -rf "$RUNNER_TEMP"' EXIT
GITHUB_STEP_SUMMARY="$RUNNER_TEMP/summary"
export GITHUB_REF=refs/heads/master GITHUB_EVENT_NAME=workflow_dispatch PUBLISH_CANDIDATE=true
export GITHUB_SHA=1234567890abcdef1234567890abcdef12345678
export TEST_TARGET=docker://ghcr.io/petabridge/tensorfold-deepseek-v4-1-flash-1214-v130-gb10:sha-1234567890ab
expected="sha256:$(printf checked | sha256sum | cut -d' ' -f1)"
jq -n --arg digest "$expected" '{"containerimage.digest":$digest}' > "$RUNNER_TEMP/build-metadata.json"
skopeo() {
  case "$*" in
    "manifest-digest /dev/stdin") sha256sum | awk '{print "sha256:"$1}' ;;
    "inspect --raw oci:$RUNNER_TEMP/flash") printf checked ;;
    "inspect --raw $TEST_TARGET")
      if [[ -e "$RUNNER_TEMP/copied" ]]; then printf '%s' "$RESULT"; return; fi
      case "$MODE" in
        absent) echo 'manifest unknown' >&2; return 1 ;;
        denied) echo 'unauthorized' >&2; return 1 ;;
        *) printf '%s' "$MODE" ;;
      esac ;;
    "copy --all --preserve-digests oci:$RUNNER_TEMP/flash $TEST_TARGET") touch "$RUNNER_TEMP/copied" ;;
    *) echo "Unexpected call $*" >&2; return 1 ;;
  esac
}
export -f skopeo
export MODE=absent RESULT=checked
publish=(bash .github/actions/flash-1214/publish.sh)
reject() {
  if env "$@" "${publish[@]}"; then echo "Unexpected success $*" >&2; exit 1; fi
  test ! -e "$GITHUB_STEP_SUMMARY"
}
reject GITHUB_REF=refs/heads/feature
reject GITHUB_EVENT_NAME=pull_request
reject PUBLISH_CANDIDATE=false
reject MODE=existing
reject MODE=denied
test ! -e "$RUNNER_TEMP/copied"
reject RESULT=wrong
test -e "$RUNNER_TEMP/copied"
rm "$RUNNER_TEMP/copied"
MODE=checked "${publish[@]}"
test ! -e "$RUNNER_TEMP/copied"
"${publish[@]}"
test -e "$RUNNER_TEMP/copied"
grep -Fq "@$expected" "$GITHUB_STEP_SUMMARY"
echo "Candidate publication guard tests passed."
