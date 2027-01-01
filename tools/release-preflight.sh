#!/usr/bin/env bash
# Everything that must be true BEFORE building release artifacts, checked
# mechanically. Runs every check, names each unmet one and exits non-zero if any failed.
#
#   tools/release-preflight.sh             # check and report
#   tools/release-preflight.sh --wait      # additionally wait for in-flight CI
#   tools/release-preflight.sh --released  # re-check after the PyPI upload
#
# Release order (the script runs twice):
#   1. tools/release-preflight.sh             version must NOT be on PyPI yet
#   2. wheel (tools/build-release-wheel.sh) + sdist (build-python.sh sdist)
#   3. upload to TestPyPI and validate there
#   4. upload the identical files to PyPI
#   5. tools/release-preflight.sh --released  version MUST be on PyPI now
#   6. tag v$V and push the tag
#   7. GitHub release
# --released inverts only the PyPI version check; every other check is the
# same, so the tag goes on a commit that is still clean, synced and green.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
WAIT=0
RELEASED=0
for arg in "$@"; do
  case "$arg" in
    --wait) WAIT=1 ;;
    --released) RELEASED=1 ;;
    *) echo "usage: $0 [--wait] [--released]" >&2; exit 2 ;;
  esac
done
FAIL=0
say() { printf '  %-42s %s\n' "$1" "$2"; }
bad() { say "$1" "FAIL: $2"; FAIL=1; }

HEAD_SHA=$(git rev-parse HEAD)
echo "release preflight on $(git rev-parse --short HEAD)"

# the release branch: release/X.Y of this version, or master
BRANCH=$(git branch --show-current)
RELEASE_BRANCH="release/$(tr -d '[:space:]' < VERSION.txt | cut -d. -f1,2)"
if [ "$BRANCH" != "$RELEASE_BRANCH" ]; then
  RELEASE_BRANCH=master
fi

# 1. clean tree, on the release branch, in sync with origin
if [ -z "$(git status --porcelain)" ]; then
  say "working tree clean" ok
else
  bad "working tree clean" "uncommitted or untracked files present"
fi
if [ "$BRANCH" = "$RELEASE_BRANCH" ]; then
  say "on $RELEASE_BRANCH" ok
else
  bad "on master or release/X.Y" "on branch $BRANCH"
fi
if ! git fetch --quiet origin "+refs/heads/$RELEASE_BRANCH:refs/remotes/origin/$RELEASE_BRANCH"; then
  bad "synced with origin" "git fetch origin failed"
elif [ "$HEAD_SHA" = "$(git rev-parse "origin/$RELEASE_BRANCH")" ]; then
  say "synced with origin" ok
else
  bad "synced with origin" "HEAD != origin/$RELEASE_BRANCH"
fi

# 2. version consistency, and the target version must be new on prod PyPI
#    (or, with --released, must already be there)
V=$(tr -d '[:space:]' < VERSION.txt)
PV=$(grep -m1 '^version = ' python-package/pyproject.toml | cut -d'"' -f2)
if [ "$V" = "$PV" ]; then
  say "VERSION.txt == pyproject ($V)" ok
else
  bad "VERSION.txt == pyproject" "$V vs $PV"
fi
PYPI_HTTP=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 20 "https://pypi.org/pypi/falcata/$V/json" 2>/dev/null || echo "000")
if [ "$RELEASED" = 1 ]; then
  if [ "$PYPI_HTTP" = "200" ]; then
    say "version $V on PyPI" ok
  else
    bad "version $V on PyPI" "expected HTTP 200, got HTTP $PYPI_HTTP (upload before tagging)"
  fi
elif [ "$PYPI_HTTP" = "404" ]; then
  say "version $V unreleased on PyPI" ok
elif [ "$PYPI_HTTP" = "200" ]; then
  bad "version $V unreleased on PyPI" "already exists on prod (after upload use --released)"
else
  bad "version $V unreleased on PyPI" "PyPI lookup failed (HTTP $PYPI_HTTP)"
fi

# 3. the pinned lint over the full tree (identical to CI's lint job)
if pre-commit run --all-files >"${TMPDIR:-/tmp}/preflight-lint.log" 2>&1; then
  say "pre-commit --all-files" ok
else
  bad "pre-commit --all-files" "see ${TMPDIR:-/tmp}/preflight-lint.log"
fi

# 4. hosted CI green on this exact commit (the newest run of each workflow:
#    push runs, and for a required workflow also runs started by hand). Each
#    required name must belong to exactly one workflow on GitHub, and runs count
#    by that workflow's ID. A required workflow that is switched off
#    (disabled_manually) is named and not checked.
REQUIRED_WORKFLOWS='["Build","C++","CUDA Build","Python-package","Tests","R-package","Static Analysis","SWIG"]'
# prints {name, count, id, off} for each required name
required_workflows() {
  local all
  all=$(gh api --paginate 'repos/{owner}/{repo}/actions/workflows' \
    --jq '.workflows[] | {id, name, state}') || return 1
  echo "$all" | jq -sc --argjson req "$REQUIRED_WORKFLOWS" \
    '. as $all | $req | map(. as $n | [$all[] | select(.name == $n and .state != "deleted")]
       | {name: $n, count: length, id: .[0].id,
          off: (length == 1 and .[0].state == "disabled_manually")})'
}
ci() {
  local runs
  # --event takes one event only, so the events are picked here
  runs=$(gh run list --branch "$RELEASE_BRANCH" --commit "$HEAD_SHA" --limit 200 \
    --json event,headSha,status,conclusion,workflowName,workflowDatabaseId,createdAt \
    --jq '.') || return 1
  echo "$runs" | jq -c --argjson req "$REQ" \
    '[$req[] | .id] as $ids
     | [$req[] | select(.off) | .id] as $off
     | map(select(.workflowDatabaseId as $i
         | (.event == "push" or (.event == "workflow_dispatch" and ($ids | index($i))))
           and ($off | index($i) | not)))
     | group_by(.workflowDatabaseId) | map(sort_by(.createdAt) | last)'
}
ci_missing_req() {
  echo "$1" | jq -r --argjson req "$REQ" \
    '[.[].workflowDatabaseId] as $seen
     | [$req[] | select(.count == 1 and (.off | not))
        | select(.id as $i | $seen | index($i) | not) | .name] | join(", ")'
}
if REQ=$(required_workflows); then
  while IFS= read -r name; do
    say "workflow $name" "switched off, not checked"
  done < <(echo "$REQ" | jq -r '.[] | select(.off) | .name')
  while IFS=$'\t' read -r name count; do
    bad "workflow $name" "$count workflows of this name on GitHub, expected 1"
  done < <(echo "$REQ" | jq -r '.[] | select(.count != 1) | [.name, .count] | @tsv')
  S=$(ci 2>/dev/null || echo "GH_ERR")
else
  S="GH_ERR"
fi
if [ "$WAIT" = 1 ] && [ "$S" != "GH_ERR" ]; then
  DEADLINE=$(( $(date +%s) + 3600 ))
  while [ "$(echo "$S" | jq '[.[] | select(.status!="completed")] | length')" != "0" ] \
      || [ -n "$(ci_missing_req "$S")" ]; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then
      break
    fi
    sleep 30
    S=$(ci 2>/dev/null || echo "GH_ERR")
    [ "$S" = "GH_ERR" ] && break
  done
fi
if [ "$S" = "GH_ERR" ]; then
  bad "hosted CI on HEAD" "GitHub query failed"
else
  MISSING_REQ=$(ci_missing_req "$S")
  GREEN=$(echo "$S" | jq '[.[] | select(.conclusion=="success")] | length')
  TOTAL=$(echo "$S" | jq length)
  INCOMPLETE=$(echo "$S" | jq '[.[] | select(.status!="completed")] | length')
  if [ -z "$MISSING_REQ" ] && [ "$INCOMPLETE" = "0" ] && [ "$TOTAL" -gt 0 ] && [ "$GREEN" = "$TOTAL" ]; then
    say "hosted CI on HEAD ($GREEN/$TOTAL)" ok
  elif [ -n "$MISSING_REQ" ]; then
    bad "hosted CI on HEAD" "missing required workflows: $MISSING_REQ ($GREEN/$TOTAL green)"
    # the one required workflow with a workflow_dispatch trigger
    if [[ ", $MISSING_REQ, " == *", CUDA Build, "* ]]; then
      echo "  start the missing CUDA build: gh workflow run \"CUDA Build\" --ref $RELEASE_BRANCH"
    fi
  else
    bad "hosted CI on HEAD" "$GREEN/$TOTAL green, $INCOMPLETE in-progress (use --wait for in-flight runs)"
  fi
fi

# 5. the nightly gate suite has passed this exact commit. Only "PASSED <commit>"
#    counts; the file also says when a run is unfinished or only partly passed.
NIGHTLY=$(cat "$HOME/.cache/falcata-gates/last-status" 2>/dev/null || echo none)
if [ "$NIGHTLY" = "PASSED $(git rev-parse --short HEAD)" ]; then
  say "nightly gates on HEAD" ok
else
  bad "nightly gates on HEAD" "last-status: '${NIGHTLY%%$'\n'*}' (run the nightly gates through allot, key falcata-nightly)"
fi

if [ "$FAIL" = 0 ] && [ "$RELEASED" = 1 ]; then
  echo "PREFLIGHT GREEN (released): tag v$V on this commit, push the tag,"
  echo "then publish the GitHub release."
elif [ "$FAIL" = 0 ]; then
  echo "PREFLIGHT GREEN: build with tools/build-release-wheel.sh + build-python.sh sdist,"
  echo "validate on TestPyPI per the release policy, then upload the identical files to prod."
elif [ "$RELEASED" = 1 ]; then
  echo "PREFLIGHT FAILED: fix the items above before tagging the release."
else
  echo "PREFLIGHT FAILED: fix the items above before building release artifacts."
fi
exit "$FAIL"
