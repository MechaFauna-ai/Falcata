#!/bin/bash

# [description]
#     Download the artifacts that CI built for one commit on 'master': the source
#     archive (build.yml) and the SWIG artifacts (swig.yml). These are not the
#     release files; see MAINTAINING.md for those.
#
#     Fails without downloading anything unless the newest push run of each workflow
#     on 'master' for exactly that commit succeeded and the output directory is empty.
#
# [usage]
#     ./download-artifacts.sh <COMMIT_ID>
#

set -e -u -E -o pipefail

COMMIT_ID="${1}"
OUTPUT_DIR="./release-artifacts"
REPO="MechaFauna-ai/Falcata"

if [[ ! "${COMMIT_ID}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "ERROR: '${COMMIT_ID}' is not a full 40-character commit hash" >&2
    exit 1
fi
if [[ -n "$(ls -A "${OUTPUT_DIR}" 2>/dev/null)" ]]; then
    echo "ERROR: '${OUTPUT_DIR}' is not empty; remove it first" >&2
    exit 1
fi

# prints the ID of the newest push run of workflow $1 for the commit, if it succeeded
get-run-id() {
    local run_id
    run_id="$(
        gh run list                 \
            --repo "${REPO}"        \
            --commit "${COMMIT_ID}" \
            --workflow "${1}"       \
            --branch master         \
            --event push            \
            --limit 1               \
            --json 'databaseId,status,conclusion' \
            --jq '.[] | select(.status == "completed" and .conclusion == "success") | .databaseId'
    )"
    if [[ -z "${run_id}" ]]; then
        echo "ERROR: the newest '${1}' push run for commit '${COMMIT_ID}' is missing or not successful" >&2
        return 1
    fi
    echo "${run_id}"
}

# resolve every run before downloading from any of them
core_run_id="$(get-run-id 'build.yml')"
swig_run_id="$(get-run-id 'swig.yml')"

echo "preparing to download artifacts for commit '${COMMIT_ID}' to '${OUTPUT_DIR}'"
mkdir -p "${OUTPUT_DIR}"

echo "downloading core artifacts"
gh run download --repo "${REPO}" --dir "${OUTPUT_DIR}" "${core_run_id}"
echo "done downloading core artifacts"

echo "downloading SWIG artifacts"
gh run download --repo "${REPO}" --dir "${OUTPUT_DIR}" "${swig_run_id}"
echo "done downloading SWIG artifacts"

# 'gh run download' unpackages into nested directories like {artifact-name}/{file}.
#
# This moves all files to the top level and then deletes those {artifact-name}/ directories,
# to make it easier to bulk upload all files to a release.
echo "flattening directory structure"
find "${OUTPUT_DIR}" -type f -mindepth 2 -exec mv -i '{}' "${OUTPUT_DIR}" \;
find "${OUTPUT_DIR}" -type d -mindepth 1 -exec rm -r '{}' \+

echo "downloaded artifacts:"
find "${OUTPUT_DIR}" -type f
