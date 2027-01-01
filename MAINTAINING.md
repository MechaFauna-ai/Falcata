# maintaining

This document is for Falcata maintainers.

## Managing Dependencies

### Locked Environments with `pixi`

This project uses `pixi` for tasks and CI jobs that run with a locked set of dependencies.

In general, updating these environments looks like:

1. manually modify `pixi.toml`
2. run `pixi install`

And running inside one looks like:

```shell
# interactive shell
pixi shell -e py310

# run a task
pixi run -e py310 python -c "import pandas; print(pandas.__version__)"
```

See https://pixi.prefix.dev/latest/ for more details.


## Releasing

A release is cut from `master`, or from a branch `release/X.Y` if `master` has changes that the release should not
contain. CI and the preflight accept both; for a release branch, read `release/X.Y` wherever these steps say `master`.

### Step 1: Put up a Release PR

Create a pull request into `master` which prepares the source code for release.

Copy the description and checklist from the previous release PR.

Add a section for the new version at the top of `CHANGELOG.md`: a few lines
summarizing the release, and a link to its GitHub release at the bottom of the
file.

This should usually also include a checklist of other issues and PRs that should be completed for the release,
and the PR should be used to discuss what makes it into the release.

### Step 2: Merge the Release PR

Once the PR is approved, merge it.

Do not merge any other PRs into `master` until the rest of the release is complete.

### Step 3: Wait for CI on the Release Commit

Wait for all CI runs triggered by the merge to `master` to complete successfully.

These runs test the commit. They do not build the release files: the `Python-package`, `R-package`
and `Release Drafter` workflows are switched off in the repository settings.

### Step 4: Run the Preflight

On a clean checkout of the release commit, on `master`:

```shell
./tools/release-preflight.sh
```

It requires a successful run for the release commit of each workflow it lists as required (if the
commit got no `CUDA Build`, start one with `gh workflow run "CUDA Build" --ref master`), and
exactly one workflow of each such name on GitHub. One that is switched off there is named as
"switched off, not checked" and does not fail the check.
It also requires `~/.cache/falcata-gates/last-status` to read `PASSED <commit>` for the release
commit. The nightly gate suite writes that file, on the machine that runs it.

### Step 5: Build the Release Files

A release consists of two files: the CUDA wheel for Linux x86_64 and the source distribution.
From the root of the checkout, with Docker (no GPU needed), build into a new directory for this
version (`mkdir` fails if it exists, so no file of an earlier build can be uploaded):

```shell
VERSION="$(cat VERSION.txt)"
DIST="dist/release-${VERSION}"
mkdir -p dist && mkdir "${DIST}"

docker build -t falcata-manylinux tools/manylinux
docker run --rm -v "$PWD":/src -w /src -e FALCATA_DIST_DIR="/src/${DIST}" \
    falcata-manylinux tools/build-release-wheel.sh
docker run --rm -v "$PWD":/src -w /src -e FALCATA_DIST_DIR="/src/${DIST}" \
    falcata-manylinux sh build-python.sh sdist

WHEEL="$(echo "${DIST}/falcata-${VERSION}"-py3-none-manylinux*.whl)"
SDIST="${DIST}/falcata-${VERSION}.tar.gz"
ls -l "${WHEEL}" "${SDIST}"
```

The image (`tools/manylinux/Dockerfile`) is `manylinux_2_28_x86_64` with CUDA 13.3.
The wheel script sets the GPU architectures, tags the wheel with `auditwheel`, and fails
if device code for a listed architecture is missing.

The published 1.4.0 wheel matches this recipe: CUDA 13.3 device code for `sm_75`, `sm_80`, `sm_86`,
`sm_89`, `sm_90`, `sm_100` and `sm_120`, `compute_120` PTX, and library sources under `/src`.

### Step 6: Upload to TestPyPI, then PyPI

Upload both files to TestPyPI, check them there, then upload the identical files to PyPI.
The 1.4.0 files on TestPyPI, PyPI and the GitHub release are byte for byte the same.

```shell
twine upload --repository testpypi "${WHEEL}" "${SDIST}"
twine upload "${WHEEL}" "${SDIST}"
./tools/release-preflight.sh --released
```

### Step 7: Tag and Create the GitHub Release

Tag the release commit `v{major}.{minor}.{patch}` with an annotated tag, push the tag, and attach the
same two files to a GitHub release:

```shell
git tag -a "${TAG}" -m "Falcata ${TAG#v}" "${COMMIT_ID}"
git push origin "${TAG}"
gh release create "${TAG}" \
    --repo MechaFauna-ai/Falcata \
    --verify-tag \
    --title "Falcata ${TAG#v}" \
    --notes-file "docs/release-notes/${TAG#v}.md" \
    "${WHEEL}" "${SDIST}"
```

Where:

* `COMMIT_ID` = full commit hash of the commit on `master` corresponding to the release
* `TAG` = the tag for the release (e.g. `v4.6.0`)

### Step 8: Complete All Other Post-merge Release Steps

These include things like updating build configs for repackagers like ``conda-forge``, and many other steps.

See the release checklist on the PR for details.

### Open Questions

The 1.4.0 files and the repository do not settle the following:

* the machine and exact commands that built the two files, and whether the source distribution
  was built inside the image
* which commit they were built from: they were on TestPyPI before the commit tagged `v1.4.0`
  existed, although the source distribution's library sources equal the tagged ones
* which checks ran before the uploads: the preflight, the nightly gate suite, and an install
  or GPU test of the files from TestPyPI
