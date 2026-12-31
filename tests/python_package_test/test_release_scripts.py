# coding: utf-8
"""Which checks and files the release scripts trust, against a stubbed ``gh``."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the release scripts are bash scripts")

REPO = Path(__file__).resolve().parents[2]
REQUIRED = ["Build", "C++", "CUDA Build", "Python-package", "Tests", "R-package", "Static Analysis", "SWIG"]
SWITCHED_OFF = ["Python-package", "R-package"]
SHA = "0123456789abcdef0123456789abcdef01234567"

# Logs its arguments, then answers from responses.json, applying --jq as gh does.
# A response of null is a failed query.
GH_STUB = """#!{python}
import json, subprocess, sys
from pathlib import Path

here = Path(__file__).parent
args = sys.argv[1:]
with open(here / "calls.jsonl", "a") as log:
    log.write(json.dumps(args) + "\\n")
responses = json.loads((here / "responses.json").read_text())
if args[:2] == ["run", "download"]:
    (Path(args[args.index("--dir") + 1]) / (args[-1] + ".txt")).write_text("artifact")
    sys.exit(0)
if args[0] == "api":
    key = "workflows"
elif "--workflow" in args:
    key = args[args.index("--workflow") + 1]
else:
    key = "runs"
if responses[key] is None:
    sys.exit(1)
answer = responses[key]
if args[:2] == ["run", "list"]:
    # filter as GitHub does, so a query that asks for too much gets too much
    for flag, field in [("--branch", "headBranch"), ("--commit", "headSha"), ("--event", "event")]:
        if flag in args:
            value = args[args.index(flag) + 1]
            answer = [run for run in answer if run.get(field, value) == value]
jq = args[args.index("--jq") + 1]
subprocess.run(["jq", "-rc", jq], input=json.dumps(answer), text=True, check=True)
"""


def _stub(bin_dir, name, text):
    bin_dir.mkdir(exist_ok=True)
    path = bin_dir / name
    path.write_text(text)
    path.chmod(0o755)


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        HOME=str(tmp_path / "home"),
        TMPDIR=str(tmp_path),
        PATH=f"{tmp_path / 'bin'}{os.pathsep}{env['PATH']}",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_AUTHOR_NAME="test",
        GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="test",
        GIT_COMMITTER_EMAIL="test@example.com",
    )
    return env


def _workflows(off=SWITCHED_OFF):
    return [
        {"id": i, "name": name, "state": "disabled_manually" if name in off else "active"}
        for i, name in enumerate(REQUIRED, start=1)
    ]


def _runs(sha=SHA):
    return [
        {
            "event": "push",
            "headBranch": "master",
            "headSha": sha,
            "status": "completed",
            "conclusion": "success",
            "workflowName": w["name"],
            "workflowDatabaseId": w["id"],
            "createdAt": "2026-01-01T00:00:00Z",
        }
        for w in _workflows()
        if w["state"] == "active"
    ]


@pytest.fixture
def release_repo(tmp_path):
    """A clean checkout on ``master``, in sync with a local origin."""
    env = _env(tmp_path)
    work = tmp_path / "work"
    (work / "tools").mkdir(parents=True)
    (work / "python-package").mkdir()
    shutil.copy(REPO / "tools" / "release-preflight.sh", work / "tools")
    (work / "VERSION.txt").write_text("9.9.9\n")
    (work / "python-package" / "pyproject.toml").write_text('version = "9.9.9"\n')

    def git(*args):
        return subprocess.run(["git", *args], cwd=work, env=env, check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    git("symbolic-ref", "HEAD", "refs/heads/master")
    git("add", ".")
    git("commit", "-qm", "release")
    git("init", "-q", "--bare", str(tmp_path / "origin.git"))
    git("remote", "add", "origin", str(tmp_path / "origin.git"))
    git("push", "-q", "origin", "master")
    _stub(tmp_path / "bin", "pre-commit", "#!/bin/sh\nexit 0\n")
    _stub(tmp_path / "bin", "curl", "#!/bin/sh\nprintf 404\n")
    _stub(tmp_path / "bin", "gh", GH_STUB.format(python=sys.executable))
    return work, git("rev-parse", "HEAD").strip()


def _preflight(tmp_path, release_repo, *, workflows=None, runs=None, status="PASSED {head}", fail=()):
    work, sha = release_repo
    head = sha[:7]
    responses = {
        "workflows": {"workflows": _workflows() if workflows is None else workflows},
        "runs": _runs(sha) if runs is None else runs,
    }
    responses.update(dict.fromkeys(fail))
    (tmp_path / "bin" / "responses.json").write_text(json.dumps(responses))
    logs = tmp_path / "home" / ".cache" / "falcata-gates"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "last-status").write_text(status.format(head=head) + "\n")
    return subprocess.run(
        ["bash", str(work / "tools" / "release-preflight.sh")],
        env=_env(tmp_path),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_preflight_passes_with_switched_off_workflows(tmp_path, release_repo):
    proc = _preflight(tmp_path, release_repo)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("switched off, not checked") == 2
    assert "hosted CI on HEAD (6/6)" in proc.stdout


@pytest.mark.parametrize("query", ["workflows", "runs"])
def test_preflight_fails_on_a_query_error(tmp_path, release_repo, query):
    proc = _preflight(tmp_path, release_repo, fail=[query])
    assert proc.returncode == 1
    assert "GitHub query failed" in proc.stdout


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (None, "missing required workflows: Build"),
        ({"conclusion": "failure"}, "5/6 green"),
        ({"status": "in_progress", "conclusion": ""}, "1 in-progress"),
        # a run of another workflow that had this name does not count
        ({"workflowDatabaseId": 99}, "missing required workflows: Build"),
    ],
)
def test_preflight_fails_on_an_active_workflow_that_has_not_passed(tmp_path, release_repo, change, message):
    first, *rest = _runs(release_repo[1])
    runs = rest if change is None else [{**first, **change}, *rest]
    proc = _preflight(tmp_path, release_repo, runs=runs)
    assert proc.returncode == 1
    assert message in proc.stdout


def test_preflight_judges_each_workflow_by_its_newest_run(tmp_path, release_repo):
    first, *rest = _runs(release_repo[1])
    newer_failure = {**first, "conclusion": "failure", "createdAt": "2026-01-02T00:00:00Z"}
    proc = _preflight(tmp_path, release_repo, runs=[newer_failure, first, *rest])
    assert proc.returncode == 1
    assert "5/6 green" in proc.stdout


def _with_cuda_build_by_hand(sha, *, push=False, **change):
    """The push runs, plus a later ``CUDA Build`` started by hand; without ``push`` it is the only one."""
    runs = _runs(sha)
    cuda = next(run for run in runs if run["workflowName"] == "CUDA Build")
    by_hand = {**cuda, "event": "workflow_dispatch", "createdAt": "2026-01-02T00:00:00Z", **change}
    return [run for run in runs if push or run is not cuda] + [by_hand]


def test_preflight_takes_a_cuda_build_started_by_hand_on_the_commit(tmp_path, release_repo):
    proc = _preflight(tmp_path, release_repo, runs=_with_cuda_build_by_hand(release_repo[1]))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "hosted CI on HEAD (6/6)" in proc.stdout


@pytest.mark.parametrize("change", [{"headSha": SHA}, {"headBranch": "other"}, {"event": "pull_request"}])
def test_preflight_ignores_a_cuda_build_of_something_else(tmp_path, release_repo, change):
    proc = _preflight(tmp_path, release_repo, runs=_with_cuda_build_by_hand(release_repo[1], **change))
    assert proc.returncode == 1
    assert "missing required workflows: CUDA Build" in proc.stdout
    assert 'gh workflow run "CUDA Build" --ref master' in proc.stdout


@pytest.mark.parametrize("change", [{"conclusion": "failure"}, {"status": "in_progress", "conclusion": ""}])
def test_preflight_fails_when_the_newer_run_by_hand_has_not_passed(tmp_path, release_repo, change):
    runs = _with_cuda_build_by_hand(release_repo[1], push=True, **change)
    proc = _preflight(tmp_path, release_repo, runs=runs)
    assert proc.returncode == 1
    assert "5/6 green" in proc.stdout


@pytest.mark.parametrize(
    ("workflows", "count"),
    [
        (_workflows()[1:], 0),
        (_workflows() + [{"id": 99, "name": "Build", "state": "active"}], 2),
    ],
)
def test_preflight_fails_unless_a_required_name_has_one_workflow(tmp_path, release_repo, workflows, count):
    proc = _preflight(tmp_path, release_repo, workflows=workflows)
    assert proc.returncode == 1
    assert f"{count} workflows of this name" in proc.stdout


@pytest.mark.parametrize(
    "status",
    ["RUNNING all {head}", "CHECKS PASSED {head}, not timed yet", "FAILED {head}\n  - perf gate", "PASSED 0000000"],
)
def test_preflight_fails_without_a_passed_nightly_of_the_commit(tmp_path, release_repo, status):
    proc = _preflight(tmp_path, release_repo, status=status)
    assert proc.returncode == 1
    assert "nightly gates on HEAD" in proc.stdout
    assert "FAIL: last-status" in proc.stdout


def _download(tmp_path, *, build="success", swig="success"):
    def answer(conclusion, run_id):
        if conclusion is None:
            return []
        return [{"databaseId": run_id, "status": "completed", "conclusion": conclusion}]

    _stub(tmp_path / "bin", "gh", GH_STUB.format(python=sys.executable))
    responses = {"build.yml": answer(build, 11), "swig.yml": answer(swig, 22)}
    (tmp_path / "bin" / "responses.json").write_text(json.dumps(responses))
    proc = subprocess.run(
        ["bash", str(REPO / ".ci" / "download-artifacts.sh"), SHA],
        cwd=tmp_path,
        env=_env(tmp_path),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    log = tmp_path / "bin" / "calls.jsonl"
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return proc, calls


def _downloads(calls):
    return [args[-1] for args in calls if args[:2] == ["run", "download"]]


def test_download_takes_the_newest_push_run_of_the_commit_on_master(tmp_path):
    proc, calls = _download(tmp_path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _downloads(calls) == ["11", "22"]
    queries = [args for args in calls if args[:2] == ["run", "list"]]
    assert [args[args.index("--workflow") + 1] for args in queries] == ["build.yml", "swig.yml"]
    for args in queries:
        for flag, value in [("--commit", SHA), ("--branch", "master"), ("--event", "push"), ("--limit", "1")]:
            assert args[args.index(flag) + 1] == value
        # filtering by status would let an older success stand in for a newer failure
        assert "--status" not in args


@pytest.mark.parametrize("swig", [None, "failure"])
def test_download_takes_nothing_without_the_second_run(tmp_path, swig):
    proc, calls = _download(tmp_path, swig=swig)
    assert proc.returncode != 0
    assert "swig.yml" in proc.stderr
    assert _downloads(calls) == []


def test_download_takes_nothing_into_a_directory_with_files(tmp_path):
    (tmp_path / "release-artifacts").mkdir()
    (tmp_path / "release-artifacts" / "old.whl").write_text("old")
    proc, calls = _download(tmp_path)
    assert proc.returncode != 0
    assert "is not empty" in proc.stderr
    assert calls == []


def test_the_release_version_file_triggers_the_cuda_build():
    """The preflight wants a CUDA build of the release commit itself."""
    workflow = (REPO / ".github" / "workflows" / "cuda_build.yml").read_text()
    push = workflow.split("  push:\n")[1].split("  pull_request:\n")[0]
    assert "- 'VERSION.txt'\n" in push
