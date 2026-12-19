"""Small fake stages exercise the same publication and recovery path as RetailRocket."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from recsys import final_run, replay_store as store
from recsys.final_report import compare_replay, published


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RUNS", tmp_path)
    monkeypatch.setattr(store, "ACTIVE", tmp_path / "active.json")
    return store.activate({"inputs": {"file": "original"}})


def build(step, folder):
    files = (
        store.EXPORTS
        if step == "export"
        else store.outputs(int(step)) | {f"seal{step}.json"}
    )
    for name in files:
        (folder / name).write_text(name)


def unexpected(*args):
    pytest.fail("A verified stage was unexpectedly rebuilt")


def test_idempotence_and_isolation(run):
    chain = store.stages(run, build)
    complete = run / "complete.json"
    stamp = complete.stat().st_mtime_ns
    assert store.stages(run, unexpected) == chain == store.stages(run)
    assert complete.stat().st_mtime_ns == stamp
    assert store.activate({"inputs": {"file": "original"}}) == run
    assert store.selected(lambda: {"file": "original"}) == run
    other = store.activate({"inputs": {"file": "changed"}})
    assert other != run
    shutil.copytree(run / "export", other / "export")
    with pytest.raises(ValueError, match="lineage"):
        store.stages(other, unexpected)
    assert store.stages(run) == chain


def test_interrupted_stage_can_resume_only_after_valid_prefix(run):
    seen = []

    def interrupt(step, folder):
        build(step, folder)
        if step == "7":
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        store.stages(run, interrupt)
    assert (run / "6").is_dir() and not (run / "7").exists()
    assert not (run / "complete.json").exists()
    with pytest.raises(ValueError, match="Missing stage"):
        store.stages(run)

    def resume(step, folder):
        seen.append(step)
        build(step, folder)

    store.stages(run, resume)
    assert seen == ["7", "8", "9"]


@pytest.mark.parametrize(
    "name",
    [
        "export/queries.parquet",
        "export/catalog9.parquet",
        "export/updates.parquet",
        "6/train6.npz",
        "7/ranker7.txt",
        "8/pred8.parquet",
        "9/seal9.json",
        "complete.json",
    ],
)
def test_corrupt_files_never_skipped(run, name):
    store.stages(run, build)
    (run / name).write_text("{}")
    with pytest.raises(ValueError):
        store.stages(run, unexpected)


def test_missing_stage_and_unsealed_cache(run):
    (run / "export").mkdir()
    with pytest.raises(ValueError, match="Unsealed"):
        store.stages(run, unexpected)
    (run / "export").rmdir()
    store.stages(run, build)
    shutil.rmtree(run / "7")
    with pytest.raises(ValueError, match="Missing stage"):
        store.stages(run, unexpected)


def test_manifest_cannot_omit_expected_file(run):
    store.stages(run, build)
    path = run / "6" / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["files"]["train6.npz"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incomplete"):
        store.stages(run, unexpected)


def test_corrupt_prefix_stops_before_new_training(run):
    def interrupted(step, folder):
        if step == "7":
            raise RuntimeError
        build(step, folder)

    with pytest.raises(RuntimeError):
        store.stages(run, interrupted)
    (run / "6" / "train6.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="train6"):
        store.stages(run, unexpected)


def test_lock_and_concurrent_writers(run):
    with pytest.raises(ValueError, match="inputs changed"):
        store.selected(lambda: {"file": "changed"})
    with store.exclusive(run), pytest.raises(BlockingIOError), store.exclusive(run):
        pass
    (run / "lock.json").write_text("{}")
    with pytest.raises(ValueError, match="lock"):
        store.selected(lambda: {})


@pytest.mark.parametrize("stage", ["export", "6", "9", "other"])
def test_no_direct_worker_entrypoint(monkeypatch, stage):
    monkeypatch.setattr(sys, "argv", ["final_run", stage])
    with pytest.raises(SystemExit, match="disabled"):
        final_run.main()


def test_optimized_python_still_validates_lock(run):
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            "import sys; from pathlib import Path; from recsys.replay_store import validate_lock; validate_lock(Path(sys.argv[1]),lambda:{})",
            str(run),
        ],
        env={**os.environ, "PYTHONPATH": str(Path("src").resolve())},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0 and "Replay lock or inputs changed" in proc.stderr


def test_report_distinguishes_different_predictions_and_aggregates():
    expected = published()
    replay = published()
    replay["lock"] = "another-version"
    replay["seals"][0]["files"]["pred6.parquet"] = "different encoding"
    compare_replay(replay, expected)
    replay["whole"]["n"] += 1
    with pytest.raises(ValueError, match="statistics"):
        compare_replay(replay, expected)
    replay["seals"][1]["top10"] = "changed"
    with pytest.raises(ValueError, match="top10"):
        compare_replay(replay, expected)


def test_published_aggregate_and_lock_are_bound(tmp_path, monkeypatch):
    folder = tmp_path / "reports"
    folder.mkdir()
    for name in ("final.json", "final_lock.json", "archive_integrity.json"):
        shutil.copyfile(Path("reports") / name, folder / name)
    monkeypatch.chdir(tmp_path)
    published()
    (folder / "final.json").write_text("{}")
    with pytest.raises(ValueError, match="Published"):
        published()


def test_serving_diagnostics_cover_all_profiles():
    results = json.loads(Path("reports/serving_replay.json").read_text())
    for arm in results.values():
        assert (
            sum(arm["profiles"].values())
            == sum(arm["modes"].values())
            == arm["requests"]
        )
        parity = arm["parity"]
        assert parity["aligned"] + parity["different_policy"] == arm["requests"]
        assert parity["aligned_exact"] == parity["aligned"]
        assert arm["exact"]["known_ranked"] == arm["profiles"]["known_ranked"]


def test_replay_rejects_different_model_even_if_top10_matches():
    expected = published()
    replay = published()
    replay["seals"][0]["files"]["ranker6.txt"] = "different model"
    with pytest.raises(ValueError, match="Ranker differs"):
        compare_replay(replay, expected)
