"""Publish complete stages atomically. Never reuse unchecked inputs or partial output."""

import fcntl
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from recsys.release import digest

WEEKS = range(6, 10)
EXPORTS = {
    f"{name}.parquet"
    for name in (
        "queries",
        "cart",
        "funnel",
        "ticks",
        "examples",
        "updates",
        "views",
        *(f"catalog{w}" for w in WEEKS),
    )
}
RUNS = Path("artifacts/replays")
ACTIVE = RUNS / "active.json"


def write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, indent=2, sort_keys=True)
        out.write("\n")


def checksum(folder, names):
    return {name: digest(folder / name) for name in sorted(names)}


def verify_files(folder, stored, names):
    if set(stored) != set(names):
        raise ValueError(f"Incomplete or unexpected manifest in {folder}")
    for name in sorted(names):
        path = folder / name
        if path.is_symlink() or not path.is_file() or digest(path) != stored[name]:
            raise ValueError(f"Missing or damaged file: {path}")


def outputs(w):
    return {f"ranker{w}.txt", f"train{w}.npz", f"pred{w}.parquet"}


def activate(manifest):
    RUNS.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
        path = Path(tmp) / "lock.json"
        write(path, manifest)
        identity = digest(path)
        root = RUNS / identity
        root.mkdir(exist_ok=True)
        target = root / "lock.json"
        if target.exists():
            if digest(target) != identity:
                raise ValueError("Damaged lock")
        else:
            path.rename(target)
        pointer = Path(tmp) / "active.json"
        write(pointer, {"id": identity})
        pointer.replace(ACTIVE)
    return root


def selected(inputs):
    if not ACTIVE.exists():
        raise ValueError("Run make lock first")
    identity = json.loads(ACTIVE.read_text())["id"]
    if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("Invalid run ID")
    root = RUNS / identity
    validate_lock(root, inputs)
    return root


def validate_lock(root, inputs):
    path = root / "lock.json"
    if digest(path) != root.name or json.loads(path.read_text())["inputs"] != inputs():
        raise ValueError("Replay lock or inputs changed")


@contextmanager
def exclusive(root):
    with (root / ".running").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def verify_stage(folder, identity, parent, names):
    if folder.is_symlink():
        raise ValueError("Unexpected stage link")
    path = folder / "manifest.json"
    if not path.is_file():
        raise ValueError(f"Unsealed stage: {folder}")
    data = json.loads(path.read_text())
    if (
        data["lock"] != identity
        or data["parent"] != parent
        or data["stage"] != folder.name
    ):
        raise ValueError(f"Stage lineage mismatch: {folder}")
    verify_files(folder, data["files"], names)
    return digest(path)


def stages(root, build=None):
    """Read-only verification by default. A builder may append only a missing suffix."""
    complete = root / "complete.json"
    schedule = {
        "export": EXPORTS,
        **{str(w): outputs(w) | {f"seal{w}.json"} for w in WEEKS},
    }
    parent = root.name
    chain = {}
    for step, names in schedule.items():
        folder = root / step
        if not folder.exists():
            if (
                complete.exists()
                or build is None
                or any((root / s).exists() for s in schedule if s not in chain)
            ):
                raise ValueError(f"Missing stage: {step}")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                work = Path(tmp) / step
                work.mkdir()
                build(step, work)
                write(
                    work / "manifest.json",
                    dict(
                        lock=root.name,
                        stage=step,
                        parent=parent,
                        files=checksum(work, names),
                    ),
                )
                work.rename(folder)
        parent = verify_stage(folder, root.name, parent, names)
        chain[step] = parent
    if complete.exists():
        if json.loads(complete.read_text()) != chain:
            raise ValueError("Completion manifest mismatch")
    elif build is None:
        raise ValueError("Incomplete run")
    else:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "complete.json"
            write(path, chain)
            path.rename(complete)
    return chain
