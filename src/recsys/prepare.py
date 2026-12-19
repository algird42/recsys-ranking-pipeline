"""Verify the Kaggle archive and record reproducible input fingerprints."""

import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

RAW = Path("data/raw")
FILES = {
    "events.csv": "timestamp,visitorid,event,itemid,transactionid",
    "category_tree.csv": "categoryid,parentid",
    **{
        f"item_properties_part{i}.csv": "timestamp,itemid,property,value"
        for i in (1, 2)
    },
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    meta = json.loads((RAW / "meta.json").read_text())
    archive = RAW / "retailrocket.zip"
    assert meta["ref"] == "retailrocket/ecommerce-dataset"
    manifest = {
        k: meta[k]
        for k in ("ref", "licenseName", "currentVersionNumber", "lastUpdated")
    }
    manifest["archive_sha256"] = sha(archive)
    files = {}
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == sorted(FILES)
        for name, header in FILES.items():
            dest = RAW / name
            tmp = dest.with_suffix(".tmp")
            with z.open(name) as source, tmp.open("wb") as target:
                shutil.copyfileobj(source, target, 1024**2)
            with tmp.open(encoding="utf-8-sig") as f:
                assert next(csv.reader(f)) == header.split(","), name
            tmp.replace(dest)
            files[name] = {
                "bytes": dest.stat().st_size,
                "sha256": sha(dest),
                "columns": header,
            }
    assert sum(x["bytes"] for x in files.values()) == int(meta["totalBytes"])
    manifest["files"] = files
    out = Path("reports/source.json")
    if out.exists() and json.loads(out.read_text())["files"] != files:
        raise ValueError("Source changed. Review before rebuilding the time split.")
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    print(prepare())
