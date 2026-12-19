"""Loopback HTTP benchmark. Four pinned workers, one per (model, concurrency)."""

import concurrent.futures as cf
import http.client
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def connection(port):
    return http.client.HTTPConnection("127.0.0.1", port, timeout=4)


def client(port, corpus, index, start, duration):
    conn = connection(port)
    n = errors = fallback = warm = 0
    durations = []
    time.sleep(max(0, start - time.monotonic()))
    while time.monotonic() < start + duration:
        body, has_history = corpus[(index * 37 + n) % len(corpus)]
        warm += has_history
        n += 1
        t = time.perf_counter_ns()
        try:
            conn.request(
                "POST", "/v1/recommend", body, {"Content-Type": "application/json"}
            )
            response = conn.getresponse()
            raw = response.read()
            ms = (time.perf_counter_ns() - t) / 1e6
            if response.status != 200:
                errors += 1
            elif json.loads(raw)["mode"] != "ranked":
                fallback += 1
            else:
                durations.append(ms)
        except (OSError, http.client.HTTPException, ValueError):
            errors += 1
            conn.close()
    conn.close()
    return durations, n, errors, fallback, warm, time.monotonic() - start


def run(model, count, cores, seconds=120, warmup=30):
    os.sched_setaffinity(0, {cores[1]})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    fixture = json.loads(Path("artifacts/requests.json").read_text())
    # Same 70/30 cycle, restricted to known anchors to benchmark ranked mode.
    release = Path("artifacts/current").read_text()
    folder = Path("artifacts/releases") / release
    with np.load(folder / "bundle.npz") as data:
        known = set(data["known"].tolist())
    rng = random.Random(42)
    corpus = []
    for history, n in [(False, 70), (True, 30)]:
        choices = [
            v
            for v in fixture
            if bool(v["past"]) == history and v["request"]["itemid"] in known
        ]
        corpus.extend(
            (json.dumps(x["request"]).encode(), history) for x in rng.sample(choices, n)
        )
    rng.shuffle(corpus)
    env = dict(
        os.environ,
        RELEASE_DIR=str(folder),
        RANKER=model,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    proc = subprocess.Popen(
        [
            "taskset",
            "-c",
            str(cores[0]),
            sys.executable,
            "-m",
            "uvicorn",
            "recsys.api:create",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-access-log",
            "--log-level",
            "warning",
        ],
        env=env,
    )
    arm = f"{model}-{count}"
    try:
        for _ in range(120):
            if proc.poll() is not None:
                raise RuntimeError("worker exited")
            try:
                conn = connection(port)
                conn.request("GET", "/ready")
                meta = json.loads(conn.getresponse().read())
                conn.close()
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError(arm)
        assert meta["model"] == model and meta["release"] == release
        out = dict(
            arm=arm,
            meta=meta,
            cores=cores,
            concurrency=count,
            seconds=seconds,
            warmup=warmup,
            runs=[],
        )
        with cf.ThreadPoolExecutor(count) as pool:
            for j in range(4):
                t = time.monotonic() + 0.2
                futures = [
                    pool.submit(client, port, corpus, i, t, seconds if j else warmup)
                    for i in range(count)
                ]
                results = [f.result() for f in futures]
                samples = np.concatenate([x[0] for x in results])
                elapsed = max(x[-1] for x in results)
                rss = (
                    int(
                        Path(f"/proc/{proc.pid}/status")
                        .read_text()
                        .split("VmHWM:")[1]
                        .split()[0]
                    )
                    / 1024
                )
                row = dict(
                    run=j,
                    requests=sum(x[1] for x in results),
                    errors=sum(x[2] for x in results),
                    fallback=sum(x[3] for x in results),
                    warm=sum(x[4] for x in results),
                    peak_mib=rss,
                    elapsed_s=elapsed,
                    ranked_rps=len(samples) / elapsed,
                    **dict(
                        zip(
                            ["p50", "p95", "p99"],
                            np.percentile(samples, [50, 95, 99]),
                            strict=True,
                        )
                    ),
                )
                print(arm, row, flush=True)
                if j:
                    out["runs"].append(row)
                Path(f"artifacts/load-{arm}.json").write_text(json.dumps(out, indent=2))
        return out
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def main():
    allowed = sorted(os.sched_getaffinity(0))
    cores = {}
    for i in allowed:
        info = Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")
        cores.setdefault(info.read_text() if info.exists() else str(i), i)
    ids = list(cores.values())
    if len(ids) < 8:
        raise RuntimeError("Benchmark requires 8 separate CPU cores")
    with cf.ProcessPoolExecutor(4) as pool:
        jobs = [
            pool.submit(run, m, c, [ids[i], ids[i + 4]])
            for i, (m, c) in enumerate([("L", 1), ("X", 1), ("X", 8), ("L", 8)])
        ]
        runs = [j.result() for j in jobs]
    cpu = (
        next(
            x
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if x.startswith("model name")
        )
        .split(":")[-1]
        .strip()
    )
    Path("reports/http_load.json").write_text(
        json.dumps(dict(cpu=cpu, arms=runs), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
