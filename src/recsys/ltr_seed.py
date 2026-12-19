"""Sensitivity of the two LGBM list/ranking objectives at fixed checkpoints."""

import json
from pathlib import Path

import numpy as np

from recsys.ltr import DAY, OUT, START, dataset, fit, predict, quality, ranking, read


def check():
    result = {}
    for f in range(3):
        start = f * 2
        x, y, _, _ = dataset(range(start - 4, start), START + start * 7 * DAY)
        for k in ["L", "X"]:
            rounds = json.loads((OUT / f"{k}-fold{f}.json").read_text())["rounds"]
            for seed in [42, 7, 2026]:
                if seed != 42:
                    model = fit(k, x, y, rounds, seed)
                for w in [start, start + 1]:
                    mat, labels, ids, g = read(w)
                    scores = (
                        np.load(OUT / f"{k}{w}.npy")
                        if seed == 42
                        else predict(model, k, mat.reshape(-1, mat.shape[-1])).reshape(
                            labels.shape
                        )
                    )
                    ndcg = quality(
                        ranking(scores, ids), labels, g["ntruth"].to_numpy()
                    )[0]
                    result.setdefault(f"{k}-{seed}", []).extend(ndcg.tolist())
                print(f, k, seed, flush=True)
        del x, y
    Path("reports/ltr_seeds.json").write_text(
        json.dumps({k: float(np.mean(v)) for k, v in result.items()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    check()
