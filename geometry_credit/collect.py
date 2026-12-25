"""Reduce frozen batch metrics without loading model weights, images or query labels."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
LOCKS = {
    "credit_paths": ("b914dcafb8fb84299e4f08eb1173599938129803c4b787e2f3e2a18753c138f4",
                     "be6f07c276cbc4e9f4a87311bd59356da2ea3ce382b7678b913d7a33864b1757"),
    "projection_geometry": ("8caf62570463cb2a78490ebfbafc6c72be92f25cd9d57ee726c89dff703188d5",
                            "d25834f8ca133b44555bb430b464f231d4446831d2ba76f027f79b5080fd3757"),
    "geometry_confirmation": ("47fe20e6c8adb17704d90e503dffb9daa4e7cd325212c6bba0df7fedd74945b8",
                              "3cd7963086ebff086880b2348d4309ddf911bdd7d9bad428a55ff447698fbb36"),
}


def read(path, digest=None):
    data = path.read_bytes()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA256 mismatch for {path}")
    return json.loads(data)


def collect(folder):
    output = {}
    for name, (cells_hash, summary_hash) in LOCKS.items():
        base = folder / f"cv_{name}_v1"
        audit = read(folder / f"cv_{name}_audit_v1" / "AUDIT.json")
        assert audit["status"] == "passed"
        cells = read(base / "cells.json", cells_hash)
        summary = read(base / "summary.json", summary_hash)["results"]
        assert len(cells) == 128 and set(summary) == {"101301", "101302"}
        stage = {}
        for seed, entries in summary.items():
            assert set(entries) == {"128", "192"}
            for n, result in entries.items():
                group = [c for c in cells if str(c["outer_seed"]) == seed and str(c["n"]) == n]
                ids = [(c["seed"], c["batch_index"]) for c in group]
                assert len(set(ids)) == len(group) == 32
                assert len({x for x, _ in ids}) == 2
                averages = {}
                for method, ref in result["methods"].items():
                    records = [c["metrics"][method]["primary"] for c in group]
                    assert all(i["n"] == 16 and not i["nonfinite"] and not i["finite_ge_1000"] for i in records)
                    value = fmean(i["capped_mean"] for i in records)
                    assert abs(value-ref["primary"]["capped_mean"]) < 1e-11
                    averages[method] = value
                contrasts = {}
                for key, row in result["contrasts"].items():
                    delta = sum(averages[m]*w for m, w in row["weights"].items())
                    assert abs(delta-row["mean"]) < 1e-6
                    contrasts[key] = row  # intervals copied from the stratified paired analysis
                stage[f"{seed}/{n}"] = dict(means=averages, paired=contrasts, tasks=sorted(set(x for x, _ in ids)))
        output[name] = dict(results=stage, sha256=dict(cells=cells_hash, summary=summary_hash))
    folder_name = "cv_nonlinear_restricted_confirmation"
    base = folder / (folder_name + "_v1")
    assert read(folder / (folder_name + "_audit_v1") / "AUDIT.json")["status"] == "passed"
    meta = read(base / "summary.json", "754337ff50c4a288648b6398b6f6c2949339896fa4c434c25619fc10577b5e1c")
    output["restricted"] = {k: read(base/k, meta["files"][k]) for k in ("group_metrics.json", "comparisons.json")}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("closure", type=Path, help="Frozen local_chain_closure_20261009 directory")
    parser.add_argument("--output", type=Path, default=HERE / "evidence.json")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Exact and integrity checks require assertions")
    data = collect(args.closure)
    args.output.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("Verified 384 batch records, all method means, contrasts, and restricted-memory file hashes.")
