"""Bound held-out PC choices from historical rounded scores. Read-only, standard library."""
import json
from pathlib import Path
import sys


def audit(data):
    for domain in ("graph", "nlp"):
        for run, tag in (("r19", "s3"), ("r20", "s4")):
            name = f"{run}_{domain}_select_{tag}"
            j = json.loads((data / name / "results.json").read_bytes())["results"]
            counts = []
            for k in ("2.0", "4.0", "8.0"):
                members = ["select_cv", "ttt_pcalm_prox", "ttt_gd_soft"]
                blocks = [j[m]["eval_test"][k]["per_attribute"] for m in members]
                if any(set(b) != set(blocks[0]) for b in blocks):
                    raise ValueError(f"Attribute mismatch at {name} {k}")
                lo = hi = n = 0
                for attr in blocks[0]:
                    scores = [b[attr]["per_seq"] for b in blocks]
                    for selected, pc, gd in zip(*scores, strict=True):
                        if selected not in (pc, gd):
                            raise ValueError(f"Unmatched score at {name} {k} {attr}")
                        lo += selected != gd
                        hi += selected == pc
                        n += 1
                if n != 1280:
                    raise ValueError(f"Wrong test length {n}")
                counts.append(str(lo) if lo == hi else f"[{lo},{hi}]")
            print(name, " / ".join(counts), "per 1280")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "results"
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else (root / "lifted_credit" if (root / "lifted_credit").is_dir() else root))
