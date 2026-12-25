"""Recompute six scoped diagnostics from the repository or the paper supplement. Python 3.10+."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results"
if (DATA / "lifted_credit").is_dir():
    DATA = DATA / "lifted_credit"

CONTROLS = (
    "cv_stability/evidence/audit/tasks.csv",
    "cv_stability/evidence/audit/summary.json",
    "cv_pretrained/evidence/audit/tasks.csv",
    "cv_pretrained/evidence/semantic/audit/tasks.csv",
    "dct_mixture/evidence/reports/metrics.csv",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, expected, tol=1e-5):
    require(math.isfinite(x) and abs(x-expected) <= tol, (x, expected, tol))


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def control_hashes():
    out = {}
    for rel in CONTROLS:
        root, name = rel.split("/evidence/")
        idx = read(HERE / root / "evidence/index.json")
        expected = idx.get("sha", idx)[name]
        require(digest(HERE / rel) == expected, rel)
        out[rel] = expected
    return out


def one(rows, **keys):
    hits = [r for r in rows if all(r[k] == x for k, x in keys.items())]
    require(len(hits) == 1, keys)
    return hits[0]


def base_checks():
    q = read(DATA / "q1_requirements/results.json")
    m = read(DATA / "q2_mechanisms/results.json")
    fixed = read(DATA / "q2_mechanisms/results_b_m4.json")["m4_fixed_points"]
    ladder = read(DATA / "q3_chain_closure/results.json")
    out = {}
    # R1: E|X||X+e| equals the correlated Gaussian absolute moment.
    def J(r):
        return 2*(math.sqrt(1-r*r)+r*math.asin(r))/math.pi
    errors = []
    for row in m["m3_bias"]:
        scale = math.sqrt(1+row["sigma"]**2)
        sig = row["sigma"]
        exact = 2*(sig+math.atan(1/sig))/math.pi
        close(scale*J(1/scale), exact, 1e-12)
        # The legacy field is a 4M-draw Monte Carlo estimate. Keep its error visible.
        errors.append(abs(exact-row["alpha_star_theory"]))
    bias = one(m["m3_bias"], sigma=.5)
    inv = one(q["r1"], sigma=.5, n_over_d=4)
    vals = [inv[k][r] for k, r in [
        ("hard_alm_v0", "excess_abs_readout"), ("hard_alm_v0", "excess_fold_readout"),
        ("em_posterior_oracle_tau", "excess_fold_readout"), ("gd_erm", "excess_fold_readout")]]
    for x, v in zip(vals, [.445, .350, .177, .126], strict=True):
        close(x, v, .0005)
    out["R1"] = dict(scale=2*(.5+math.atan(2))/math.pi, legacy_mc_max_error=max(errors),
                     fitted=bias["erm_norm"], excess=vals)
    err = max(row["rel_err_converged_max"] for row in fixed)
    rates = [row["frac_converged"] for row in fixed]
    require(len(fixed) == 6 and err <= 4.4e-15 and min(rates) >= .60 and max(rates) == 1, fixed)
    out["R2"] = dict(max_converged_error=err, convergence=[min(rates), max(rates)])
    ratios = [[r["raw_ratio"], r["corrected_ratio"]] for n in (4,8)
              for r in [one(q["r3"], sigma=.5, n_over_d=n)]]
    for row, ref in zip(ratios, [[.666,.888],[.838,.958]], strict=True):
        for x, v in zip(row, ref, strict=True):
            close(x, v, .0005)
    # Oracle amplitude residual at sigma=0.5, distinct from the latent variance 0.25.
    oracle = 2.25-2*out["R1"]["scale"]
    close(oracle, .20371469823415156, 1e-12)
    out["R3"] = dict(raw_corrected=ratios, oracle_amplitude_residual=oracle, signed_variance=.25,
                     half_identity_expected_ratio=.25/(1-.5))
    a = one(q["r4"], n_over_d=2, R=16, sigma=.1)
    b = ladder["c2_search_vs_averaging"]
    c = one(b, n_over_d=2, R=16)
    series = [[a["single_chain"],a["best_of_R"],a["posterior_mixture"]],
              [one(b, n_over_d=2, R=1)["best_of_R"],c["best_of_R"],c["mixture"]]]
    for row, ref in zip(series, [[1.988,.106,.104],[2.034,.145,.141]], strict=True):
        for x,v in zip(row,ref,strict=True):
            close(x,v,.0005)
    # The two possible answers in the introduction give identical support observations.
    import_example = [fmean((x-y)**2 for y in (1,5)) for x in (1,3,5)]
    require(import_example == [8,4,8], "conditional mean example")
    out["R4"] = dict(first_best_mixture=series, candidate_pools=["q1","q3"],
                     two_branch_risks=import_example)
    floor, mc = [], []
    for r in m["m1_floor"]:
        pred = (1-J(1-r["nu"]))/(1-2/math.pi)
        mc.append(abs(pred - r["floor_theory"]))  # 2M-draw reference only
        floor.append(abs(pred-r["bayes_oracle"]))
    hard = [r for r in ladder["c1_derivative_ladder"] if r["local"] == "hard"]
    path = max(abs(r["autograd_mean"]) for r in hard)
    diff = [r["finite_difference"][h]["mean"] for r in hard for h in ["0.4","0.2","0.1","0.05"]]
    require(len(hard)==8 and max(floor)<.0045 and path<.0165 and min(diff)>.035 and max(diff)<.21,
            "projection or derivative ladder")
    out["R6"] = dict(max_floor_deviation=max(floor), legacy_mc_max_error=max(mc),
                     max_abs_path=path, slopes=[min(diff),max(diff)])
    return out


def routing():
    # Scores are rounded. Do not infer exact routes where the two members tie.
    out = {}
    for domain in ("nlp", "graph"):
        rows = []
        for run, tag in (("r19", "s3"), ("r20", "s4")):
            data = read(DATA / f"{run}_{domain}_select_{tag}/results.json")["results"]
            by_n = []
            for k in ("2.0","4.0","8.0"):
                means = []
                for member in ("select_cv", "ttt_pcalm_prox", "ttt_gd_soft"):
                    block = data[member]["eval_test"][k]
                    scores = [v for attr in block["per_attribute"].values() for v in attr["per_seq"]]
                    require(len(scores) == 1280, (domain, member, k))
                    close(fmean(scores), block["pooled_nmse_mean"], 1e-6)
                    means.append(fmean(scores))
                by_n.append(means)
            rows.append(by_n)
        out[domain] = [[fmean(pair) for pair in zip(*cell,strict=True)] for cell in zip(*rows,strict=True)]
    for triple, ref in zip(out["nlp"], [[.774,.801,.773],[.704,.710,.714],[.666,.666,.686]], strict=True):
        for x,v in zip(triple,ref,strict=True):
            close(x,v,.0005)
    for triple, ref in zip(out["graph"], [[.809,.853,2.382],[.685,.749,.680],[.617,.694,.613]], strict=True):
        for x,v in zip(triple,ref,strict=True):
            close(x,v,.0005)
    return out


def rows(i):
    with (HERE/CONTROLS[i]).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def task_scores(i, value, metric=None):
    out = defaultdict(dict)
    for r in rows(i):
        if metric is not None and r["metric"] != metric:
            continue
        dest = out[r["model"]]
        t = int(r["task"])
        require(t not in dest, (r["model"],t))
        dest[t] = float(r[value])
    require(out and all(set(d)==set(range(256)) for d in out.values()), "task coverage")
    return {name:fmean(d.values()) for name,d in out.items()}


def retraining():
    a = task_scores(0, "nmse")
    summary = read(HERE / CONTROLS[1])
    for model, score in a.items():
        close(score, summary["test"][model]["nmse"], 1e-10)
    def pool(key, data=a):
        return fmean(data[f"{s}_{key}"] for s in (1218101,1218102))
    pca = [pool(k) for k in ("anchor_Full","anchor_Reset","free_Reset")]
    for x,v in zip(pca,[.16916,.25312,.23389],strict=True):
        close(x,v,5.1e-6)
    for seed in (1218101,1218102):
        gap, lo, hi = summary["comparisons"][f"{seed}_anchor_Full"]["anchor"]
        close(gap, a[f"{seed}_anchor_Reset"] - a[f"{seed}_anchor_Full"], 1e-10)
        require(0 < lo < gap < hi, ("paired PCA interval", seed))
    timings = [pool(k, {m:r["ms_per_task"] for m,r in summary["test"].items()})
               for k in ("anchor_Full","anchor_Reset")]
    for x,v in zip(timings,[11.47,11.39],strict=True):
        close(x,v,.005)
    counts = [sum(summary["train"][f"{s}_{arm}_Full"]["pooled"]["gt1"] for s in (1218101,1218102))
              for arm in ("native","anchor")]
    require(counts == [754,10], counts)
    amp = task_scores(2, "value", "amp")
    cls = task_scores(3, "accuracy")
    def means(d, space):
        return [fmean(d[f"{space}_{kind}_{s}"] for s in (1218301,1218302)) for kind in ("Full","Reset","Ridge")]
    amplitude = [means(amp, space) for space in ("raw", "white")]
    for x,v in zip(sum(amplitude, []),[.00196,.01818,.01936,.00147,.07967,.05854],strict=True):
        close(x,v,5.1e-6)
    acc = means(cls,"raw")+[cls["raw_linear"]]
    for x,v in zip(acc,[.7288,.7165,.7450,.7579],strict=True):
        close(x,v,.00005)
    geom = [median(float(r["value"]) for r in rows(2) if r["metric"]=="condition"
                   and r["model"]==space+"_geometry") for space in ("raw","white")]
    for x,v in zip(geom,[243.36,31.82],strict=True):
        close(x,v,.005)
    tail = []
    for space in ("raw", "white"):
        col = {int(r["task"]):float(r["value"]) for r in rows(2)
               if r["metric"]=="amp" and r["model"]==space+"_Full_1218301"}
        tail.append(col[234]/sum(col.values()))
    close(tail[0], .908, .0005)
    close(tail[1], .873, .0005)
    dct = {}
    source = rows(4)
    for arm, ref in zip(("Full","FullToShared","FullToReset","Shared","Dynamic","MultiClosed"),
                        (.64852,.64646,.64659,.64977,.64210,.69263),strict=True):
        records = [r for r in source if r["arm"]==arm and r["init"]!="avg" and r["seed"]!="avg"]
        require(len(records)==(2 if arm=="MultiClosed" else 4) and
                all(float(r["n"])==16961 for r in records),arm)
        score = fmean(float(r["bits"]) for r in records)
        close(score, float(one(source,arm=arm,seed="avg",init="avg")["bits"]),1e-10)
        close(score,ref,5.1e-6)
        dct[arm]=score
    return dict(pca=pca, milliseconds=timings, over_one=counts, resnet_amplitude=amplitude,
                condition=geom, resnet_accuracy=acc, resnet_task234_share=tail, dct_bits=dct)


def main():
    result=base_checks()
    result["R5"]=routing()
    result["hashes"]=control_hashes()
    result["controls"]=retraining()
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
