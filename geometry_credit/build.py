"""Build and verify a local artifact from the preexisting experiment archive and paper files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from check_requirements import CONTROLS, control_hashes

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
ROOT = "supplementary_code/"
README = """# Six requirements for test-time self-iteration

Use Python 3.10+, numpy, scipy and matplotlib. Run from this directory.

    python geometry_credit/verify.py
    python geometry_credit/audit_routes.py
    python geometry_credit/check_requirements.py
    python geometry_credit/observation_scale/audit.py
    python geometry_credit/posterior_credit/audit.py
    python geometry_credit/selection_geometry/audit.py
    python scripts/make_table_real.py
    python scripts/make_figures_claude.py
    python scripts/make_geometry_credit.py

The first command uses exact fractions. The second reads only held-out per-sequence scores.
The third recomputes diagnostic values for the six questions. It uses the archived q1,
q2 and q3 runs, selection scores and additional controls. The next three audit scripts
check the supplementary paired studies. The first uses per-task metrics and stored swaps.
The second recomputes validation choices, test predictions and exact posterior means.
The third replays folds and refits from the stored pair differences. The full raw image,
word and molecule data and the large observation-scale tensors are excluded. Fresh
training and original data preparation require additional local files and PyTorch.
The last three commands
generate the held-out table and four figures from the included data.

R1 observation consistency uses q2 m3 and q1 r1. R2 dual relaxation uses the exact
witness, q2 results_b_m4 and the PCA Full/Reset control. R3 uses q1 r3 ratios to an
independent oracle magnitude residual, not to the signed sensor variance. R4 separates
search and averaging in q1 r4 and q3 c2 and checks the DCT readout. R5 compares r19
and r20 routes with each member. R6 uses q2 m1, q3 c1 and ResNet-50 controls.
Two legacy theory fields were Monte Carlo estimates. The scripts compute the Gaussian
floor and norm from the closed forms. The Q1 inversion and residual experiments start
at the true parameter and use known noise for the soft target. These are diagnostics.

The additional CSVs contain task scores for PCA measurements and ResNet-50 controls,
plus aggregate DCT scores per seed and schedule. They suffice for averaging and checking
the reported contrasts. They do not include the images or training checkpoints.
The independent-split bound does not extend to four-fold refitting.

The geometry and credit figure uses evidence.json, reduced from frozen batch metrics.
The source hashes, all fitted means, the original paired contrasts and the restricted-memory
control are included. The archive does not include the full image library, raw trajectory
tensors or weights needed to repeat training or bootstrap the image runs from scratch.
The results directory holds the earlier experiments. The historical GD identifier ending
in 'official' denotes a task-specific one-pass gradient update. The trained full TTT-MLP
was not evaluated in the reported comparison. Old routing counts combining both splits
must not be read as held-out frequencies. The included training code separates them.
The escape_witness directory and requirements.txt are retained as historical materials.
They are not needed for the checks or figure scripts. The Python line in the historical
environment list refers to the interpreter, not to an installable pip dependency.
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(paper, install):
    original = paper / "supplementary_code_anonymized.zip"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "supplementary_code"
        with zipfile.ZipFile(original) as previous:
            for member in previous.namelist():
                if not member.startswith((ROOT+"results/", ROOT+"code/", ROOT+"escape_witness/", ROOT+"requirements.txt")) or member.endswith("/"):
                    continue
                f = (root / member[len(ROOT):]).resolve()
                if not f.is_relative_to(root.resolve()):
                    raise ValueError(member)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(previous.read(member))
        (root / "README.md").write_text(README, encoding="utf-8")
        for d in ["geometry_credit", "scripts", "figures", "tables"]:
            (root / d).mkdir()
        for file in ["verify.py", "audit_routes.py", "check_requirements.py", "evidence.json"]:
            shutil.copyfile(SRC / file, root / "geometry_credit" / file)
        # Copy only audited scores. Rebuild subset indexes for the portable artifact.
        hashes = control_hashes()
        subsets = {}
        for rel in CONTROLS:
            dest = root / "geometry_credit" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SRC / rel, dest)
            group, key = rel.split("/evidence/")
            subsets.setdefault(group, {})[key] = hashes[rel]
        for group, mapping in subsets.items():
            index = root / "geometry_credit" / group / "evidence" / "index.json"
            index.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
        for file in ["analyze_chain_closure.py", "exp_real_ttt.py"]:
            shutil.copyfile(REPO / "work" / "lifted_credit" / file, root / "code" / file)
        # Restore the previously missing second historical 32-start run without local paths.
        extra = Path("r23_cv_R32_s1")
        (root / "results" / extra).mkdir(exist_ok=True)
        for f in ["args.json", "results.json"]:
            obj = json.loads((REPO / "results" / "lifted_credit" / extra / f).read_bytes())
            if f == "args.json":
                obj["out"] = "results/" + str(extra)
            (root / "results" / extra / f).write_text(json.dumps(obj, indent=1), encoding="utf-8")
        scripts = ["make_table_real.py", "make_figures_claude.py", "make_geometry_credit.py"]
        for f in scripts:
            shutil.copyfile(paper / "scripts" / f, root / "scripts" / f)
        env = os.environ.copy()
        env.pop("TTT_RESULTS", None)
        for f in ["geometry_credit/verify.py", "geometry_credit/audit_routes.py"] + ["scripts/"+k for k in scripts]:
            subprocess.run([sys.executable, "-B", f], cwd=root, env=env, check=True)
        audit = subprocess.check_output([sys.executable, "-B", "geometry_credit/check_requirements.py"],
                                        cwd=root, env=env)
        summary = json.loads(audit)
        if summary != json.loads((SRC / "requirements_checks.json").read_bytes()):
            raise ValueError("portable checks differ from the repository")
        (root / "geometry_credit/requirements_checks.json").write_bytes(audit)
        for name in ("observation_scale", "posterior_credit", "selection_geometry"):
            source = SRC / name
            bundle = root / "geometry_credit" / name
            inputs = [*source.glob("*.py"), *source.glob("*.md")]
            inputs += [p for p in (source / "evidence").rglob("*")
                       if p.is_file() and p.suffix in {".json", ".txt", ".npy", ".npz"}
                       and not (name == "observation_scale" and p.parent.name == "predictions")]
            for path in inputs:
                dest = bundle / path.relative_to(source)
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, dest)
            subprocess.run([sys.executable, "-B", str(bundle / "audit.py")],
                           cwd=root, env=env, check=True)
        table = json.loads((root / "tables" / "table_real.json").read_bytes())
        old = json.loads((paper / "tables" / "table_real.json").read_bytes())
        if len(table) != 7 or any(len(row) != 10 or None in row for row in table.values()):
            raise ValueError("incomplete results")
        if table != old:
            raise ValueError("held-out numbers changed")
        archive = Path(tmp) / "supplementary.zip"
        files = sorted(p for p in root.rglob("*") if p.is_file())
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as out:
            for path in files:
                data = path.read_bytes()
                if any(s in data.lower() for s in (b"callofthenight", b"c:\\users\\", b"c:/users/")):
                    raise ValueError("Check personal path in " + str(path.relative_to(root)))
                info = zipfile.ZipInfo(ROOT+path.relative_to(root).as_posix(), (2026, 1, 1, 0, 0, 0))
                out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(archive) as out:
            if out.testzip() is not None or len(out.namelist()) != len(files):
                raise ValueError("failed archive integrity check")
        print("Checked", len(files), "files, 70 held-out values unchanged. SHA256", digest(archive.read_bytes()))
        if install:
            for d in ("tables", "figures", "geometry_credit"):
                (paper / d).mkdir(exist_ok=True)
                for f in (root / d).iterdir():
                    if d != "geometry_credit" or f.name in {"evidence.json", "requirements_checks.json"}:
                        shutil.copyfile(f, paper / d / f.name)
            shutil.copyfile(archive, original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paper", type=Path)
    parser.add_argument("--install", action="store_true", help="Update local paper assets after checks")
    args = parser.parse_args()
    build(args.paper.resolve(), args.install)
