"""Run the eight CPU checks documented in README.md, including release hashes."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "geometry_credit"
# Some standalone audit scripts create a new score file when one is missing.
# Require the published evidence before starting any of them.
REQUIRED = (
    "observation_scale/evidence/audit.json",
    "observation_scale/evidence/post.json",
    "posterior_credit/evidence/audit.json",
    "posterior_credit/evidence/tasks_8.npz",
    "posterior_credit/evidence/tasks_12.npz",
    "selection_geometry/evidence/audit.json",
    "paper_sync.json",
)
CHECKS = (
    ("verify.py",),
    ("audit_routes.py",),
    ("check_requirements.py",),
    ("observation_scale/audit.py",),
    ("posterior_credit/audit.py",),
    ("selection_geometry/audit.py",),
    ("cv_pretrained/bundle.py",),
    ("check_paper_sync.py", "paper_claude"),
)


def main():
    if not __debug__:
        sys.exit("Run Python without -O or PYTHONOPTIMIZE so all checks are active.")
    for name in REQUIRED:
        if not (STUDIES / name).is_file():
            sys.exit(f"Missing geometry_credit/{name}. Check the README checkout instructions.")
    for step, (script, *args) in enumerate(CHECKS, 1):
        print(f"[{step}/{len(CHECKS)}] {script}", flush=True)
        result = subprocess.run(
            [sys.executable, "-B", str(STUDIES / script), *args],
            cwd=ROOT, stdout=subprocess.PIPE,
        )
        if result.returncode:
            sys.stdout.buffer.write(result.stdout)
            sys.exit(f"Failed: {script} (exit {result.returncode})")
        if script == "check_paper_sync.py":
            report = json.loads(result.stdout)
            expected = json.loads((STUDIES / "paper_sync.json").read_bytes())
            if report != expected:
                keys = sorted(k for k in report.keys() | expected.keys()
                              if report.get(k) != expected.get(k))
                sys.exit(f"Mismatch against published paper_sync.json: {keys}. "
                         "Check the original PDF, TeX and archive before rebuilding.")
            values = report["original_values"] + report["paired_values"]
            print(f'PASS {step}/{len(CHECKS)} | {report["pages"]} pages | '
                  f'{values} table values | {report["archive_files"]} ZIP entries')


if __name__ == "__main__":
    main()
