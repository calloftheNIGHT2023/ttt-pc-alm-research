"""Read-only reconciliation of the six-requirement manuscript and its evidence.

Run after compilation, in addition to the six numerical audits. No training, TeX
invocation, network access or writes. Requires pypdf for PDF link inspection.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
STUDIES = ("observation_scale", "posterior_credit", "selection_geometry")
ROOT = "supplementary_code/"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_archive(paper, archive):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and z.testzip() is None, "ZIP integrity")
        require(all(k.startswith(ROOT) and ".." not in k.split("/") for k in names), "ZIP paths")
        for rel in ("tables/table_real.json", "tables/table_real.tex",
                    "geometry_credit/evidence.json", "geometry_credit/requirements_checks.json",
                    "scripts/make_geometry_credit.py", "scripts/make_table_real.py", "scripts/make_figures_claude.py"):
            require(z.read(ROOT + rel) == (paper / rel).read_bytes(), rel)
        for name in ("fig_mechanisms", "fig_controlled", "fig_geometry_credit", "fig_real"):
            rel = f"figures/{name}.pdf"
            require(z.read(ROOT + rel) == (paper / rel).read_bytes(), rel)
        matched = 0
        for study in STUDIES:
            folder = HERE / study
            sources = [*folder.glob("*.md"), *folder.glob("*.py")]
            data = [f for f in (folder / "evidence").rglob("*")
                    if f.is_file() and f.suffix in {".json", ".txt", ".npy", ".npz"}
                    and not (study == STUDIES[0] and f.parent.name == "predictions")]
            prefix = ROOT + "geometry_credit/" + study + "/"
            required = {prefix + f.relative_to(folder).as_posix(): f for f in sources + data}
            require(set(required) == {n for n in names if n.startswith(prefix)}, study + " file list")
            for key, f in required.items():
                require(z.read(key) == f.read_bytes(), key)
                matched += 1
        for f in ("verify.py", "audit_routes.py", "check_requirements.py", "evidence.json",
                  "requirements_checks.json"):
            require(z.read(ROOT + "geometry_credit/" + f) == (HERE / f).read_bytes(), f)
        return len(names), matched


def data_rows(tex):
    rows = []
    for line in tex.splitlines():
        if line.endswith(r"\\") and "&" in line and re.search(r"\.\d{3}", line):
            rows.append([re.sub(r"\\textbf\{([^}]*)\}", r"\1", t.strip()) for t in line[:-2].split("&")])
    return rows


def check_tables(paper, tex):
    main = json.loads((paper / "tables/table_real.json").read_bytes())
    rows = data_rows((paper / "tables/table_real.tex").read_text(encoding="utf8"))
    require(len(rows) == len(main) == 7 and all(len(row) == 11 for row in rows), "Table 1 shape")
    require([r[0] for r in rows] == list(main), "Table 1 row labels")
    for k, *vals in rows:
        require(vals == [f"{v:.3f}" for v in main[k]], "Table 1 " + k)

    def fmt(x, n=5):
        return "--" if x is None else f"{x:.{n}f}".removeprefix("0")

    scale, pool, route = [json.loads((HERE / d / "evidence/audit.json").read_bytes()) for d in STUDIES]
    expected = {"scale": [], "pool": [], "routes": []}
    for n in (72, 192):
        for feature, title in (("gaussian", "Gaussian"), ("resnet", "ResNet-50")):
            m = scale["results"][f"{feature}_{n}_5_inner"]["metrics"]
            values = m["mae"][1:] + m["excess_routed"][1:]
            expected["scale"].append([title, str(n)] + [fmt(x) for x in values])
    for arm in ("Reset", "Fixed", "Adaptive", "Dynamic", "Kernel"):
        vals = [fmt(pool[n]["means"].get(arm + suffix))
                for n in ("8", "12") for suffix in ("", "_best", "_restricted")]
        expected["pool"].append([arm, *vals, fmt(pool["8"]["ms"][arm], 4)])
    for task in ("words", "molecules", "images"):
        for sp in ("base", "metric"):
            m = route[task][sp]["means"]
            vals = [fmt(m[k], 4) for k in ("constant", "A", "B", "fixed", "select", "average", "blend")]
            header = [task.title(), "Original"] if sp == "base" else ["", "Scaled"]
            expected["routes"].append([*header, *vals, fmt(m["flip"], 3) if sp == "metric" else "--"])
    count = 0
    for name, truth in expected.items():
        body = tex.split(r"\label{tab:" + name + "}", 1)[1].split(r"\end{table}", 1)[0]
        actual = data_rows(body)
        require(len(actual) == len(truth), "missing rows " + name)
        for row, exp in zip(actual, truth):
            require(row == exp, f"{name} row {row} differs from {exp}")
            count += sum(x.startswith(".") for x in exp)
    return rows, expected, count


def check_pdf_tables(pdf, pages, original, expected):
    """Detect stale PDF exports even if all source and ZIP comparisons pass."""
    groups = {1: original, 4: expected["scale"], 5: expected["pool"], 6: expected["routes"]}
    for n, rows in groups.items():
        body = pdf.pages[pages[f"table.{n}"] - 1].extract_text()
        compact = re.sub(r"\s+", "", body).replace("\u2013", "--")
        cursor = 0
        for row in rows:
            rowtext = re.sub(r"\s+", "", "".join(row).replace(r"\quad", ""))
            pos = compact.find(rowtext, cursor)
            require(pos >= 0, f"PDF Table {n} stale or unreadable at {row[0:2]}")
            cursor = pos + len(rowtext)


def check_document(paper, tex, original, expected):
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    require(len(labels) == len(set(labels)), "duplicate labels")
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    require(refs <= set(labels), f"unknown labels {refs - set(labels)}")
    keys = {v.strip() for group in re.findall(r"\\cite\w*(?:\[[^]]*\])*\{([^}]+)\}", tex)
            for v in group.split(",")}
    pdf = PdfReader(paper / "main.pdf")
    named = pdf.named_destinations
    pages = {k: pdf.get_destination_page_number(v) + 1 for k, v in named.items()}
    require(all("cite." + k in pages for k in keys), "missing PDF bibliography destinations")
    require(pages["section.7"] == 9 and pages["appendix.A"] == 11 and
            all(pages["cite." + k] == 10 for k in keys), "body/reference boundary")
    require([pages[f"table.{i}"] for i in (4, 5, 6)] == [pages[f"subsection.E.{i}"] for i in (1, 2, 3)],
            "Table outside corresponding section")
    check_pdf_tables(pdf, pages, original, expected)
    links = 0
    destinations = set()
    for j, page in enumerate(pdf.pages, 1):
        text = page.extract_text()
        require(not any(t in text for t in ("??", "[?]", "(?)", "\ufffd", "TODO", "@ROWS@", "@DROWS@")),
                f"unresolved marker on page {j}")
        for ref in (page["/Annots"] if "/Annots" in page else []):
            annot = ref.get_object()
            action = annot["/A"] if "/A" in annot else {}
            if action.get("/S") == "/GoTo":
                dest = action["/D"]
                require(dest in pages, f"dangling link on page {j}: {dest}")
                links += 1
                destinations.add(dest)
    require({"cite." + k for k in keys} <= destinations, "citation without a live PDF link")
    return dict(pages=len(pdf.pages), source_labels=len(labels), citation_keys=len(keys),
                internal_links=links, appendix_tables=[pages[f"table.{i}"] for i in (4, 5, 6)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path, help="Current paper_claude directory")
    paper = parser.parse_args().paper.resolve()
    tex = (paper / "main.tex").read_text(encoding="utf8")
    archive = paper / "supplementary_code_anonymized.zip"
    files, matched = check_archive(paper, archive)
    rows, expected, paired = check_tables(paper, tex)
    report = check_document(paper, tex, rows, expected)
    report.update(original_values=sum(len(row) - 1 for row in rows), paired_values=paired, archive_files=files,
                  paired_files=matched, sha256={p.name: digest(p) for p in (paper / "main.tex", paper / "main.pdf", archive)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
