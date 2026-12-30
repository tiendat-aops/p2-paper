"""Export an anonymous TeX project, rebuild it, and compare the rendered pages."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import re, subprocess, shutil, sys

root = Path(__file__).resolve().parent
out = Path(
    sys.argv[1] if len(sys.argv) > 1 else "../paper-brainstorm/output/pdf"
).resolve()
out.mkdir(exist_ok=True, parents=True)
name = "P2_ACL_2027_ARR"
paths = [
    "main.tex",
    "opening.tex",
    "theory.tex",
    "protocol.tex",
    "results.tex",
    "support.tex",
    "appendix.tex",
    "acl.sty",
    "acl_natbib.bst",
]
text = "\n".join((root / x).read_text() for x in paths[:7])
paths += re.findall(r"\\includegraphics\[[^]]+\]\{(figures/v13/[^}]+)\}", text)
paths += [s + ".tex" for s in re.findall(r"\\input\{(tables/v13/[^}]+)\}", text)]
cites = {
    k.strip()
    for raw in re.findall(r"\\cite[pt]\{([^}]+)\}", text)
    for k in raw.split(",")
}
entries = re.split("(?m)(?=^@)", (root / "references.bib").read_text())
bib = (
    "\n".join(
        e.strip()
        for e in entries
        if e.startswith("@") and e.split("{", 1)[1].split(",", 1)[0] in cites
    )
    + "\n"
)
assert len(cites) == bib.count("@") and len(set(paths)) == 29
sources = {file: (root / file).read_bytes() for file in paths}
sources["references.bib"] = bib.encode()
for file, value in sources.items():
    if not file.endswith(".pdf"):
        for token in [
            b"datnt",
            b"10.180.",
            b"/Users/",
            b"/Volumes/",
            b"exouser",
            b"roboticslab",
            b"/home/",
        ]:
            assert token not in value, file


def run(cmd, cwd):
    return subprocess.check_output(cmd, cwd=cwd, stderr=subprocess.STDOUT)


def check(pdf):
    import hashlib

    folder = pdf.parent
    info = run(["pdfinfo", pdf.name], folder).decode()
    count = int(re.search(r"Pages:\s+(\d+)", info)[1])
    fonts = run(["pdffonts", pdf.name], folder).decode().splitlines()[2:]
    assert all(
        "Type 3" not in x
        and re.search(r"\byes\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+$", x)
        for x in fonts
    )
    lines = run(["pdftotext", "-layout", pdf.name, "-"], folder).decode()
    assert "??" not in lines and "\ufffd" not in lines
    assert "(A4)" in info and "Anonymous ACL submission" in lines
    body = lines.split("Limitations")[0]
    n = body.count("\f") + 1
    assert n <= 8 and "Conclusion" in body
    for log in ("main.log", "main.blg"):
        assert not re.search(
            "Overfull|undefined|multiply defined|There (was|were).*error|Illegal,",
            (folder / log).read_text(errors="replace"),
            re.I,
        )
    print(
        n,
        "content pages,",
        count,
        "total,",
        len(fonts),
        "embedded font entries,",
        len(cites),
        "references",
    )
    return (
        lines,
        hashlib.sha256(
            run(["pdftoppm", "-scale-to", "850", pdf.name], folder)
        ).hexdigest(),
    )


with TemporaryDirectory() as td:
    folder = Path(td)
    archive = folder / (name + "_LaTeX.zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for file, value in sorted(sources.items()):
            item = ZipInfo(file)
            item.compress_type = ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            z.writestr(item, value)
    with ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(folder)
    try:
        run(["tectonic", "--keep-logs", "main.tex"], folder)
    except subprocess.CalledProcessError as exc:
        print(exc.output.decode(errors="replace")[-1500:])
        raise
    assert check(root / "main.pdf") == check(folder / "main.pdf")
    shutil.copyfile(archive, out / archive.name)
    shutil.copyfile(root / "main.pdf", out / (name + ".pdf"))
    print(
        "PASS: anonymous TeX archive rebuilt independently, identical text and rendered pages"
    )
