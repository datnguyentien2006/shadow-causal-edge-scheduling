"""Phase 6B Step 2: package EN/VI research reports as Overleaf zips.

Builds (from on-disk trees, exact filenames preserved):
  research_report/research_report_en_overleaf.zip
    main_en.tex, references.bib, figures/*.pdf (7), tables/*.tex (5)
  research_report/research_report_vi_overleaf.zip
    main_vi.tex, references.bib, figures/*.pdf (7), tables/*.tex (5)
No PNGs, no scripts. Main document keeps its original name (main_en.tex /
main_vi.tex) — set it as the main document in Overleaf after upload.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RR = ROOT / "research_report"


def build(lang, main_name, zip_name):
    root = RR / lang
    members = []  # (arcname, path)
    members.append((main_name, root / main_name))
    members.append(("references.bib", root / "references.bib"))
    for p in sorted((root / "figures").glob("*.pdf")):
        members.append((f"figures/{p.name}", p))
    for p in sorted((root / "tables").glob("*.tex")):
        members.append((f"tables/{p.name}", p))
    missing = [a for a, p in members if not p.exists()]
    if missing:
        print(f"{zip_name}: MISSING {missing}")
        return 1
    out = RR / zip_name
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, p in members:
            zf.write(p, arcname=arc)
    print(f"{out.relative_to(ROOT)}: {len(members)} members, {out.stat().st_size} bytes")
    with zipfile.ZipFile(out) as zf:
        for info in zf.infolist():
            print(f"  {info.filename} {info.file_size}")
    return 0


def main():
    rc = 0
    rc |= build("en", "main_en.tex", "research_report_en_overleaf.zip")
    rc |= build("vi", "main_vi.tex", "research_report_vi_overleaf.zip")
    return rc


if __name__ == "__main__":
    sys.exit(main())