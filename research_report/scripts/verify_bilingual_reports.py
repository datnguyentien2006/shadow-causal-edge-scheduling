"""Phase 6B Step 2: bilingual (EN/VI) research-report verifier.

Sections (each printed PASS/FAIL; exit nonzero on any defect):
 0. Paper verifier subprocess (paper/scripts/verify_paper_numbers.py, read-only).
 1. NUMERIC PARITY: canonical claim tokens present with identical displayed
    values in BOTH en/vi main docs; body float-token multiset parity en vs vi
    (vi decimal commas normalized to dots; vi thousands dots excluded);
    per-table float-token multiset parity tab1..tab5.
 2. LATEX/OVERLEAF integrity per tree: UTF-8, brace balance, begin/end balance,
    vi preamble checks (T5 fontenc, babel vietnamese, hyperref unicode,
    algorithm2e after babel, \\SetAlgorithmName{Thuật toán}), ref->label,
    cite<->bib (13 entries), includegraphics existence (7), input existence (5).
 3. FREEZE GUARD: on-disk SHA256 rehash of models/param_edge_*.json vs manifest
    hashes.before; paper/ baseline hashes recorded on first run into
    paper_freeze_baseline.json (sha256+size+mtime_ns for main.tex,
    references.bib, verified_metrics_manifest.json; size+mtime_ns for report.pdf)
    and compared thereafter.
This script only reads research_report/, paper/, models/ (plus writes the
freeze baseline JSON next to itself on first run).
"""
import unicodedata
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RR = ROOT / "research_report"
PAPER = ROOT / "paper"
BASELINE = Path(__file__).resolve().parent / "paper_freeze_baseline.json"

FLOAT_DOT_RE = re.compile(r"(?<![\d.])\d+\.\d+(?![\d])")
COMMA_DEC_RE = re.compile(r"(?<![\d.,])\d+,\d+(?![\d])")
THOUSANDS_DOT_RE = re.compile(r"^\d{1,3}\.\d{3}$")


def strip_comments(text):
    out = []
    for line in text.splitlines():
        buf = []
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            buf.append(line[i])
            i += 1
        out.append("".join(buf))
    return "\n".join(out)


def blank_args(text):
    return re.sub(r"\\(?:includegraphics|input|label|ref|cite|bibliography|eqref|autoref|cref|Cref)"
                  r"(\[[^\]]*\])?\{[^}]*\}", "", text)


def cleaned(text):
    return blank_args(strip_comments(text))


def body_of(text):
    i = text.find("\\begin{document}")
    return text[i:] if i >= 0 else text


def float_tokens(text, lang, body_only=False):
    """Normalized float tokens: vi decimal commas -> dots; vi thousands dots excluded."""
    t = body_of(text) if body_only else text
    t = cleaned(t)
    toks = [m.group(0) for m in FLOAT_DOT_RE.finditer(t)]
    if lang == "vi":
        toks = [x for x in toks if not THOUSANDS_DOT_RE.match(x)]
        toks += [m.group(0).replace(",", ".") for m in COMMA_DEC_RE.finditer(t)]
    return toks


def vi_normalized(text):
    """VI text with decimal commas converted to dots (for claim-token search)."""
    return COMMA_DEC_RE.sub(lambda m: m.group(0).replace(",", "."), cleaned(body_of(text)))


# Canonical claims: (id, dot-form regex). Present in BOTH mains with identical
# displayed token sets required; absent-in-both is reported as a defect too
# (claim missing from the reports), distinguished in the report line.
CLAIMS = [
    ("cut39", r"(?<![\d\-.])39\.0(?!\d)"),
    ("val20", r"(?<![\d\-.])20\.1(?!\d)"),
    ("c2pooled538", r"-?53\.8(?!\d)"),
    ("c2N64_605", r"-?60\.5(?!\d)"),
    ("c2N100_646", r"-?64\.6(?!\d)"),
    ("c2iot_969", r"-?96\.9(?!\d)"),
    ("meanabs", r"0\.7584(?!\d)|(?<![\d.])0\.76(?!\d)"),
    ("pearson", r"0\.9992(?!\d)|0\.999196(?!\d)"),
    ("spearman", r"0\.9979(?!\d)"),
    ("argmin9933", r"99\.33(?!\d)"),
    ("argmin980", r"98\.0(?!\d)"),
    ("lat1496", r"149\.6(?!\d)"),
    ("pooledRLA", r"36\.27(?!\d)"),
    ("pooledRLB", r"42\.13(?!\d)"),
    ("pooledFixedB", r"40\.71(?!\d)"),
    ("pooledDPPc2B", r"41\.58(?!\d)"),
    ("valRLB", r"47\.67(?!\d)"),
    ("valRLA", r"37\.99(?!\d)"),
    ("metaPPO6B", r"77\.77(?!\d)"),
    ("testN6B_RL", r"32\.43(?!\d)"),
    ("buf0_mlp", r"44\.27(?!\d)"),
    ("s2r_rho", r"0\.917(?!\d)"),
    ("s2r_tau", r"0\.780(?!\d)"),
    ("s2r_argmin79", r"7/9"),
]


def section(name, ok, detail=""):
    print(f"[{name}] {'PASS' if ok else 'FAIL'}" + (f" {detail}" if detail else ""))
    return ok


def main():
    defects = []
    trees = {}
    for lang, main_name in (("en", "main_en.tex"), ("vi", "main_vi.tex")):
        root = RR / lang
        main_p = root / main_name
        if not main_p.exists():
            defects.append(f"{lang}: main doc missing: {main_p}")
            continue
        trees[lang] = {
            "root": root, "main": main_p, "main_text": main_p.read_text(encoding="utf-8"),
            "bib": root / "references.bib",
            "tables": sorted((root / "tables").glob("*.tex")),
            "figs": sorted((root / "figures").glob("*.pdf")),
        }
    if len(trees) < 2:
        print("verify_bilingual_reports: FAIL (tree missing)")
        return 1

    # ---- Section 0: paper verifier subprocess (read-only reuse) ----
    paper_script = PAPER / "scripts" / "verify_paper_numbers.py"
    try:
        cp = subprocess.run([sys.executable, str(paper_script)], cwd=str(ROOT),
                            capture_output=True, text=True, timeout=900)
        last = (cp.stdout.strip().splitlines() or [""])[-1]
        ok0 = cp.returncode == 0
        if not ok0:
            defects.append(f"paper verifier subprocess rc={cp.returncode}: {last}")
        section("0 paper-verifier-subprocess", ok0, f"rc={cp.returncode} {last}")
    except Exception as exc:
        defects.append(f"paper verifier subprocess error: {type(exc).__name__}: {exc}")
        section("0 paper-verifier-subprocess", False, str(exc))

    # ---- Section 1a: canonical claims in both mains ----
    en_norm = cleaned(body_of(trees["en"]["main_text"]))
    vi_norm = vi_normalized(trees["vi"]["main_text"])
    claim_bad = 0
    for cid, pat in CLAIMS:
        en_hits = sorted(set(re.findall(pat, en_norm)))
        # findall with groups returns tuples for alternations; flatten
        en_hits = sorted({h if isinstance(h, str) else "".join(h) for h in re.findall(f"({pat})", en_norm)})
        vi_hits = sorted({h if isinstance(h, str) else "".join(h) for h in re.findall(f"({pat})", vi_norm)})
        if en_hits and en_hits == vi_hits:
            print(f"  CLAIM {cid}: PASS en={en_hits} vi={vi_hits}")
        elif not en_hits and not vi_hits:
            claim_bad += 1
            defects.append(f"CLAIM {cid}: ABSENT-BOTH (expected present in both mains)")
            print(f"  CLAIM {cid}: FAIL absent-both")
        else:
            claim_bad += 1
            defects.append(f"CLAIM {cid}: mismatch en={en_hits} vi={vi_hits}")
            print(f"  CLAIM {cid}: FAIL en={en_hits} vi={vi_hits}")
    section("1a canonical-claims", claim_bad == 0, f"mismatches={claim_bad}/{len(CLAIMS)}")

    # ---- Section 1b: main-doc float multiset parity (body only) ----
    en_toks = float_tokens(trees["en"]["main_text"], "en", body_only=True)
    vi_toks = float_tokens(trees["vi"]["main_text"], "vi", body_only=True)
    ce, cv = Counter(en_toks), Counter(vi_toks)
    diffs = []
    for k in sorted(set(ce) | set(cv)):
        if ce[k] != cv[k]:
            diffs.append(f"{k}(en{ce[k]}-vi{cv[k]})")
    ok1b = not diffs
    if not ok1b:
        defects.append(f"main float multiset diff ({len(diffs)} tokens): " + ", ".join(diffs))
    section("1b main-float-multiset", ok1b, f"en={len(en_toks)} vi={len(vi_toks)} diff_tokens={len(diffs)}")
    if diffs:
        print("  residual diff: " + ", ".join(diffs))

    # ---- Section 1c: per-table float multiset parity ----
    tab_bad = 0
    en_tabs = {p.name.split("_")[0]: p for p in trees["en"]["tables"]}
    vi_tabs = {p.name.split("_")[0]: p for p in trees["vi"]["tables"]}
    for key in sorted(set(en_tabs) & set(vi_tabs)):
        et = float_tokens(en_tabs[key].read_text(encoding="utf-8"), "en")
        vt = float_tokens(vi_tabs[key].read_text(encoding="utf-8"), "vi")
        ce2, cv2 = Counter(et), Counter(vt)
        d = [f"{k}(en{ce2[k]}-vi{cv2[k]})" for k in sorted(set(ce2) | set(cv2)) if ce2[k] != cv2[k]]
        if d:
            tab_bad += 1
            defects.append(f"{key} table float diff: " + ", ".join(d))
            print(f"  TABLE {key}: FAIL diff={d}")
        else:
            print(f"  TABLE {key}: PASS tokens={len(et)}")
    section("1c table-float-parity", tab_bad == 0, f"mismatched_tables={tab_bad}")

    # ---- Section 2: LaTeX/Overleaf integrity per tree ----
    for lang in ("en", "vi"):
        tr = trees[lang]
        root = tr["root"]
        all_tex = [tr["main"]] + tr["tables"]
        # UTF-8 + braces + env balance
        for p in all_tex + [tr["bib"]]:
            raw = p.read_bytes()
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                defects.append(f"{lang}/{p.name}: invalid UTF-8: {exc}")
                continue
            if p.suffix == ".tex":
                t = strip_comments(txt).replace("\\{", "").replace("\\}", "")
                if t.count("{") != t.count("}"):
                    defects.append(f"{lang}/{p.name}: brace imbalance open={t.count('{')} close={t.count('}')}")
                begins = Counter(re.findall(r"\\begin\{([^}]+)\}", t))
                ends = Counter(re.findall(r"\\end\{([^}]+)\}", t))
                if begins != ends:
                    defects.append(f"{lang}/{p.name}: begin/end mismatch begin={dict(begins)} end={dict(ends)}")
        # refs / labels
        full = "\n".join(strip_comments(p.read_text(encoding="utf-8")) for p in all_tex)
        labels = set(re.findall(r"\\label\{([^}]+)\}", full))
        refs = {r.strip() for grp in re.findall(r"\\(?:ref|eqref|autoref|cref|Cref)\{([^}]+)\}", full)
                for r in grp.split(",")}
        undef = sorted(refs - labels)
        for u in undef:
            defects.append(f"{lang}: undefined ref {u}")
        # cites / bib
        bib_text = tr["bib"].read_text(encoding="utf-8") if tr["bib"].exists() else ""
        bibkeys = re.findall(r"@\w+\{([^,\s]+)", bib_text)
        cites = set()
        for grp in re.findall(r"\\cite[a-zA-Z]*(?:\[[^\]]*\]){0,2}\{([^}]+)\}", full):
            cites.update(k.strip() for k in grp.split(",") if k.strip())
        for c in sorted(cites - set(bibkeys)):
            defects.append(f"{lang}: cite without bib entry {c}")
        for k in sorted(set(bibkeys) - cites):
            defects.append(f"{lang}: bib entry never cited {k}")
        if len(bibkeys) != 13:
            defects.append(f"{lang}: bib entry count {len(bibkeys)} != 13")
        # includegraphics / inputs
        incs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", full)))
        missing_inc = [i for i in incs if not (root / i).exists()]
        for i in missing_inc:
            defects.append(f"{lang}: includegraphics missing {i}")
        inps = sorted(set(re.findall(r"\\input\{([^}]+)\}", full)))
        missing_inp = [i for i in inps if not (root / i).exists() and not (root / (i + ".tex")).exists()]
        for i in missing_inp:
            defects.append(f"{lang}: input missing {i}")
        print(f"  {lang}: labels={len(labels)} refs={len(refs)} undefined={len(undef)} "
              f"bib={len(bibkeys)} cites={len(cites)} uncited={len(set(bibkeys)-cites)} "
              f"includegraphics={len(incs)} missing={len(missing_inc)} inputs={len(inps)} missing={len(missing_inp)}")
        ok2 = not undef and len(bibkeys) == 13 and not (cites - set(bibkeys)) and not (set(bibkeys) - cites) \
            and not missing_inc and not missing_inp and len(incs) == 7 and len(inps) == 5
        section(f"2 latex-integrity[{lang}]", ok2,
                f"inc={len(incs)}/7 inp={len(inps)}/5 bib={len(bibkeys)}")
    # vi preamble specifics
    vi_text = trees["vi"]["main_text"]
    checks = []
    checks.append(("T5 fontenc", bool(re.search(r"\\usepackage\s*\[[^\]]*T5[^\]]*\]\s*\{fontenc\}", vi_text))))
    m_babel = re.search(r"\\usepackage\s*\[([^\]]*)\]\s*\{babel\}", vi_text)
    checks.append(("babel vietnamese", bool(m_babel and "vietnamese" in m_babel.group(1))
                   or "\\selectlanguage{vietnamese}" in vi_text))
    m_hyp = re.search(r"\\usepackage\s*\[([^\]]*)\]\s*\{hyperref\}", vi_text)
    checks.append(("hyperref unicode", bool(m_hyp and "unicode" in m_hyp.group(1))))
    i_babel = vi_text.find("{babel}")
    i_alg = vi_text.find("{algorithm2e}")
    checks.append(("algorithm2e after babel", 0 <= i_babel < i_alg))
    checks.append(("SetAlgorithmName Thuat-toan literal", "\\SetAlgorithmName{Thu\u1eadt to\u00e1n}" in unicodedata.normalize("NFC", vi_text)))
    for nm, okc in checks:
        if not okc:
            defects.append(f"vi preamble check failed: {nm}")
        print(f"  vi-preamble {nm}: {'PASS' if okc else 'FAIL'}")
    section("2b vi-preamble", all(c for _, c in checks))

    # ---- Section 3: freeze guard ----
    rehash_ok = True
    try:
        m = json.load(open(PAPER / "verified_metrics_manifest.json"))
        exp = m["hashes"]["before"]
        on_disk = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                   for f in sorted((ROOT / "models").glob("param_edge_*.json"))}
        mism = [k for k in sorted(set(on_disk) & set(exp)) if on_disk[k] != exp[k]]
        if set(on_disk) != set(exp) or mism:
            rehash_ok = False
            defects.append(f"freeze rehash: files disk={len(on_disk)} manifest={len(exp)} mismatches={mism}")
        print(f"  rehash: files={len(on_disk)} mismatches={len(mism)}")
    except Exception as exc:
        rehash_ok = False
        defects.append(f"freeze rehash error: {type(exc).__name__}: {exc}")
    section("3a model-rehash", rehash_ok)

    watch = {"paper/main.tex": PAPER / "main.tex",
             "paper/references.bib": PAPER / "references.bib",
             "paper/verified_metrics_manifest.json": PAPER / "verified_metrics_manifest.json"}
    cur = {}
    for rel, p in watch.items():
        st = p.stat()
        cur[rel] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    rp = ROOT / "report.pdf"
    if rp.exists():
        st = rp.stat()
        cur["report.pdf"] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if not BASELINE.exists():
        BASELINE.write_text(json.dumps(cur, indent=1, sort_keys=True), encoding="utf-8")
        print(f"  baseline recorded -> {BASELINE} (first run); freeze PASS by definition")
        baseline_note = "recorded"
        freeze_ok = True
    else:
        base = json.loads(BASELINE.read_text(encoding="utf-8"))
        freeze_ok = True
        for rel in watch:
            b, c = base.get(rel, {}), cur.get(rel, {})
            if b.get("sha256") != c.get("sha256") or b.get("size") != c.get("size"):
                defects.append(f"freeze: {rel} changed vs baseline (sha/size)")
                freeze_ok = False
        b, c = base.get("report.pdf", {}), cur.get("report.pdf", {})
        if b.get("size") != c.get("size") or b.get("mtime_ns") != c.get("mtime_ns"):
            defects.append(f"freeze: report.pdf size/mtime changed vs baseline base={b} cur={c}")
            freeze_ok = False
        baseline_note = "compared"
    section("3b paper-freeze-baseline", freeze_ok, f"({baseline_note})")

    print(f"verify_bilingual_reports: {'FAIL' if defects else 'PASS'} ({len(defects)} defect(s))")
    for d in defects:
        print(f"  DEFECT: {d}")
    return 1 if defects else 0


if __name__ == "__main__":
    sys.exit(main())