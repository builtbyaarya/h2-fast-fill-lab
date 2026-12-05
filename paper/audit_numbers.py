"""
Number audit of the built manuscript (run after build_manuscript.py).
1. Every number in the highlights, the abstract and the conclusions must also appear, digit for digit, in
   Sections 2 to 8 (text or tables), so that no headline number exists only in a summary.
2. The headline numbers are recomputed here from the results files and compared with the text.
3. No unresolved placeholder, label or em dash may remain in the manuscript or the supplement.
Exit code 0 means that all checks passed.
"""
import json, os, pickle, re, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
md = open(os.path.join(HERE, "manuscript.md"), encoding="utf-8").read()
N = json.load(open(os.path.join(HERE, "results", "numbers.json"), encoding="utf-8"))
L = lambda n: pickle.load(open(os.path.join(HERE, "results", n + ".pkl"), "rb"))
bad = []


def part(a, b):
    return md.split(a, 1)[1].split(b, 1)[0]


num = lambda s: re.findall(r"(?<![\w.])[−+]?\d+(?:[.,]\d+)?(?![\w])", re.sub(r"\$[^$]*\$|\[[\d,–]+\]", " ", s))
body = part("# 2. System configuration", "# 9. Conclusions")
allowed = {"70", "85", "0", "25", "40", "141", "10", "5", "2", "3", "4", "1", "12", "4.5", "0.10", "29"}    # conditions, not results
for name, txt in (("highlights", part("# Highlights", "# Abstract")), ("abstract", part("# Abstract", "**Keywords")),
                  ("conclusions", part("# 9. Conclusions", "# Acknowledgements"))):
    for x in num(txt):
        if x not in allowed and not re.search(r"(?<![\d.])" + re.escape(x) + r"(?![\d])", body):
            bad.append("%s: %s does not appear in Sections 2 to 8" % (name, x))

# headline numbers from the results files
opt, ref = L("optimise")[25.0], L("reference")
r0 = ref["j2601"][25.0]
rob, nom = opt["robust"]["picks"], opt["nominal"]["picks"]
m = lambda v: ("%.1f" % v).replace("-", "−")
checks = {
    "rfast_dt": "%.0f" % (100 * (1 - rob["fast"]["t"] / r0["t"])),
    "rlean_de": m(100 * (1 - rob["lean"]["e_station"] / r0["e_station"])),
    "nlean_de": m(100 * (1 - nom["lean"]["e_station"] / r0["e_station"])),
    "price_e": m(100 * (rob["lean"]["e_station"] / nom["lean"]["e_station"] - 1)),
    "ref_t": "%.0f" % r0["t"], "ref_e": "%.2f" % r0["e_station"],
    "nom_n_exceed": str(int((L("adaptive")["nominal_weak"] > 85.0 + 1e-9).sum())),
    "val_rmse": m(L("split")["val"]["m_TC5"]["rmse"]), "val_n": str(L("split")["n_val"]),
    "reg_designs": str(sum(len(v["Tmax"]) for v in L("robust_region")["fronts"].values())),
}
for k, v in checks.items():
    if N[k] != v:
        bad.append("numbers.json %s = %s but the results give %s" % (k, N[k], v))
    if v not in md:
        bad.append("%s = %s is not in the manuscript" % (k, v))
assert max(v["Tmax"].max() for v in L("robust_region")["fronts"].values()) <= 85.0
for f in ("manuscript.md",):
    t = open(os.path.join(HERE, f), encoding="utf-8").read()
    for pat, what in ((r"<<\w+>>", "placeholder"), (r"\{[STF]:\w+\}", "label"), ("—", "em dash")):
        if re.search(pat, t):
            bad.append("%s: unresolved %s" % (f, what))
for f in ("Supplementary material.docx", "H2 Fast-Fill Lab manuscript.docx", "Highlights.docx"):
    p = os.path.join(HERE, f)
    if os.path.exists(p):
        t = subprocess.run(["pandoc", p, "-t", "plain", "--wrap=none"], capture_output=True, text=True).stdout
        for pat, what in ((r"<<\w+>>", "placeholder"), (r"\{[STF]:\w+\}", "label"), ("—", "em dash")):
            if re.search(pat, t):
                bad.append("%s: unresolved %s" % (f, what))
        if f == "Highlights.docx":
            for k in ("rfast_dt", "price_e", "reg_designs"):
                if checks.get(k, N[k]) not in t:
                    bad.append("Highlights.docx: %s missing" % k)
print("\n".join(bad) if bad else "number audit passed: %d headline numbers, %d summary numbers checked" % (
    len(checks), sum(len(num(part(a, b))) for a, b in (("# Highlights", "# Abstract"), ("# Abstract", "**Keywords"), ("# 9. Conclusions", "# Acknowledgements")))))
sys.exit(1 if bad else 0)
