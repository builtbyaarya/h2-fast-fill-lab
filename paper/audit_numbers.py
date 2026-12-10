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
allowed = {"70", "85", "0", "25", "40", "141", "10", "5", "2", "3", "4", "1", "12", "0.10", "29", "6", "9", "15", "0.50", "0.80"}    # conditions, not results
for name, txt in (("highlights", part("# Highlights", "# Abstract")), ("abstract", part("# Abstract", "**Keywords")),
                  ("conclusions", part("# 9. Conclusions", "# Funding"))):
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

# 4. every percentage printed next to kWh/kg (or $/kg) values must follow from the printed values themselves
fl = lambda k: float(N[k].replace("\u2212", "-"))
dec = lambda k: len(N[k].split(".")[1]) if "." in N[k] else 0
pairs = [("rlean_de", "rlean_e4", "ref_e4", "saving"), ("nlean_de", "nlean_e4", "ref_e4", "saving"), ("rlean_de2", "rlean_e4", "ref_e4", "saving"),
         ("nlean_de2", "nlean_e4", "ref_e4", "saving"), ("rfast_de", "rfast_e4", "ref_e4", "more"), ("price_e", "rlean_e4", "nlean_e4", "more"),
         ("mg2_de", "mg2_e", "ref_e4", "saving"), ("mg5_de", "mg5_e", "ref_e4", "saving"), ("hx_save", "hx_e_lean", "hx_e_j", "saving"),
         ("rf404_rel", "rf404_d", "rf404_je", "share"), ("cap_ratio", "cap40_3", "ref_cost3", "ratio"),
         ("rfr_save", "rfr_e4", "ref_e4", "saving"), ("rfn_save", "rfn_e4", "ref_e4", "saving"), ("rfc_pct", "rfr_e4", "rfn_e4", "more")]
for pk, a_, b_, kind in pairs:
    if pk not in N:
        bad.append("numbers.json has no %s" % pk)
        continue
    x, y = fl(a_), fl(b_)
    v = {"saving": 100 * (1 - x / y), "more": 100 * (x / y - 1), "share": 100 * x / y, "ratio": x / y}[kind]
    if ("%.*f" % (dec(pk), v)) != ("%.*f" % (dec(pk), fl(pk))):
        bad.append("%s = %s does not follow from the printed %s = %s and %s = %s (gives %.4f)" % (pk, N[pk], a_, N[a_], b_, N[b_], v))
    for k in (pk, a_, b_):
        if not re.search(r"(?<![\d.])" + re.escape(N[k]) + r"(?![\d])", md):
            bad.append("%s = %s is not printed in the manuscript" % (k, N[k]))
# 5. the new headline results must appear in the body (Sections 2 to 8)
for k in ("bound_K", "lw6_n", "lw9_n", "bx15_n", "bx15_over", "b6_de", "b15_de", "pre_end", "pre_max", "pmc_lo", "pmc_hi", "hx_save", "mg2_de", "mg5_de", "rfc_pct", "t8_lo", "t8_max", "cm_rel_lo", "cm_rel_hi",
          "rf507_rel", "b9_de", "b12_de", "price_e", "rlean_de", "rfast_dt"):
    if k not in N or not re.search(r"(?<![\d.])" + re.escape(N[k]) + r"(?![\d])", body):
        bad.append("headline %s = %s is not in Sections 2 to 8" % (k, N.get(k)))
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
            for k in ("nom_n_exceed", "rlean_de", "price_e", "reg_designs"):
                if checks.get(k, N[k]) not in t:
                    bad.append("Highlights.docx: %s missing" % k)
print("\n".join(bad) if bad else "number audit passed: %d headline numbers, %d summary numbers checked" % (
    len(checks), sum(len(num(part(a, b))) for a, b in (("# Highlights", "# Abstract"), ("# Abstract", "**Keywords"), ("# 9. Conclusions", "# Funding")))))
sys.exit(1 if bad else 0)
