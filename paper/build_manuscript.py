"""
Builds the manuscript from the results written by run_all.py and the figures drawn by figures.py.
Every number in the text and tables is read from paper/results/.

Outputs (in paper/, all gitignored):
  manuscript.md                         the filled text
  H2 Fast-Fill Lab manuscript.docx      Word submission file: double spaced, continuous line numbers
  H2 Fast-Fill Lab paper.pdf            typeset article (XeLaTeX, TeX Gyre Pagella, two columns)

Usage:  python paper/build_manuscript.py [--no-pdf] [--no-docx]
"""
import json, os, pickle, re, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
L = lambda n: pickle.load(open(os.path.join(RES, n + ".pkl"), "rb"))
num, val, ref, opt, sen, ene, mix = L("numerics"), L("validation"), L("reference"), L("optimise"), L("sensitivity"), L("energy"), L("mixing")
ada = L("adaptive")
C0 = 273.15
TITLE = ("Hydrogen fast filling at 70 MPa under an experimentally bounded tank-mixing uncertainty: robust optimisation "
         "of precooling, cascade switching and pressure-ramp control")


def f(x, d=1):
    s = f"{float(x):.{d}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s.replace("-", "\u2212")


def sg(x, d=1):
    """Signed number with an explicit plus sign."""
    s = f(x, d)
    return s if s.startswith("\u2212") else "+" + s


def table(head, rows, align=None):
    align = align or ["l"] + ["r"] * (len(head) - 1)
    line = "|" + "|".join({"l": ":--", "r": "--:", "c": ":-:"}[a] for a in align) + "|"
    out = ["| " + " | ".join(head) + " |", line] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


N = {}
# ---- numerics ------------------------------------------------------------------------------------------
dts = num["dt"]
N["tab_dt"] = table(["Time step, s", "Fill time, s", "Hot-zone temperature, °C", "Hydrogen delivered, kg", "Gas energy balance residual"],
                    [(f(r[0], 5).rstrip("0").rstrip("."), f(r[1], 2), f(r[2], 3), f(r[4], 4), "below $10^{-12}$" if r[6] < 1e-12 else "%.0e" % r[6]) for r in dts])
N["dt_err"] = f(abs(dts[2][2] - dts[-1][2]), 3)
N["node_err"] = f(abs(num["nodes"][2][1] - num["nodes"][-1][1]), 2)
N["tabP"], N["tabT"] = "$5\\times10^{-6}$" if num["table"][0] < 6e-6 else "%.0e" % num["table"][0], f(num["table"][1], 3)
N["ms"] = f(num["ms_per_fill"], 0)

# ---- validation --------------------------------------------------------------------------------------------
h = val["hist"]
rp, c19, t8 = val["repeat"], val["cyc19"], val["table8"]
ts, tl = val["tab_two-stage"], val["tab_linear"]
mc = val["mc"]
t8T = val["table8_T"]
e8 = np.asarray(t8T["pred"]) - np.asarray(t8T["implied"])
N.update(boss_area=f(0.012 * 1e4, 0), boss_rmse=f(val["tab_cal"]["m_boss"]["rmse"], 1), beta="0.35",
         rep_T=f(rp["T_end"], 1), rep_err=sg(rp["T_end"] - 86.9, 1),
         mc_lo=f(np.percentile(mc["Tend"], 2.5), 1), mc_hi=f(np.percentile(mc["Tend"], 97.5), 1), mc_mean=f(mc["Tend"].mean(), 1),
         mc_n=str(mc["N"]), c19_T=f(c19["T_end"], 1),
         soc_bias=f(t8["m"]["bias"], 1), soc_max=f(t8["m"]["max"], 1),
         amb_rmse=f(h["amb"]["m"]["rmse"], 1), amb_max=f(h["amb"]["m"]["max"], 1), amb_end=sg(h["amb"]["m"]["pred"][-1] - h["amb"]["m"]["meas"][-1], 1),
         pre_rmse=f(h["pre"]["m"]["rmse"], 1), pre_end=sg(h["pre"]["m"]["pred"][-1] - h["pre"]["m"]["meas"][-1], 1),
         f5_rmse=f(h["fig5"]["m"]["rmse"], 1), f5_end=sg(h["fig5"]["m"]["pred"][-1] - h["fig5"]["m"]["meas"][-1], 1),
         f5_dT=f(h["fig5"]["dT_end"], 1), chi1_u=f(h["fig5"]["chi1"]["Tu_end"], 1), chi1_l=f(h["fig5"]["chi1"]["Tl_end"], 1),
         chi0_u=f(h["fig5"]["chi0"]["Tu_end"], 1), chi0_l=f(h["fig5"]["chi0"]["Tl_end"], 1),
         class80=f(val["class"][80.0], 1), class200=f(val["class"][200.0], 1),
         nb_bias=sg(val["tab_noboss"]["m_TC5"]["bias"], 1),
         t8_bias=sg(t8T["m"]["bias"], 1), t8_rmse=f(t8T["m"]["rmse"], 1), t8_max=f(e8.max(), 1), t8_lo=f(e8.min(), 1))


def mrow(label, m, unit="K", n=None):
    return (label, n or m["n"], sg(m["bias"], 1), f(m["mae"], 1), f(m["rmse"], 1), f(m["max"], 1), unit)


g = ts["groups"]
hP = dict(n=9, bias=(h["amb"]["m"]["P"]["bias"] * 5 + h["pre"]["m"]["P"]["bias"] * 4) / 9,
          mae=(h["amb"]["m"]["P"]["mae"] * 5 + h["pre"]["m"]["P"]["mae"] * 4) / 9,
          rmse=np.sqrt((h["amb"]["m"]["P"]["rmse"] ** 2 * 5 + h["pre"]["m"]["P"]["rmse"] ** 2 * 4) / 9),
          max=max(h["amb"]["m"]["P"]["max"], h["pre"]["m"]["P"]["max"]))
N["tab_val"] = table(
    ["Quantity (source)", "n", "Bias", "MAE", "RMSE", "Max", "Unit"],
    [mrow("Tank-average temperature history, gas at 20 °C ([A13] Fig. 11a)", h["amb"]["m"]),
     mrow("Tank-average temperature history, gas at −30 °C ([A13] Fig. 11a)", h["pre"]["m"]),
     mrow("Gas temperature history, thermocouples TC-1 to TC-6 ([A11] Fig. 5)", h["fig5"]["m"]),
     mrow("Pressure history, both fills of [A13] Fig. 11a (imposed)", hP, "MPa"),
     mrow("TC-5 at end of fill, all tabulated fills ([A11] Tables 1 to 3)", ts["m_TC5"]),
     mrow("TC-5 at end of fill, fills to 72 MPa", g["full fills to 72 MPa"]),
     mrow("TC-5 at end of fill, fills from 15 MPa to 69 MPa", g["from 15 MPa to 69 MPa"]),
     mrow("TC-5 at end of fill, fills to 30 MPa", g["to 30 MPa"]),
     mrow("TC-5 at end of fill, same fills, single linear ramp assumed", tl["m_TC5"]),
     mrow("TC-5 at end of fill, same fills, boss heat sink removed", val["tab_noboss"]["m_TC5"]),
     mrow("Outer wall surface, maximum ([A11] Tables 1 to 3)", ts["m_top"]),
     mrow("Boss, maximum, validation fills ([A11] Tables 1 to 3)", val["tab_val"]["m_boss"]),
     mrow("Boss, maximum, calibration fills (fitted)", val["tab_cal"]["m_boss"]),
     mrow("Final state of charge, precooled fills ([A13] Table 8)", t8["m"], "% points"),
     mrow("Final mean temperature, precooled fills, implied by pressure and state of charge ([A13] Table 8)", t8T["m"]),
     ("Final tank-average temperature, 12 repeated fills ([A13] Table 7)", 1, sg(rp["T_end"] - 86.9, 1), "", "", "", "K"),
     ("Final temperature, 19 L tank, 350 cycles ([A13] Table 6)", 1, sg(c19["T_end"] - 83.1, 1), "", "", "", "K")],
    align=["l", "r", "r", "r", "r", "r", "l"])
N.update(tc5_bias=sg(ts["m_TC5"]["bias"], 1), tc5_mae=f(ts["m_TC5"]["mae"], 1), tc5_rmse=f(ts["m_TC5"]["rmse"], 1),
         full_bias=sg(g["full fills to 72 MPa"]["bias"], 1), full_rmse=f(g["full fills to 72 MPa"]["rmse"], 1),
         p15_bias=sg(g["from 15 MPa to 69 MPa"]["bias"], 1), p15_rmse=f(g["from 15 MPa to 69 MPa"]["rmse"], 1),
         p30_rmse=f(g["to 30 MPa"]["rmse"], 1), top_bias=sg(ts["m_top"]["bias"], 1), top_rmse=f(ts["m_top"]["rmse"], 1),
         bossv_rmse=f(val["tab_val"]["m_boss"]["rmse"], 1))

# 244 L tank
t244 = {r["case"]["name"]: r for r in val["tank244"]}
def run244(name, asp, dT):
    return [r for r in t244[name]["runs"] if r[0] == asp and r[1] == dT][0]
err244 = []
for nm in ("fast", "slow"):
    meas = t244[nm]["case"]["Tf"]
    for dT in (0.0, 10.0):
        err244.append(run244(nm, 3.0, dT)[2] - meas)
asp_spread = max(max(r[2] for r in t244[nm]["runs"] if r[1] == dT) - min(r[2] for r in t244[nm]["runs"] if r[1] == dT)
                 for nm in ("fast", "slow") for dT in (0.0, 10.0))
N.update(t244f_lo=f(run244("fast", 3.0, 0.0)[2], 1), t244f_hi=f(run244("fast", 3.0, 10.0)[2], 1),
         t244s_lo=f(run244("slow", 3.0, 0.0)[2], 1), t244s_hi=f(run244("slow", 3.0, 10.0)[2], 1),
         t244_asp=f(np.ceil(asp_spread * 2) / 2, 1), t244_band=f(run244("fast", 3.0, 10.0)[2] - run244("fast", 3.0, 0.0)[2], 0),
         t244_neg=f(min(err244), 1), t244_pos=sg(max(err244), 1))

# error bounds table
tc5_e = np.array(ts["Tu"]) - np.array([r[5] for r in ts["rows"]])
full_ix = [i for i, r in enumerate(ts["rows"]) if r[2] > 70]
early = lambda key: float(np.max(np.asarray(h[key]["m"]["pred"]) - np.asarray(h[key]["m"]["meas"])))
N["tab_bounds"] = table(
    ["Data set", "n", "Bias, K", "Range, K", "Use in this work"],
    [("29 L, all tabulated fills, TC-5 (upper zone)", len(tc5_e), sg(tc5_e.mean(), 1), f"{sg(tc5_e.min(), 1)} to {sg(tc5_e.max(), 1)}", "model conservative on average"),
     ("29 L, fills to 72 MPa, TC-5", len(full_ix), sg(tc5_e[full_ix].mean(), 1), f"{sg(tc5_e[full_ix].min(), 1)} to {sg(tc5_e[full_ix].max(), 1)}", "closest to a full vehicle fill"),
     ("29 L, precooled, mean temperature implied by $P$ and SOC", len(e8), sg(e8.mean(), 1), f"{sg(e8.min(), 1)} to {sg(e8.max(), 1)}", "error measure for precooled fills"),
     ("29 L, precooled history, end of fill (figure)", 1, N["pre_end"], "", "inlet history uncertain, not used"),
     ("29 L, histories, first 50 s", 2, "", f"up to {sg(max(early('amb'), early('fig5')), 1)} (20 °C gas)", "not active: maximum at end of fill"),
     ("244 L, TC2, inlet at reported minimum", 2, "", f"{sg(err244[0], 1)}, {sg(err244[2], 1)}", "extrapolation check"),
     ("244 L, TC2, inlet 10 K warmer", 2, "", f"{sg(err244[1], 1)}, {sg(err244[3], 1)}", "extrapolation check")],
    align=["l", "r", "r", "l", "l"])

# ---- reference and J2601 baseline -----------------------------------------------------------------------------
r0, oz, cl, s70 = ref["ref"], ref["onezone"], ref["class"], ref["stop70"]
J = ref["j2601"]
assert abs(J[25.0]["t"] - r0["t"]) < 1e-6, "reference fill and J2601 baseline must be the same fill"
N.update(ref_t=f(r0["t"], 0), ref_m=f(r0["m"], 2), ref_Thot=f(r0["T_hot"], 1), ref_dT=f(r0["T_hot"] - r0["T_bulk"], 1),
         ref_P=f(r0["P_end"], 1), ref_e=f(r0["e_station"], 2), ref_ec=f(r0["e_comp"], 2), ref_er=f(r0["e_ref"], 2), ref_q=f(r0["q_cool"], 2),
         ref_cop=f(r0["COP_mean"], 2), ref_cost=f(r0["c_op"], 2), ref_cen=f(r0["c_energy"], 2), ref_cdem=f(r0["c_demand"], 2), ref_rt=f(100 * r0["round_trip"], 1),
         oz_T=f(oz["T_hot"], 1), ref_b0=f(r0["bank_used"][0], 2), ref_b1=f(r0["bank_used"][1], 2), ref_b2=f(r0["bank_used"][2], 2),
         j0_t=f(J[0.0]["t"], 0), j0_T=f(J[0.0]["T_hot"], 1), j40_t=f(J[40.0]["t"], 0), j40_T=f(J[40.0]["T_hot"], 1),
         j0_e=f(J[0.0]["e_station"], 2), j40_e=f(J[40.0]["e_station"], 2),
         jmargin_lo=f(85 - max(J[T]["T_hot"] for T in J), 0), jmargin_hi=f(85 - min(J[T]["T_hot"] for T in J), 0),
         jfull_t=f(ref["j2601_full"]["t"], 0), jfull_soc=f(ref["j2601_full"]["soc"], 1),
         jwarm_t=f(J[25.0]["warm"]["t"], 0), jwarm_T=f(J[25.0]["warm"]["T_hot"], 1))

# ---- mixing and optimisation -------------------------------------------------------------------------------------
b = opt[25.0]
ric_star = mix["contour"][0][1]
N.update(ric_star=f(ric_star, 2), box_spread=f(mix["spread"][0, 0], 0))
chk = lambda rows: max(r[2] for r in rows[:4])               # highest T_hot on the plausible bound
box_T = lambda rows: rows[4][2]
N["j_box"] = f(box_T(b["ref_check"]), 1)
nomP, robP, boxP = b["nominal"]["picks"], b["robust"]["picks"], b["box"]["picks"]
nomC, robC = b["nominal"]["checks"], b["robust"]["checks"]
red_t = lambda p, r: 100 * (1 - p["t"] / r["t"])
red_e = lambda p, r: 100 * (1 - p["e_station"] / r["e_station"])
N.update(n_nom=str(len(b["nominal"]["F"])), n_rob=str(len(b["robust"]["F"])), n_box=str(len(b["box"]["F"])),
         evals=str(b["robust"]["evaluations"]), n_active=str(int((b["nominal"]["G"][:, 0] > -1.0).sum())),
         nfast_t=f(nomP["fast"]["t"], 0), nfast_dt=f(red_t(nomP["fast"], r0), 0), nlean_e=f(nomP["lean"]["e_station"], 2),
         nlean_de=f(red_e(nomP["lean"], r0), 1),
         nlean_weak=f(chk(nomC["lean"]), 1), nknee_weak=f(chk(nomC["knee"]), 1), nfast_weak=f(chk(nomC["fast"]), 1),
         nom_over=f(ada["nominal_weak"].max() - 85.0, 1), nom_n_exceed=str(int((ada["nominal_weak"] > 85.0 + 1e-9).sum())),
         rob_check_max=f(max(chk(v) for v in robC.values()), 1),
         rfast_t=f(robP["fast"]["t"], 0), rfast_dt=f(red_t(robP["fast"], r0), 0), rlean_e=f(robP["lean"]["e_station"], 2),
         rlean_de=f(red_e(robP["lean"], r0), 1),
         price_e=f(100 * (robP["lean"]["e_station"] / nomP["lean"]["e_station"] - 1), 1),
         price_t=f(100 * (robP["fast"]["t"] / nomP["fast"]["t"] - 1), 1),
         price_share=f(100 * (red_e(nomP["lean"], r0) - red_e(robP["lean"], r0)) / red_e(nomP["lean"], r0), 0),
         box_lean_de=f(abs(red_e(boxP["lean"], r0)), 1), box_word="less" if red_e(boxP["lean"], r0) > 0 else "more",
         box_fast_t=f(boxP["fast"]["t"], 0), box_tmax=f(b["box"]["F"][:, 0].max(), 0), box_lean_e=f(boxP["lean"]["e_station"], 2),
         rfast_weak=f(chk(robC["fast"]), 1), rlean_Ta=f(robP["lean"]["x"][5], 0), rlean_Tb=f(robP["lean"]["x"][6], 0),
         nlean_Ta=f(nomP["lean"]["x"][5], 0), nlean_Tb=f(nomP["lean"]["x"][6], 0))
marg = [r[2] - r[3] for k in ("nominal", "robust") for rows in b[k]["checks"].values() for r in rows[:4]]
N["marg_max"] = f(max(marg), 0)


def envelope(F, t):
    F = F[np.argsort(F[:, 0])]
    return np.array([F[F[:, 0] <= x + 1e-9, 1].min() if (F[:, 0] <= x + 1e-9).any() else np.nan for x in t])


F1, F2 = b["robust"]["F"], b["robust_seed2"]["F"]
t_lo, t_hi = max(F1[:, 0].min(), F2[:, 0].min()), min(F1[:, 0].max(), F2[:, 0].max(), 600.0)
tg = np.linspace(t_lo, t_hi, 200)
tg2 = np.linspace(b["robust"]["F"][:, 0].min(), 420.0, 200)
N["price_e_max"] = f(np.nanmax(envelope(b["robust"]["F"], tg2) / envelope(b["nominal"]["F"], tg2) - 1) * 100, 1)
N.update(seed_de=f(np.nanmax(np.abs(envelope(F1, tg) / envelope(F2, tg) - 1)) * 100, 1), seed_t0=f(t_lo, 0), seed_t1=f(t_hi, 0))
# time at which the local maximum is reached, as a fraction of the fill
fr = []
for k in ("ref", "fast", "lean", "knee"):
    s = b["hist"][k]
    T = np.maximum(s["T_u"], s["T_l"])
    tf = s["t"][int(np.argmax(s["soc"] >= 95.0 - 1e-6))] if (s["soc"] >= 95.0 - 1e-6).any() else s["t"][-1]
    fr.append(s["t"][int(np.argmax(T))] / tf)
N["late_frac"] = f(max(1.0, np.ceil(100 * (1 - min(fr)))), 0)

# designs table
x0 = b["ref_x"]
def drow(name, x, p, weak):
    xs = [f(v, 1) if i != 2 else f(v, 2) for i, v in enumerate(x)]
    return (name, *xs, f(p["t"], 0), f(p["e_station"], 4), f(p["c_op"], 2), f(p["T_hot"], 1), f(weak, 1))
rows = [drow("SAE J2601 table fill", x0, r0, chk(b["ref_check"]))]
for lab, P, C in (("Nominal, shortest", nomP["fast"], nomC["fast"]), ("Nominal, least $e_{st}$", nomP["lean"], nomC["lean"]),
                  ("Robust, shortest", robP["fast"], robC["fast"]), ("Robust, compromise", robP["knee"], robC["knee"]),
                  ("Robust, least $e_{st}$", robP["lean"], robC["lean"])):
    rows.append(drow(lab, P["x"], P, chk(C)))
N["tab_designs"] = table(["Design", "$r_1$", "$r_2$", "$\\xi_b$", "$\\Delta P_{1}$", "$\\Delta P_{2}$", "$T_{pc,a}$", "$T_{pc,b}$",
                          "$t_f$", "$e_{st}$", "$c_{op}$", "$T_{hot}$", "$T_{hot}^{weak}$"], rows)
rows = []
for T in (0.0, 25.0, 40.0):
    bb = opt[T]; rr = bb["ref"]; pp = bb["robust"]["picks"]
    rows.append((f(T, 0), f(bb["ref_x"][0], 1), f(rr["t"], 0), f(rr["e_station"], 2), f(rr["T_hot"], 1),
                 f(pp["fast"]["t"], 0), f(red_t(pp["fast"], rr), 0), f(pp["lean"]["e_station"], 2), f(red_e(pp["lean"], rr), 1),
                 f(100 * (1 - pp["lean"]["c_op"] / rr["c_op"]), 1)))
    N["amb%d_dt" % T] = f(red_t(pp["fast"], rr), 0)
N["tab_amb"] = table(["$T_{amb}$", "APRR", "$t_f$", "$e_{st}$", "$T_{hot}$", "$t_f$", "$\\Delta t_f$, %", "$e_{st}$",
                      "$\\Delta e_{st}$, %", "$\\Delta c_{op}$, %"], rows)
sub = b["subsets"]
N.update(pre_de=f(red_e(sub["precooling"]["picks"]["lean10"], r0), 1), cas_de=f(red_e(sub["cascade"]["picks"]["lean10"], r0), 1),
         ramp_dt=f(red_t(sub["ramp"]["picks"]["fast"], r0), 0), ramp_de=f(red_e(sub["ramp"]["picks"]["lean10"], r0), 1),
         int_de=f(red_e(b["robust"]["picks"]["lean10"], r0), 1),
         ad_max=f(np.ceil(10 * max(abs(100 * (x["e_const"] / x["e_adapt"] - 1)) for x in ada["rows"])) / 10, 1), ad_T=f(ada["rows"][0]["T_const"], 1),
         pre_max=f(early("pre"), 1))

# ---- sensitivity --------------------------------------------------------------------------------------------------
names_in = [i[0] for i in sen["inputs"]]
pretty = {"f_h": "Gas-side heat transfer coefficient, multiplier $f_h$", "k_liner": "Liner conductivity, W/(m K)", "cp_liner": "Liner specific heat, J/(kg K)",
          "k_cfrp": "Composite conductivity, W/(m K)", "T0": "Initial tank temperature minus ambient, K", "P0": "Initial tank pressure, MPa",
          "dT_in": "Precooler set point error, K", "eta_s": "Compressor isentropic efficiency", "dZ": "Relative error of $Z$", "dcv": "Relative error of caloric properties",
          "beta": "Mixing efficiency $\\beta$", "Ri_c": "Critical Richardson number $Ri_c$ (log-uniform)", "phi": "Upper-zone volume fraction $\\phi$"}
jT, jD, jt, je = [sen["outputs"].index(k) for k in ("T_hot", "T_hot_minus_bulk", "t_fill", "e_station")]
rows = [(pretty[n], f(lo, 3).rstrip("0").rstrip("."), f(hi, 3).rstrip("0").rstrip("."), f(max(sen["ST"][i, jT], 0), 2), f(max(sen["ST"][i, jD], 0), 2), f(max(sen["ST"][i, jt], 0), 2), f(max(sen["ST"][i, je], 0), 2))
        for i, (n, lo, hi, _) in enumerate(sen["inputs"])]
N["tab_sobol"] = table(["Input", "Lower", "Upper", "$S_T$: $T_{hot}$", "$S_T$: $T_{hot}-T_{mix}$", "$S_T$: $t_f$", "$S_T$: $e_{st}$"], rows)
ST = sen["ST"]
ix = lambda n: names_in.index(n)
N.update(sob_evals=str(sen["evaluations"]), sT_mean=f(sen["mean"][jT], 1), sT_lo=f(sen["p025"][jT], 1), sT_hi=f(sen["p975"][jT], 1),
         sD_lo=f(sen["p025"][jD], 1), sD_hi=f(sen["p975"][jD], 1), se_lo=f(sen["p025"][je], 2), se_hi=f(sen["p975"][je], 2),
         st_ric=f(ST[ix("Ri_c"), jT], 2), st_beta=f(ST[ix("beta"), jT], 2), st_in=f(ST[ix("dT_in"), jT], 2),
         st_T0=f(ST[ix("T0"), jT], 2), st_P0=f(ST[ix("P0"), jT], 2), st_fh=f(max(ST[ix("f_h"), jT], 0), 3),
         st_wall=f(max(ST[ix("k_liner"), jT], 0) + max(ST[ix("cp_liner"), jT], 0) + max(ST[ix("k_cfrp"), jT], 0), 2),
         st_prop=f(max(ST[ix("dZ"), jT], 0) + max(ST[ix("dcv"), jT], 0), 2),
         st_eta_e=f(ST[ix("eta_s"), je], 2), st_P0_t=f(ST[ix("P0"), jt], 2), st_phi_D=f(ST[ix("phi"), jD], 2))

# ---- energy and cost ----------------------------------------------------------------------------------------------------
from h2lab.research.station import Economics, capex
st5 = ene["stages"][5]
N["tab_stages"] = table(["Stage", "Inlet pressure, MPa", "Outlet pressure, MPa", "Inlet temp., °C", "Outlet temp., °C", "Isentropic work, kWh/kg", "Gas-side work, kWh/kg", "Heat to cooler, kWh/kg"],
                        [(r["stage"], f(r["P_in"] / 1e6, 2), f(r["P_out"] / 1e6, 2), f(r["T_in"] - C0, 0), f(r["T_out"] - C0, 0), f(r["w_s"] / 3.6e6, 3), f(r["w"] / 3.6e6, 3), f(r["q_cool"] / 3.6e6, 3)) for r in st5]
                        + [("Sum", "", "", "", "", f(sum(r["w_s"] for r in st5) / 3.6e6, 3), f(sum(r["w"] for r in st5) / 3.6e6, 3), f(sum(r["q_cool"] for r in st5) / 3.6e6, 3))])
N["tab_nstage"] = table(["Number of stages", "Stage pressure ratio", "Highest discharge temperature, °C", "Gas-side work to 95 MPa, kWh/kg", "Electricity for the J2601 fill, kWh/kg"],
                        [(n, f((95 / 2) ** (1 / n), 2), f(max(r["T_out"] for r in ene["stages"][n]) - C0, 0), f(sum(r["w"] for r in ene["stages"][n]) / 3.6e6, 2), f(ene["by_stages"][n]["e_comp"], 2)) for n in (2, 3, 4, 5, 6)])
a = ene["ref"]
bk = a["banks"]
N["tab_banks"] = table(["Bank", "Initial pressure, MPa", "Pressure after the fill, MPa", "Hydrogen drawn, kg", "Share, %", "Refill work, kWh/kg (gas side)", "Work to initial pressure, kWh/kg"],
                       [(nm, f(x["P0"] / 1e6, 1), f(x["P_end"] / 1e6, 1), f(x["m"], 2), f(100 * x["m"] / ene["ref_m"], 1), f(x["w"] / 3.6e6, 3), f(x["w_class"] / 3.6e6, 3)) for nm, x in zip(("Low", "Medium", "High"), bk)])
s2 = ref["stop70_2stage"]
N["tab_recon"] = table(["Step", "Compressor, kWh/kg", "Refrigeration, kWh/kg", "Station, kWh/kg"],
                       [("Simplified accounting, single-zone model: 2 stages, every kilogram compressed to the initial bank pressure, gas-side work", f(cl["e_comp"], 2), f(cl["e_chill"], 2), f(cl["e_comp"] + cl["e_chill"], 2)),
                        ("Same accounting with the two-zone model of this work", f(s2["e_comp_class"], 2), f(s2["e_ref_shaft"], 2), f(s2["e_comp_class"] + s2["e_ref_shaft"], 2)),
                        ("Delivery pressure follows the bank during refill", f(s2["e_comp_gas"], 2), f(s2["e_ref_shaft"], 2), f(s2["e_comp_gas"] + s2["e_ref_shaft"], 2)),
                        ("same, with mechanical and motor efficiency (0.95 each) and refrigeration motor 0.90 (Fig. 10a)", f(s2["e_comp"], 2), f(s2["e_ref"], 2), f(s2["e_station"], 2)),
                        ("5 stages instead of 2 (gas side, shaft work of refrigeration)", f(s70["e_comp_gas"], 2), f(s70["e_ref_shaft"], 2), f(s70["e_comp_gas"] + s70["e_ref_shaft"], 2)),
                        ("Mechanical and motor efficiency (0.95 each); refrigeration motor 0.90", f(s70["e_comp"], 2), f(s70["e_ref"], 2), f(s70["e_station"], 2)),
                        ("Fill continued to 95 % state of charge (J2601 baseline of this paper)", f(a["e_comp"], 2), f(a["e_ref"], 2), f(a["e_station"], 2))])
u = ene["util"]
i40 = int(np.argmin(np.abs(u[:, 0] - 40)))
eco = Economics()
kg40 = u[i40, 1]
N.update(iso=f(ene["isothermal"], 2), w5=f(sum(r["w"] for r in st5) / 3.6e6, 2), T2=f(max(r["T_out"] for r in ene["stages"][2]) - C0, 0),
         T5=f(max(r["T_out"] for r in st5) - C0, 0), e_eta60=f(ene["by_eta"][0.6]["e_comp"], 2), e_eta80=f(ene["by_eta"][0.8]["e_comp"], 2),
         e_sup20=f(ene["by_supply"][20.0]["e_comp"], 2), kg40=f(kg40, 0), s2_total=f(s2["e_station"], 2),
         capex40=f(u[i40, 10] / 1e6, 2), capex40_lo=f(capex(eco, kg40, 0.8) / 1e6, 2), capex40_hi=f(capex(eco, kg40, 0.6) / 1e6, 2),
         capex_norm_lo=f(1200 * kg40 / 1e6, 2), capex_norm_hi=f(3000 * kg40 / 1e6, 2),
         cap40=f(u[i40, 2], 2), cap40_lo=f(u[i40, 8], 2), cap40_hi=f(u[i40, 9], 2), cap_ratio=f(u[i40, 2] / r0["c_op"], 1),
         sb40=f(u[i40, 5], 2), cars_h=f(ene["capacity_cars_per_hour"], 1), P15=f(a["P15"], 0), Pc=f(a["P_comp_rated"], 0),
         e_in=f(a["e_in"], 1), e_out=f(a["e_out"], 1), peak_ref=f(a["peak_ref_kW"], 0), fast_cars=f(3600 / (robP["fast"]["t"] + 120), 1))

# ---- checks of the assumptions (run_checks.py) ------------------------------------------------------------------------
spl, reg, bnd, tkn, pcl, cmp_, nck, tzc = (L(n) for n in ("split", "robust_region", "bound", "tank_knowledge", "precooler", "compressor",
                                                            "numerics_checks", "twozone_checks"))
# calibration fills against independent validation fills
vv, vc = spl["val"], spl["cal"]
vx = spl["val_wo_outlier"]
ev = np.sort(np.asarray(spl["val_err"]))
gv = spl["val_groups"]
N.update(val_n=str(spl["n_val"]), cal_n=str(spl["n_cal"]), val_bias=sg(vv["m_TC5"]["bias"], 1), val_mae=f(vv["m_TC5"]["mae"], 1),
         val_rmse=f(vv["m_TC5"]["rmse"], 1), val_max=f(vv["m_TC5"]["max"], 1), cal_bias=sg(vc["m_TC5"]["bias"], 1), cal_rmse=f(vc["m_TC5"]["rmse"], 1),
         valx_n=str(vx["n"]), valx_bias=sg(vx["bias"], 1), valx_rmse=f(vx["rmse"], 1), valx_max=f(vx["max"], 1),
         valx_lo=sg(ev[1], 1), valx_hi=sg(ev[-1], 1), v72_n=str(gv["to72"]["n"]), v72_bias=sg(gv["to72"]["bias"], 1), v72_rmse=f(gv["to72"]["rmse"], 1),
         v15_n=str(gv["from15"]["n"]), v15_bias=sg(gv["from15"]["bias"], 1), v15_rmse=f(gv["from15"]["rmse"], 1),
         v30_n=str(gv["to30"]["n"]), v30_rmse=f(gv["to30"]["rmse"], 1),
         vtop_bias=sg(vv["m_top"]["bias"], 1), vtop_rmse=f(vv["m_top"]["rmse"], 1), vboss_rmse=f(vv["m_boss"]["rmse"], 1), vboss_n=str(vv["m_boss"]["n"]))
assert abs(ev[0] - (-vv["m_TC5"]["max"])) < 1e-6      # the largest error is the one suspect fill to 30 MPa, and it is negative
oat = {r[0]: r for r in spl["oat"]}
o8 = lambda k: oat[k][1]
o5 = lambda k: oat[k][2]
N["tab_oat"] = table(["Change of one input", "Precooled fills: bias of the mean temperature, K", "Range, K", "State of charge bias, % points",
                      "Fills at 20 °C: TC-5 bias, K", "RMSE, K"],
                     [(("As simulated" if k == "base" else k[0].upper() + k[1:]), sg(o8(k)["bias"], 1), f"{sg(o8(k)['lo'], 1)} to {sg(o8(k)['hi'], 1)}",
                       sg(o8(k)["soc_bias"], 1), sg(o5(k)["bias"], 1) if o5(k) else "n.a.", f(o5(k)["rmse"], 1) if o5(k) else "n.a.") for k in oat]
                     + [("All five unpublished inputs sampled together (see text): median bias and 95 % band of the bias",
                         sg(L("precooled_mc")["p50"], 1), f"{sg(L('precooled_mc')['p025'], 1)} to {sg(L('precooled_mc')['p975'], 1)}", "n.a.", "n.a.", "n.a.")],
                     align=["l", "r", "r", "r", "r", "r"])
N.update(oat_in5=sg(o8("inlet gas 5 K colder")["bias"], 1), oat_in10=sg(o8("inlet gas 10 K colder")["bias"], 1),
         oat_in_slope=f((o8("inlet gas 5 K warmer")["bias"] - o8("inlet gas 5 K colder")["bias"]) / 10.0, 1),
         oat_liner_lo=sg(o8("liner 3 mm")["bias"], 1), oat_liner_hi=sg(o8("liner 6 mm")["bias"], 1),
         oat_boss_lo=sg(o8("boss area 1.5 times")["bias"], 1), oat_boss_hi=sg(o8("boss area halved")["bias"], 1),
         oat_lin=sg(o8("single linear ramp")["bias"], 1), oat_wall=sg(o8("wall starts 5 K warmer than the gas")["bias"], 1),
         oat5_in_lo=sg(o5("inlet gas 5 K colder")["bias"], 1), oat5_in_hi=sg(o5("inlet gas 5 K warmer")["bias"], 1),
         mdot_ts=f(spl["mdot_shape"]["mdot_max_two_stage"] * 1e3, 0), mdot_lin=f(spl["mdot_shape"]["mdot_max_linear"] * 1e3, 0))
other = max(abs(o8(k)["bias"] - o8("base")["bias"]) for k in oat if not k.startswith("inlet") and k != "base")
N["oat_other"] = f(np.ceil(other * 2) / 2, 1)

# robust constraint over the whole plausible region
frs = reg["fronts"]
N.update(reg_points=str(reg["n_points"]), reg_contour=str(len(reg["contour"])), reg_designs=str(sum(len(v["Tmax"]) for v in frs.values())),
         reg_fills=f"{reg['n_points'] * sum(len(v['Tmax']) for v in frs.values()):,}", reg_over=str(sum(v["n_over"] for v in frs.values())),
         reg_max=f(max(v["Tmax"].max() for v in frs.values()), 2), reg_n25=str(len(frs[25.0]["Tmax"])))
assert N["reg_over"] == "0" and all(a == (0.15, reg["contour"][0][1]) for v in frs.values() for a in v["arg"])
assert all(m["max_rise_with_beta"] < 0 and m["max_rise_with_ric"] < 0 for m in reg["monotone"].values())
ext = {round(r["beta"], 3): r for r in reg["extension"] if "lean" in r}
_ex = [r for r in reg["extension"] if r["beta"] < 0.15 - 1e-9 and "lean" in r]
_exn = [r for r in reg["extension"] if r["beta"] < 0.15 - 1e-9 and "lean" not in r]
N["ext_sentence"] = " ".join(["At $\\beta$ = %s ($Ri_c$ = %s) the compromise and least-electricity designs reach %s °C." % (("%g" % r["beta"]), f(r["Ri_c"], 2), f(max(r["lean"], r["knee"]), 1)) for r in _ex]
                             + (["For $\\beta$ = %s no value of $Ri_c$ keeps the calibration fill within the bound." % ", ".join("%g" % r["beta"] for r in _exn)] if _exn else []))
_ext_last = _ex[-1] if _ex else None
N.update(ext_b=("%g" % _ext_last["beta"]) if _ext_last else "n.a.", ext_T=f(max(_ext_last["lean"], _ext_last["knee"]), 1) if _ext_last else "n.a.")
N.update(ext10=f(max(ext[0.1]["lean"], ext[0.1]["knee"]), 1) if 0.1 in ext else "n.a.")

# other values of the bound, and the closure applied to other tanks
bb = {r["mult"]: r for r in bnd["bounds"]}
bde = lambda m: 100 * (1 - bb[m]["e_lean"] / bb[m]["e_ref"])
N["tab_bound"] = table(["Bound on the spread, K", "Multiple of the measured 3 K", "$Ri_c^{*}$ at $\\beta$ = 0.15", "J2601 fill, $T_{hot}^{weak}$, °C",
                        "Shortest robust fill, s", "Least $e_{st}$ at the J2601 fill time, kWh/kg", "Reduction against J2601, %"],
                       [(f(r["bound"], 1), f(m, 1), f(r["Ri_c"], 2), f(r["j2601_weak"], 1), f(r["t_fast"], 0), f(r["e_lean"], 3), f(bde(m), 1)) for m, r in sorted(bb.items())])
N.update(b6_de=f(bde(2.0), 1), b9_de=f(bde(3.0), 1), b12_de=f(bde(4.0), 1), b15_de=f(bde(5.0), 1), bound_K=f(mix["spread_max"], 0),
         bound_mult=f(mix["spread_max"] / mix["measured"], 0), bmin_de=f(min(bde(m) for m in bb), 1), bmax_de=f(max(bde(m) for m in bb), 1), b6_t=f(bb[2.0]["t_fast"], 0), b15_t=f(bb[5.0]["t_fast"], 0),
         b_tfast_lo=f(min(r["t_fast"] for r in bb.values()), 0), b_tfast_hi=f(max(r["t_fast"] for r in bb.values()), 0))
assert N["b12_de"] == N["rlean_de"] and abs(mix["spread_max"] - 12.0) < 1e-9
trows = [r for r in bnd["tanks"] if "244" not in r["name"]]
N["tab_tanks"] = table(["Tank and condition", "Fill time, s", "Lowest injector velocity, m/s", "Largest $Ri$ (calibrated)", "End-of-fill spread, calibrated closure, K",
                        "End-of-fill spread, weakest plausible mixing, K", "$T_{hot}$, weakest plausible mixing, °C"],
                       [(r["name"] + (" (5 MPa, 25 °C)" if r["name"].endswith(" L") else ""), f(r["cal"]["t"], 0), f(r["cal"]["u_min"], 1), f(r["cal"]["Ri_max"], 2),
                         f(r["cal"]["dT_end"], 1), f(r["weak"]["dT_end"], 1), f(r["weak"]["T_hot"], 1)) for r in trows])
tk = {r["name"]: r for r in trows}
N.update(tk141_cal=f(tk["141 L"]["cal"]["dT_end"], 1), tk141_weak=f(tk["141 L"]["weak"]["dT_end"], 1), tk40_weak=f(tk["141 L, 40 °C"]["weak"]["dT_end"], 1),
         tk60_weak=f(tk["60 L"]["weak"]["dT_end"], 1), tk60_u=f(tk["60 L"]["cal"]["u_min"], 1), tk174_weak=f(tk["174 L"]["weak"]["dT_end"], 1),
         tk141_u=f(tk["141 L"]["cal"]["u_min"], 0), lean_u=f(bnd["lean"]["cal"]["u_min"], 0), lean_spread_weak=f(bnd["lean"]["weak"]["dT_end"], 1))

# two-zone approximation: zone split, inlet split, tank shape, injector
def tz(key, v, d="lean", c="weak", q="T_hot"):
    return [r for r in tzc[key] if abs(r["v"] - v) < 1e-9][0][d][c][q]
N["tab_twozone"] = table(["Parameter", "Value", "$T_{hot}$, calibrated closure, °C", "$T_{hot}$, weakest plausible mixing, °C", "End-of-fill $T_u-T_l$, weakest mixing, K", "Lowest injector velocity, m/s"],
                         [(lab if i == 0 else "", fmt(r["v"]), f(r["lean"]["cal"]["T_hot"], 1), f(r["lean"]["weak"]["T_hot"], 1), sg(r["lean"]["weak"]["dT_end"], 1), f(r["lean"]["cal"]["u_min"], 1))
                          for key, lab, fmt in (("phi", "Upper-zone volume fraction $\\phi$", lambda v: f(v, 1)), ("chi", "Inlet fraction to the upper zone $\\chi$", lambda v: f(v, 2)),
                                                ("aspect", "Length-to-diameter ratio", lambda v: f(v, 0)), ("d_inj", "Injector diameter, mm", lambda v: f(v * 1e3, 0)))
                          for i, r in enumerate(tzc[key])])
phiT = [r["lean"]["weak"]["T_hot"] for r in tzc["phi"]]
chiT = [r["lean"]["weak"]["T_hot"] for r in tzc["chi"]]
N.update(phi_lo=f(min(phiT), 1), phi_hi=f(max(phiT), 1), chi_lo=f(min(chiT), 1), chi_hi=f(max(chiT), 1),
         asp2=f(tz("aspect", 2.0), 1), asp6=f(tz("aspect", 6.0), 1), d3=f(tz("d_inj", 0.003), 1), d8=f(tz("d_inj", 0.008), 1), d10=f(tz("d_inj", 0.010), 1),
         d8_u=f(tz("d_inj", 0.008, c="cal", q="u_min"), 1), d10_u=f(tz("d_inj", 0.010, c="cal", q="u_min"), 1), d10_spread=f(tz("d_inj", 0.010, q="dT_end"), 0),
         np_Tu=f(tzc["no_precool"]["Tu"], 0), np_Tl=f(tzc["no_precool"]["Tl"], 0), np_low_s=f(tzc["no_precool"]["lower_hotter_s"], 0))
assert chiT[0] == max(chiT)       # the axial inlet assigned to the lower zone is the most severe arrangement

# the optimised fills applied to tanks they were not designed for
N["tab_known"] = table(["Tank or initial state", "SAE J2601 table fill", "Robust, shortest", "Robust, compromise", "Robust, least $e_{st}$"],
                       [(r["name"][0].upper() + r["name"][1:], *[f(r[d]["T_weak"], 1) for d in ("j2601", "fast", "knee", "lean")]) for r in tkn["rows"]])
kn = {r["name"]: r for r in tkn["rows"]}
off = [r for r in tkn["rows"][1:]]
N.update(kn_soak10=f(kn["tank and gas 10 K above ambient"]["lean"]["T_weak"], 1), kn_soak20=f(kn["tank and gas 20 K above ambient"]["lean"]["T_weak"], 1),
         kn_p2=f(kn["initial pressure 2 MPa"]["lean"]["T_weak"], 1), kn_174=f(kn["174 L tank (7.0 kg)"]["lean"]["T_weak"], 1),
         kn_n_off=str(len(off)), kn_n_fail=str(sum(max(r["knee"]["T_weak"], r["lean"]["T_weak"]) > 85.0 for r in off)),
         kn_j_max=f(max(r["j2601"]["T_weak"] for r in off), 1), kn_j_max_noinj=f(max(r["j2601"]["T_weak"] for r in off if "injector" not in r["name"]), 1),
         kn_fast_max=f(max(r["fast"]["T_weak"] for r in off), 1), kn_lean_max=f(max(r["lean"]["T_weak"] for r in off if "injector" not in r["name"]), 1))

# precooler capacity and response
pf = pcl["front"]
r25, r40, r0_ = pf[25.0][1:], pf[40.0][1:], pf[0.0][1:]
capd = {r["Q"]: r for r in pcl["capacity"]}
lag = {(r["tau"], r["warm"]): r for r in pcl["lag"]}
ofs = {r["dT"]: r for r in pcl["offset"]}
lim25 = r25[:, 1] > 0.5
N.update(pc_n_lim=str(int(lim25.sum())), pc_t_lim=f(r25[lim25][:, 0].max(), 0), pc_share=f(100 * (r25[:, 1] / r25[:, 0]).max(), 0),
         pc_fast_tcap=f(capd[60.0]["fast"]["t_cap"], 0), pc_dT_mean=f(r25[:, 4].max(), 1), pc_peak_ideal=f(r25[:, 6].max(), 0),
         pc_lean_peak=f(robP["lean"]["Qpc_max"], 0), pc_knee_peak=f(robP["knee"]["Qpc_max"], 0),
         pc_lk_peak=f(max(robP["lean"]["Qpc_max"], robP["knee"]["Qpc_max"]), 0),
         pc40_share=f(100 * (r40[:, 1] / r40[:, 0]).max(), 0), pc40_dT=f(r40[:, 4].max(), 1), pc40_peak=f(r40[:, 6].max(), 0), pc0_peak=f(r0_[:, 6].max(), 0),
         pc45_lean=f(capd[45.0]["lean"]["T_weak"], 1), pc45_knee=f(capd[45.0]["knee"]["T_weak"], 1), pc45_fast_t=f(capd[45.0]["fast"]["t"], 0),
         pc45_fast_T=f(capd[45.0]["fast"]["T_weak"], 1), pc30_fast_T=f(capd[30.0]["fast"]["T_weak"], 1), pc30_lean=f(capd[30.0]["lean"]["T_weak"], 1),
         pc90_fast_t=f(capd[90.0]["fast"]["t"], 0), pc90_fast_T=f(capd[90.0]["fast"]["T_weak"], 1),
         lagc30=f(lag[(30.0, False)]["lean"]["T_weak"], 1), lagw5=f(lag[(5.0, True)]["lean"]["T_weak"], 1), lagw10=f(lag[(10.0, True)]["lean"]["T_weak"], 1),
         lagw30=f(lag[(30.0, True)]["lean"]["T_weak"], 1), lagw10_j=f(lag[(10.0, True)]["j2601"]["T_weak"], 1), lagw30_j=f(lag[(30.0, True)]["j2601"]["T_weak"], 1),
         lagw5_t=f(lag[(5.0, True)]["t_window"], 0), lagw10_t=f(lag[(10.0, True)]["t_window"], 0), lagw30_t=f(lag[(30.0, True)]["t_window"], 0),
         ofs_slope=f((ofs[5.0]["lean"]["T_weak"] - ofs[0.0]["lean"]["T_weak"]) / 5.0, 1), ofs1=f(ofs[1.0]["lean"]["T_weak"], 1))
qs = [15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 1e9]
N["tab_pc_cap"] = table(["Capacity, kW", "J2601: $T$", "Shortest: $t_f$", "$T$", "$t_{cap}$", "Compromise: $T$", "$t_{cap}$", "Least $e_{st}$: $T$", "$t_{cap}$"],
                        [("unlimited" if q > 1e6 else f(q, 0), f(capd[q]["j2601"]["T_weak"], 1), (f(capd[q]["fast"]["t"], 0) if capd[q]["fast"]["t"] < 899.0 else "not completed"), f(capd[q]["fast"]["T_weak"], 1), f(capd[q]["fast"]["t_cap"], 0),
                          f(capd[q]["knee"]["T_weak"], 1), f(capd[q]["knee"]["t_cap"], 0), f(capd[q]["lean"]["T_weak"], 1), f(capd[q]["lean"]["t_cap"], 0)) for q in qs])
N["tab_pc_lag"] = table(["$\\tau$, s", "Start", "Time to −33 °C, s", "J2601", "Shortest", "Compromise", "Least $e_{st}$"],
                        [(f(k[0], 0), "ideal" if k[0] == 0 else ("warm" if k[1] else "cold"), "" if not k[1] else f(r["t_window"], 0),
                          *[f(r[d]["T_weak"], 1) for d in ("j2601", "fast", "knee", "lean")]) for k, r in lag.items()],
                        align=["r", "l", "r", "r", "r", "r", "r"])

# compressor, intercooling, auxiliary power
cr = {r["name"]: r for r in cmp_["rows"]}
N["tab_comp"] = table(["Case", "J2601 fill, kWh/kg", "Robust least $e_{st}$, kWh/kg", "Saving, kWh/kg", "Saving, %"],
                      [({"base": "As in Table 1 ($\\eta_s$ = 0.70, 5 stages, coolers at ambient + 10 K)", "eta_s 0.50": "$\\eta_s$ = 0.50", "eta_s 0.60": "$\\eta_s$ = 0.60",
                         "eta_s 0.80": "$\\eta_s$ = 0.80", "intercooler 20 K": "Coolers at ambient + 20 K", "intercooler 30 K": "Coolers at ambient + 30 K",
                         "3 stages": "3 stages", "4 stages": "4 stages", "auxiliary 0.2 kWh/kg": "Auxiliary electricity 0.2 kWh/kg", "auxiliary 0.5 kWh/kg": "Auxiliary electricity 0.5 kWh/kg",
                         "auxiliary 1.0 kWh/kg": "Auxiliary electricity 1.0 kWh/kg", "refrigeration work x 0.5": "Refrigeration work halved (COP doubled)",
                         "refrigeration work x 2.0": "Refrigeration work doubled (COP halved)",
                         "worst combination": "$\\eta_s$ = 0.50, coolers + 30 K, auxiliary 0.5 kWh/kg, refrigeration work halved"}[k],
                        f(r["j"]["e"], 2), f(r["lean"]["e"], 2), f(r["lean"]["d_abs"], 2), f(r["lean"]["d_rel"], 1)) for k, r in cr.items()])
N.update(cmp_abs=f(cr["base"]["lean"]["d_abs"], 2), cmp50=f(cr["eta_s 0.50"]["lean"]["d_rel"], 1), cmp80=f(cr["eta_s 0.80"]["lean"]["d_rel"], 1),
         cmp_aux05=f(cr["auxiliary 0.5 kWh/kg"]["lean"]["d_rel"], 1), cmp_aux1=f(cr["auxiliary 1.0 kWh/kg"]["lean"]["d_rel"], 1),
         cmp_worst=f(cr["worst combination"]["lean"]["d_rel"], 1), cmp_cop2=f(cr["refrigeration work x 2.0"]["lean"]["d_rel"], 1),
         cmp_e50=f(cr["eta_s 0.50"]["j"]["e"], 2), cmp_e80=f(cr["eta_s 0.80"]["j"]["e"], 2),
         rlean_er=f(robP["lean"]["e_ref"], 2), rlean_ec=f(robP["lean"]["e_comp"], 2), er_red=f(100 * (1 - robP["lean"]["e_ref"] / r0["e_ref"]), 0),
         rfast_e=f(robP["fast"]["e_station"], 2), rfast_de=f(100 * (robP["fast"]["e_station"] / r0["e_station"] - 1), 1))
assert max(abs(r["lean"]["d_abs"] - cr["base"]["lean"]["d_abs"]) for k, r in cr.items() if "refrigeration" not in k and "worst" not in k) < 0.005

# numerical checks
pj = nck["projection"]
tl_ = nck["tol"]
base_row = tl_[np.argmin(np.abs(tl_[:, 0] - 1.0))]
dev = lambda rows: float(np.max(np.abs(rows[:, [2, 3, 7, 8]] - base_row[[2, 3, 7, 8]])))
ff = nck["front_fine"]
dts_all = np.array([(r[0], r[2]) for r in num["dt"]])
N.update(pj_fills=str(pj["fills"]), pj_steps=f"{pj['steps'] / 1e6:.1f}", pj_mean=f(pj["iter_mean"], 1), pj_max=str(pj["iter_max"]), pj_mix=str(pj["mix_limited"]),
         tol_dev=("%.0e" % dev(tl_[tl_[:, 0] <= 1e3])).replace("e-0", "e-"), tol_dev4=("%.0e" % dev(tl_[tl_[:, 0] >= 1e4])).replace("e-0", "e-"),
         fo_max=f(nck["fourier"][0.05]["Fo_max"], 2), fo_n=str(nck["fourier"][0.05]["n"]), fo_dx=f(nck["fourier"][0.05]["dx_min_mm"], 2),
         dt_coarse=f(abs(dts_all[0, 1] - dts_all[-1, 1]), 2),
         dtl_weak=f(np.ptp(nck["dt_lean"][nck["dt_lean"][:, 0] <= 0.05][:, 3]), 3), dtl_e=f(100 * np.ptp(nck["dt_lean"][:, 4]) / nck["dt_lean"][2, 4], 3),
         fine_dt=f(np.abs(ff[:, 0]).max(), 2), fine_de=f(100 * np.abs(ff[:, 1] / ff[:, 8]).max(), 3), fine_dT=f(max(np.abs(ff[:, 2]).max(), np.abs(ff[:, 3]).max()), 2),
         fine_over=str(int((np.maximum(ff[:, 4], ff[:, 5]) > 85.0 + 1e-9).sum())))
assert pj["residual_max"] < 1.0 and N["pj_mix"] == "0" and N["fine_over"] == "0"
sci = lambda s: "$" + s.split("e")[0] + "\\times10^{" + s.split("e")[1] + "}$"
N["tol_dev"], N["tol_dev4"] = sci(N["tol_dev"]), sci(N["tol_dev4"])
N["tab_tol"] = table(["Tolerance, Pa", "Iterations per step", "J2601 fill: $T_{hot}$, °C", "Least-$e_{st}$ design: $T_{hot}$, °C", "$T_{hot}^{weak}$, °C", "$e_{st}$, kWh/kg"],
                     [(("%g" % r[0]), f(r[5], 2), f(r[2], 5), f(r[7], 5), f(r[8], 5), f(r[9], 5)) for r in tl_])
if "gens160" in nck:
    Fg = nck["gens160"]["F"]
    tgg = np.linspace(max(F1[:, 0].min(), Fg[:, 0].min()), 420.0, 200)
    dg = envelope(Fg, tgg) / envelope(F1, tgg) - 1
    N.update(g160_lo=f(100 * np.nanmin(dg), 1), g160_hi=f(100 * np.nanmax(dg), 1), g160_abs=f(100 * np.nanmax(np.abs(dg)), 1), g160_t=f(Fg[:, 0].min(), 0),
             g160_lean=f(100 * (1 - Fg[Fg[:, 0] <= r0["t"] + 1e-9, 1].min() / r0["e_station"]), 1))
# validation metrics, calibration fills and independent fills kept apart (Table 3)
val_rows = spl["val"]["rows"]
ev_all = np.asarray(spl["val"]["Tu"]) - np.array([r[5] for r in val_rows])
ix72 = [i for i, r in enumerate(val_rows) if r[2] > 70]
blank = lambda label: (label, "", "", "", "", "", "")
N["tab_val"] = table(
    ["Quantity (source)", "n", "Bias", "MAE", "RMSE", "Max", "Unit"],
    [blank("*Calibration fills (29 L)*"),
     mrow("Boss maximum, fitted ([A11] Table 1)", val["tab_cal"]["m_boss"]),
     mrow("TC-5 at end of fill, not fitted", vc["m_TC5"]),
     blank("*Independent fills*"),
     mrow("TC-5 at end of fill, 29 L ([A11] Tables 1 to 3)", vv["m_TC5"]),
     mrow("same, without one fill (see text)", vx),
     mrow("same, fills to 72 MPa", gv["to72"]),
     mrow("Outer wall maximum, same fills", vv["m_top"]),
     mrow("Boss maximum, same fills", vv["m_boss"]),
     mrow("History, gas at 20 °C ([A13] Fig. 11a)", h["amb"]["m"]),
     mrow("History, gas at −30 °C ([A13] Fig. 11a)", h["pre"]["m"]),
     mrow("Final state of charge, precooled ([A13] Table 8)", t8["m"], "% points"),
     mrow("Final mean temperature, precooled", t8T["m"]),
     ("TC2 at end of fill, 244 L, two fills with two inlet cases each ([@kuroki23])", len(err244), sg(np.mean(err244), 1), f(np.mean(np.abs(err244)), 1),
      f(np.sqrt(np.mean(np.square(err244))), 1), f(max(abs(e) for e in err244), 1), "K")],
    align=["l", "r", "r", "r", "r", "r", "l"])
N["tab_val_full"] = table(
    ["Quantity (source)", "n", "Bias", "MAE", "RMSE", "Max", "Unit"],
    [blank("*Calibration fills (29 L tank)*"),
     mrow("Boss maximum, four fills of position A: fitted, gives $A_{boss}$ ([A11] Table 1)", val["tab_cal"]["m_boss"]),
     ("Zone temperature difference at the end, fill of [A11] Fig. 5: fitted, gives $\\beta$", 1, sg(h["fig5"]["dT_end"] - 3.0, 1), "", "", "", "K"),
     mrow("TC-5 at end of fill, the five calibration fills (not fitted)", vc["m_TC5"]),
     mrow("Gas temperature history, thermocouples TC-1 to TC-6, fill of [A11] Fig. 5 (not fitted)", h["fig5"]["m"]),
     blank("*Independent validation fills*"),
     mrow("TC-5 at end of fill, 29 L tank, gas at 20 °C ([A11] Tables 1 to 3)", vv["m_TC5"]),
     mrow("same, without the fill from 2.23 to 29.72 MPa in 5.17 min", vx),
     mrow("same, fills to 72 MPa", gv["to72"]),
     mrow("same, fills from 15 MPa to 69 MPa", gv["from15"]),
     mrow("same, fills to 30 MPa", gv["to30"]),
     ("same, single linear ramp assumed", spl["n_val"], sg(o5("single linear ramp")["bias"], 1), "", f(o5("single linear ramp")["rmse"], 1), "", "K"),
     mrow("Outer wall surface, maximum, same fills", vv["m_top"]),
     mrow("Boss, maximum, same fills", vv["m_boss"]),
     ("Final tank-average temperature, 12 repeated fills ([A13] Table 7)", 1, sg(rp["T_end"] - 86.9, 1), "", "", "", "K"),
     ("Final temperature, 19 L tank, 350 cycles ([A13] Table 6)", 1, sg(c19["T_end"] - 83.1, 1), "", "", "", "K"),
     mrow("Tank-average temperature history, gas at 20 °C ([A13] Fig. 11a)", h["amb"]["m"]),
     mrow("Tank-average temperature history, gas at −30 °C ([A13] Fig. 11a)", h["pre"]["m"]),
     mrow("Pressure history, both fills of [A13] Fig. 11a (imposed)", hP, "MPa"),
     mrow("Final state of charge, six precooled fills ([A13] Table 8)", t8["m"], "% points"),
     mrow("Final mean temperature of the same fills, from pressure and state of charge", t8T["m"]),
     ("TC2 at end of fill, 244 L tank, two precooled fills, two inlet cases each ([@kuroki23])", len(err244), sg(np.mean(err244), 1), f(np.mean(np.abs(err244)), 1),
      f(np.sqrt(np.mean(np.square(err244))), 1), f(max(abs(e) for e in err244), 1), "K"),
     blank("*All 23 tabulated fills of the 29 L tank (calibration and independent together)*"),
     mrow("TC-5 at end of fill", ts["m_TC5"]),
     mrow("TC-5 at end of fill, boss heat sink removed", val["tab_noboss"]["m_TC5"])],
    align=["l", "r", "r", "r", "r", "r", "l"])
N["tab_bounds"] = table(
    ["Data set (independent fills)", "n", "Bias, K", "Range, K", "Use in this work"],
    [("29 L, gas at 20 °C, TC-5 (upper zone)", len(ev_all), sg(ev_all.mean(), 1), f"{sg(ev_all.min(), 1)} to {sg(ev_all.max(), 1)}", "model conservative on average"),
     ("same, without the fill discussed in Section S3.2", len(ev_all) - 1, sg(np.sort(ev_all)[1:].mean(), 1), f"{sg(np.sort(ev_all)[1], 1)} to {sg(ev_all.max(), 1)}", "error range of the local temperature"),
     ("29 L, fills to 72 MPa, TC-5", len(ix72), sg(ev_all[ix72].mean(), 1), f"{sg(ev_all[ix72].min(), 1)} to {sg(ev_all[ix72].max(), 1)}", "closest to a full vehicle fill"),
     ("29 L, precooled, mean temperature implied by $P$ and SOC", len(e8), sg(e8.mean(), 1), f"{sg(e8.min(), 1)} to {sg(e8.max(), 1)}", "error measure for precooled fills"),
     ("29 L, precooled history, end of fill (figure)", 1, N["pre_end"], "", "inlet history uncertain, not used"),
     ("29 L, histories, first 50 s", 2, "", f"up to {sg(max(early('amb'), early('fig5')), 1)} (20 °C gas)", "not active: maximum at end of fill"),
     ("244 L, TC2, inlet at reported minimum", 2, "", f"{sg(err244[0], 1)}, {sg(err244[2], 1)}", "extrapolation check"),
     ("244 L, TC2, inlet 10 K warmer", 2, "", f"{sg(err244[1], 1)}, {sg(err244[3], 1)}", "extrapolation check")],
    align=["l", "r", "r", "l", "l"])
N.update(nlean_e3=f(nomP["lean"]["e_station"], 3), rlean_e3=f(robP["lean"]["e_station"], 3), rfast_e3=f(robP["fast"]["e_station"], 3), ref_e3=f(r0["e_station"], 3),
         joint_dt=f(float(N["rfast_dt"]) - float(N["ramp_dt"]), 0), joint_de=f(float(N["int_de"]) - float(N["pre_de"]), 1))
N.update(reg_inside=str(int(reg["inside"].sum())), kn_soak_ex=f(kn["tank and gas 20 K above ambient"]["lean"]["T_weak"] - 85.0, 1))
N.update(reg_margin=f(85.0 - max(v["Tmax"].max() for v in frs.values()), 3), v72_lo=sg(ev_all[ix72].min(), 1), v72_hi=sg(ev_all[ix72].max(), 1))
# summary of the checks (Table 5)
lw0 = chk(robC["lean"])
slope_T_pre = (ofs[5.0]["lean"]["T_weak"] - ofs[0.0]["lean"]["T_weak"]) / 5.0
N.update(rob_lean_weak=f(lw0, 1), sp_lo=f(e8.min() / slope_T_pre, 0), sp_hi=f(e8.max() / slope_T_pre, 0),
         bound_span=f(max(float(f(bde(m), 1)) for m in bb) - min(float(f(bde(m), 1)) for m in bb), 1))
dash = "–"
import numba as _nb, CoolProp as _cp, platform as _pf
N.update(v_py=_pf.python_version().rsplit(".", 1)[0], v_numba=_nb.__version__, v_coolprop=_cp.__version__)
# slope of the station electricity with the set point at the J2601 ramp rate (from the envelope maps)
mp = L("maps")[25.0]
jr = int(np.argmin(np.abs(mp["r"] - 18.5)))
slope_e = -np.polyfit(mp["tp"], mp["Z"][:, jr, 2], 1)[0]                      # kWh/kg less for each kelvin of warmer set point
slope_T = (ofs[5.0]["lean"]["T_weak"] - ofs[0.0]["lean"]["T_weak"]) / 5.0
N.update(de_dT=f(1000 * slope_e, 0), bias_e_lo=f(100 * slope_e * e8.min() / slope_T / r0["e_station"], 1),
         bias_e_hi=f(100 * slope_e * e8.max() / slope_T / r0["e_station"], 1))

# ---- further checks (run_checks2.py) -------------------------------------------------------------------------------------
# consistent printing of the headline electricity values: four decimals, so that every percentage printed next to them
# follows from the printed values (checked again in audit_numbers.py)
N.update(ref_e4=f(r0["e_station"], 4), nlean_e4=f(nomP["lean"]["e_station"], 4), rlean_e4=f(robP["lean"]["e_station"], 4),
         rfast_e4=f(robP["fast"]["e_station"], 4),
         nlean_de2=f(red_e(nomP["lean"], r0), 2), rlean_de2=f(red_e(robP["lean"], r0), 2),
         price_pp=f(red_e(nomP["lean"], r0) - red_e(robP["lean"], r0), 2),
         ref_cost3=f(r0["c_op"], 3), cap40_3=f(u[i40, 2], 3), cap_ratio=f(u[i40, 2] / r0["c_op"], 2),
         ref_Tmix=f(r0["T_bulk"], 1))
assert N["price_e"] == f(100 * (float(N["rlean_e4"]) / float(N["nlean_e4"]) - 1), 1)
# the J2601 margin under the nominal and under the weakest plausible closure
jweak = {T: chk(opt[T]["ref_check"]) for T in (0.0, 25.0, 40.0)}
N.update(jw_lo=f(min(jweak.values()), 1), jw_hi=f(max(jweak.values()), 1))
N.update(jmargin_w_lo=f(85 - float(N["jw_hi"]), 1), jmargin_w_hi=f(85 - float(N["jw_lo"]), 1))
# Fig. 8(d) takes the least-electricity design at up to 10 % more time than the J2601 fill, Table S amb at up to the J2601 time
d8 = {T: (red_e(opt[T]["robust"]["picks"]["lean10"], opt[T]["ref"]), red_e(opt[T]["robust"]["picks"]["lean"], opt[T]["ref"])) for T in (0.0, 25.0, 40.0)}
same8 = [T for T in d8 if f(d8[T][0], 1) == f(d8[T][1], 1)]
diff8 = [T for T in d8 if T not in same8]
_tl = lambda Ts: " and ".join("%s °C" % f(T, 0) for T in Ts)
N["f8d_note"] = ((("the two agree at %s and " % _tl(same8)) if same8 else "") +
                 ("differ at " + " and ".join("%s °C (%s against %s %%)" % (f(T, 0), f(d8[T][0], 1), f(d8[T][1], 1)) for T in diff8) if diff8 else "agree at all three temperatures"))
# wall grid used at the standard step
from h2lab.research.twozone import Wall as _Wall
_dx, _kw, _ = _Wall().grid(0.05)
N.update(n_wall=str(len(_dx)), n_wall_liner=str(int((_kw == _Wall().k_liner).sum())), n_wall_cfrp=str(int((_kw == _Wall().k_cfrp).sum())),
         n_liner_max=str(_Wall().n_liner), node_lo=str(num["nodes"][0][0]), node_hi=str(num["nodes"][-1][0]),
         node_a=str(num["nodes"][2][0]))
assert N["n_wall"] == N["fo_n"]
# the uncertainty budget of the 6 K bound: reading error of each trace and thermocouple error of each sensor
READ, TCU, SPREAD = 2.0, 2.2, 3.0          # K: Table S data (figure reading), [A11] (thermocouple), measured spread used
quad, lin = np.sqrt(2 * READ ** 2 + 2 * TCU ** 2), 2 * READ + 2 * TCU
N.update(bud_quad=f(quad, 1), bud_quad_tot=f(SPREAD + quad, 1), bud_lin=f(lin, 1), bud_lin_tot=f(SPREAD + lin, 1))
# the fills designed for the base bound under the closures of the other bounds, and the smaller-bound fronts under the base closure
bxr = L("bound_cross")
bx = {r["bound"]: r for r in bxr["rows"]}
B15 = 5.0 * mix["measured"]
N.update(bx15_n=str(bx[B15]["n_over"]), bx15_over=f(bx[B15]["over_max"], 1), bx15_lean=f(bx[B15]["lean"], 1), bx15_knee=f(bx[B15]["knee"], 1),
         bx15_fast=f(bx[B15]["fast"], 1), bx15_j=f(bx[B15]["j2601"], 1), bx_n=str(bx[B15]["n"]))
assert all(bx[B]["n_over"] == 0 for B in bx if B <= mix["spread_max"] + 1e-9)
lw = {r["bound"]: r for r in bxr["lower"]}
N.update(lw6_n=str(lw[6.0]["n_over"]), lw9_n=str(lw[9.0]["n_over"]), lw6_over=f(lw[6.0]["over_max"], 1), lw9_over=f(lw[9.0]["over_max"], 1),
         lw_n=str(lw[6.0]["n"]))
N["tab_bxcross"] = table(["Closure ($\\beta$ = 0.15) of the bound", "$Ri_c$", "Designs above 85 °C", "Largest excess, K", "J2601", "Robust, shortest",
                          "Robust, compromise", "Robust, least $e_{st}$"],
                         [(f(B, 1) + " K", f(r["Ri_c"], 2), f"{r['n_over']} of {r['n']}", f(max(r["over_max"], 0.0), 1) if r["n_over"] else "none",
                           f(r["j2601"], 1), f(r["fast"], 1), f(r["knee"], 1), f(r["lean"], 1)) for B, r in sorted(bx.items())])
# inlet split for all selected designs and ambient temperatures
chr_ = L("chi")["rows"]
assert all(r["argmax"] == 0.0 for r in chr_)
assert all((z == "lower") == (c > 0.5) for r in chr_ for c, z in zip(r["chi"], r["hot_zone"]))
dn_name = {"j2601": "SAE J2601", "fast": "Robust, shortest", "knee": "Robust, compromise", "lean": "Robust, least $e_{st}$"}
N["tab_chi"] = table(["$T_{amb}$, °C", "Design"] + [f(c, 2).rstrip("0").rstrip(".") for c in chr_[0]["chi"]],
                     [(f(r["T_amb"], 0), dn_name[r["design"]], *[f(v, 1) for v in r["T_weak"]]) for r in chr_])
N.update(chi_cases=str(len(chr_)), chi_vals=str(len(chr_[0]["chi"])))
# refrigerants
rfr = {r["name"]: r for r in L("refrigerant")["rows"]}
rname = {"R134a": "R-134a", "R404A": "R-404A", "R507A": "R-507A", "Propane": "Propane (R-290)", "R1234yf": "R-1234yf"}
N["tab_refr"] = table(["Refrigerant", "Evap. pressure at −48 °C, bar", "J2601 fill: $e_{st}$, kWh/kg", "$e_r$, kWh/kg", "Robust least $e_{st}$, kWh/kg",
                       "Saving, kWh/kg", "Saving, %"],
                      [(rname[k], f(r["p_evap_j"], 2), f(r["j_e"], 3), f(r["j_er"], 3), f(r["l_e"], 3), f(r["d_abs"], 3), f(r["d_rel"], 1)) for k, r in rfr.items()])
N.update(rf134_p=f(rfr["R134a"]["p_evap_j"], 2), rf404_p=f(rfr["R404A"]["p_evap_j"], 2), rf507_p=f(rfr["R507A"]["p_evap_j"], 2),
         rf404_je=f(rfr["R404A"]["j_e"], 3), rf404_d=f(rfr["R404A"]["d_abs"], 4), rf404_rel=f(rfr["R404A"]["d_rel"], 1),
         rf507_rel=f(rfr["R507A"]["d_rel"], 1), rfpr_d=f(rfr["Propane"]["d_abs"], 3), rfpr_rel=f(rfr["Propane"]["d_rel"], 1),
         rfyf_d=f(rfr["R1234yf"]["d_abs"], 3), rfyf_rel=f(rfr["R1234yf"]["d_rel"], 1), rf134_d=f(rfr["R134a"]["d_abs"], 3),
         rf134_rel=f(rfr["R134a"]["d_rel"], 1), rf_max_rel=f(max(r["d_rel"] for r in rfr.values()), 1))
# compressor efficiency by bank
cm = L("comp_map")
bm = cm["bank_mass"]
N["tab_cmap"] = table(["$\\eta_s$ of the low, medium and high bank", "J2601 fill: $e_{st}$, kWh/kg", "Least $e_{st}$: saving, kWh/kg", "Saving, %",
                       "Shortest fill: change against J2601, %"],
                      [(", ".join(f(e, 2) for e in r["etas"]), f(r["e_j"], 3), f(r["lean"]["d_abs"], 3), f(r["lean"]["d_rel"], 1), sg(-r["fast"]["d_rel"], 1))
                       for r in cm["combos"]])
N.update(cm_abs_lo=f(cm["lean_abs"][0], 3), cm_abs_hi=f(cm["lean_abs"][1], 3), cm_rel_lo=f(cm["lean_rel"][0], 1), cm_rel_hi=f(cm["lean_rel"][1], 1),
         cm_fast_less=f(cm["fast_rel"][1], 1), cm_fast_more=f(-cm["fast_rel"][0], 1),
         bm_j=" / ".join(f(x, 2) for x in bm["j"]), bm_l=" / ".join(f(x, 2) for x in bm["lean"]), bm_f=" / ".join(f(x, 2) for x in bm["fast"]))
assert cm["fast_rel"][1] > 0 > cm["fast_rel"][0]
_c05 = [r for r in cm["combos"] if all(abs(e - 0.5) < 1e-9 for e in r["etas"])][0]
N.update(cm05_abs=f(_c05["lean"]["d_abs"], 3), cm05_rel=f(_c05["lean"]["d_rel"], 1))
# joint sampling of the unpublished inputs of the precooled fills
pm = L("precooled_mc")
N.update(pmc_n=str(pm["n"]), pmc_lo=sg(pm["p025"], 1), pmc_med=sg(pm["p50"], 1), pmc_hi=sg(pm["p975"], 1), pmc_pos=f(100 * pm["frac_pos"], 1),
         pmc_corr=f(pm["corr"][0], 2))
# heat exchanger block
hx = L("hx_block")
hf = {r["design"]: r for r in hx["follow"]}
hc = {r["design"]: r for r in hx["const"]}
hs = {r["name"]: r for r in hx["sens"]}
hb = {(r["design"], r["Q"]): r for r in hx["b2b"]}
hi_ = hx["ideal"]
import CoolProp.CoolProp as _CP
def _ntu_fac(P, T=250.0):
    g = lambda q: _CP.PropsSI(q, "P", P, "T", T, "Hydrogen")
    return (g("L")) ** 0.6 * (1.0 / g("V")) ** 0.4 * (1.0 / g("C")) ** 0.6
N.update(hx_C=f(hx["C"] / 1e6, 2), hx_Q=f(hx["chiller"] / 1e3, 0), hx_cool_h=f(hx["cooldown_h"], 2),
         hx_fl_lean=f(hf["lean"]["T_weak"], 1), hx_id_lean=f(hi_["lean"]["T_weak"], 1), hx_rise_max=f(max(r["blk_rise"] for r in hx["follow"]), 1),
         hx_fl_knee=f(hf["knee"]["T_weak"], 1), hx_fl_fast=f(hf["fast"]["T_weak"], 1), hx_fl_j=f(hf["j2601"]["T_weak"], 1),
         hx_Tb_lean=f(hc["lean"]["T_block"], 1), hx_Tb_knee=f(hc["knee"]["T_block"], 1), hx_e_lean=f(hc["lean"]["e"], 3), hx_id_e_lean=f(hi_["lean"]["e"], 3),
         hx_e_knee=f(hc["knee"]["e"], 3), hx_e_j=f(hc["j2601"]["e"], 3), hx_id_e_j=f(hi_["j2601"]["e"], 3),
         hx_save=f(100 * (1 - hc["lean"]["e"] / hc["j2601"]["e"]), 1), hx_save_abs=f(hc["j2601"]["e"] - hc["lean"]["e"], 3),
         hx_er_j=f(hc["j2601"]["e_r"], 2), hx_ntu2=f(hs["NTU 2"]["T_weak"], 1), hx_eps2=f(hs["NTU 2"]["eps_min"], 2), hx_ntu5=f(hs["NTU 5"]["T_weak"], 1),
         hx_eps3=f(hs["base"]["eps_min"], 2), hx_ddel=f(hs["base"]["dT_del_max"], 1), hx_warm5=f(hs["block 5 K warm at the start"]["T_weak"], 1),
         hx_amb=f(hs["block at ambient at the start"]["T_weak"], 0), hx_500=f(hs["block 500 kg"]["T_weak"], 1), hx_1000=f(hs["block 1000 kg"]["T_weak"], 1),
         hx_ch20=f(hs["chiller 20 kW"]["T_weak"], 1), hx_ch8=f(hs["chiller 8 kW"]["T_weak"], 1), hx_ch8_rise=f(hs["chiller 8 kW"]["blk_rise"], 1),
         hx_b2b8_lean=f(hb[("lean", 8e3)]["rise_per_fill"], 1), hx_b2b8_j=f(hb[("j2601", 8e3)]["rise_per_fill"], 1), hx_b2b8_fast=f(hb[("fast", 8e3)]["rise_per_fill"], 1),
         hx_load_j=f(hb[("j2601", 13e3)]["mean_load_kW"], 1), hx_load_lean=f(hb[("lean", 13e3)]["mean_load_kW"], 1),
         hx_load_knee=f(hb[("knee", 13e3)]["mean_load_kW"], 1), hx_load_fast=f(hb[("fast", 13e3)]["mean_load_kW"], 1),
         hx_b2b_fast=f(hb[("fast", 13e3)]["rise_per_fill"], 1), hx_b2b_fast20=f(hb[("fast", 20e3)]["rise_per_fill"], 2),
         hx_ntu_p10=f(_ntu_fac(10e6) / _ntu_fac(70e6), 2))
assert hs["base"]["T_weak"] < 85.0 + 1e-3 and hf["lean"]["T_weak"] < 85.0
hrow = lambda lab, r, ref=None: (lab, f(r["T_weak"], 1), f(r["e"], 3), f(r.get("blk_rise", float("nan")), 1) if "blk_rise" in r else "n.a.",
                                 f(r["eps_min"], 2) if "eps_min" in r else "n.a.", f(r["dT_del_max"], 1) if "dT_del_max" in r else "n.a.")
N["tab_hx"] = table(["Case", "$T_{hot}^{weak}$, °C", "$e_{st}$, kWh/kg", "Block warming in the fill, K", "Lowest effectiveness", "Largest $T_{del}-T_{blk}$, K"],
                    [("*Ideal precooler (Eq. 4)*", "", "", "", "", "")]
                    + [("   " + dn_name[d].replace("SAE ", ""), f(hi_[d]["T_weak"], 1), f(hi_[d]["e"], 3), "n.a.", "n.a.", "n.a.") for d in ("j2601", "fast", "knee", "lean")]
                    + [("*Block chilled towards the set-point profile*", "", "", "", "", "")]
                    + [hrow("   " + dn_name[d].replace("SAE ", ""), hf[d]) for d in ("j2601", "fast", "knee", "lean")]
                    + [("*One constant block temperature*", "", "", "", "", "")]
                    + [hrow("   " + dn_name[d].replace("SAE ", "") + (" (−40 °C)" if d in ("j2601", "fast") else " (" + f(hc[d]["T_block"], 1) + " °C)"), hc[d])
                       for d in ("j2601", "fast", "knee", "lean")]
                    + [("*Least $e_{st}$ at one block temperature, one change at a time*", "", "", "", "", "")]
                    + [hrow("   " + {"NTU 2": "NTU 2 instead of 3", "NTU 5": "NTU 5 instead of 3", "block 1000 kg": "block of 1,000 kg",
                                     "block 500 kg": "block of 500 kg", "chiller 8 kW": "chiller of 8 kW", "chiller 20 kW": "chiller of 20 kW", "chiller 30 kW": "chiller of 30 kW",
                                     "block 5 K warm at the start": "block 5 K warm at the start", "block at ambient at the start": "block at ambient temperature at the start"}[nm],
                            hs[nm]) for nm in ("NTU 2", "NTU 5", "block 1000 kg", "block 500 kg", "chiller 8 kW", "chiller 20 kW", "chiller 30 kW",
                                               "block 5 K warm at the start", "block at ambient at the start")])
N["tab_hxload"] = table(["Design", "Fill time, s", "Heat removed, kWh", "Mean load over fill and 120 s idle, kW", "Block warming per back-to-back fill, 8 kW, K",
                         "same, 13 kW, K", "same, 20 kW, K"],
                        [(dn_name[d].replace("SAE ", "") + ("" if d in ("j2601", "fast") else " (one block temperature)"), f(hc[d]["t"], 0),
                          f(hb[(d, 13e3)]["E_cool_kWh"], 2), f(hb[(d, 13e3)]["mean_load_kW"], 1),
                          f(hb[(d, 8e3)]["rise_per_fill"], 2), f(hb[(d, 13e3)]["rise_per_fill"], 2), f(hb[(d, 20e3)]["rise_per_fill"], 2)) for d in ("j2601", "fast", "knee", "lean")])
# robust optimisation with a temperature margin
if os.path.exists(os.path.join(RES, "margin.pkl")):
    mg = L("margin")
    mrows = {r["margin"]: r for r in mg["rows"]}
    N["tab_margin"] = table(["Limit used in Eqs. (22) and (24), °C", "Shortest fill, s", "Least $e_{st}$ at the J2601 fill time, kWh/kg", "Reduction against J2601, %"],
                            [("85 (as designed)", f(robP["fast"]["t"], 0), f(robP["lean"]["e_station"], 4), f(red_e(robP["lean"], r0), 1))]
                            + [(f(85 - m, 0) + " (margin %s K)" % f(m, 0), f(r["t_fast"], 0), f(r["e_lean"], 4), f(100 * (1 - r["e_lean"] / mg["e_ref"]), 1))
                               for m, r in sorted(mrows.items())])
    for m, r in mrows.items():
        N["mg%d_t" % m] = f(r["t_fast"], 0); N["mg%d_e" % m] = f(r["e_lean"], 4); N["mg%d_de" % m] = f(100 * (1 - r["e_lean"] / mg["e_ref"]), 1)
    assert abs(mg["e_ref"] - r0["e_station"]) < 1e-9
    N["mg_n"] = str(len(mrows))
# monotonicity of the hot-zone temperature in both closure parameters, 60 designs on the full grid
mo = L("monotone")
sg4 = lambda x: ("%+.4f" % x).replace("-", "−")
N.update(mono_n=str(mo["n_designs"]), mono_b=sg4(mo["max_rise_beta"]), mono_r=sg4(mo["max_rise_ric"]),
         mono_T=", ".join(f(T, 0) for T in sorted({r[0] for r in mo["rows"]})),
         mono_tol=("%.3f" % (np.ceil(1000 * max(mo["max_rise_beta"], mo["max_rise_ric"], 0.0)) / 1000)))
assert max(mo["max_rise_beta"], mo["max_rise_ric"]) < 0.001
N["kn_dT5"] = f(kn["delivery 5 K above the set point"]["lean"]["T_weak"], 1)
# fill time against the bound on the ramp rate
rb = L("ramp_bound")
rbc = {r["r"]: r for r in rb["const"]}
rbf = {r["rmax"]: r for r in rb["fronts"]}
N.update(rb40_t=f(rbc[40.0]["t"], 0), rb80_t=f(rbc[80.0]["t"], 0))
for k in (60.0, 80.0):
    if k in rbf:
        N["rbf%d_t" % k] = f(rbf[k]["t_fast"], 1)
N.update(rbf_Tmax=f(max(r["T_weak"] for r in rbf.values()), 1), rbf_tcap=" and ".join(f(rbf[k]["t_cap"], 0) for k in sorted(rbf)))
assert all(r["T_weak"] < 85.0 for r in rbf.values()) and abs(max(r["mdot_max"] for r in rbf.values()) - 0.06) < 1e-6
N["tab_ramp"] = table(["Case", "Fill time, s", "$T_{hot}$, °C", "$T_{hot}^{weak}$, °C", "Peak flow, g/s", "Time at 60 kW, s", "$e_{st}$, kWh/kg"],
                      [("Single ramp of %s MPa/min, −40 °C" % ("%g" % r["r"]), f(r["t"], 1), f(r["T_nom"], 1), f(r["T_weak"], 1), f(1e3 * r["mdot_max"], 1),
                        f(r["t_cap"], 1), f(r["e"], 3)) for r in rb["const"]]
                      + [("Shortest robust fill, ramp bound %s MPa/min" % f(k, 0), f(r["t_fast"], 1), f(r["T_nom"], 1), f(r["T_weak"], 1), f(1e3 * r["mdot_max"], 1),
                          f(r["t_cap"], 1), f(r["e_fast"], 3)) for k, r in sorted(rbf.items())])
# deterministic refinement of the least-electricity designs at the J2601 fill time
if os.path.exists(os.path.join(RES, "refine.pkl")) and "cost_pct" in L("refine"):
    rf = L("refine")
    N.update(rfn_e4=f(rf["nominal"]["e"], 4), rfr_e4=f(rf["robust"]["e"], 4), rfn_save=f(rf["nominal"]["saving"], 1), rfr_save=f(rf["robust"]["saving"], 1),
             rfc_pct=f(rf["cost_pct"], 2), rfc_abs=f(rf["cost_abs"], 4), rfn_weak=f(rf["nominal_weak"], 1))
    within = abs(rf["cost_pct"]) <= float(N["seed_de"])
    N["rfc_sentence"] = ("this is below the seed-to-seed spread of the fronts (%s %%), so the optimiser does not resolve the cost." % N["seed_de"] if within else
                         "this is slightly larger than the %s %% seed-to-seed spread of the fronts, so the cost is about %s %%, of the order of the reproducibility of the optimiser." % (N["seed_de"], N["price_e"]))
    N["rfc_concl"] = ("below the resolution of the optimiser (at most %s %%)" % N["price_e_max"] if within else
                      "%s %% of station electricity (refined value)" % N["rfc_pct"])
    N["tab_refine"] = table(["Problem", "NSGA-II front: $e_{st}$, kWh/kg", "Refined: $e_{st}$, kWh/kg", "Refined: fill time, s", "Reduction against J2601, %"],
                            [(nm, f(rf[k]["e_ga"], 4), f(rf[k]["e"], 4), f(rf[k]["t"], 1), f(rf[k]["saving"], 2))
                             for nm, k in (("Nominal closure", "nominal"), ("Robust, Eq. (24)", "robust"))])
from h2lab.research.station import CompressorSpec as _CS
# compressor and refrigeration rows of Table 4
import CoolProp.CoolProp as _CP2
N.update(lag_j_margin=f(85.0 - lag[(30.0, True)]['j2601']['T_weak'], 1), kn_j_margin=f(85.0 - max(r['j2601']['T_weak'] for r in tkn['rows'][1:] if 'injector' not in r['name']), 1),
         reg_excess=sci(('%.0e' % max(1e-6, max((v['Tmax'] - v['Tstar']).max() for v in frs.values()))).replace('e-0', 'e-')),
         b_t_txt=('is the same (%s s)' % N['b6_t']) if N['b6_t'] == N['b15_t'] else ('changes from %s to %s s' % (N['b6_t'], N['b15_t'])),
         hP_max=f(hP['max'], 1), r134_pr=f(_CP2.PropsSI('P', 'T', C0 + 25.0 + 15.0, 'Q', 1, 'R134a') / _CP2.PropsSI('P', 'T', C0 - 48.0, 'Q', 1, 'R134a'), 0),
         pre_bias=sg(h['pre']['m']['bias'], 1),
         cmp_abs_lo=f(min(r['lean']['d_abs'] for k, r in cr.items() if 'refrigeration' not in k and 'worst' not in k), 2),
         cmp_abs_hi=f(max(r['lean']['d_abs'] for k, r in cr.items() if 'refrigeration' not in k and 'worst' not in k), 2))
N['cmp_abs_txt'] = ('at ' + N['cmp_abs_lo']) if N['cmp_abs_lo'] == N['cmp_abs_hi'] else ('between %s and %s' % (N['cmp_abs_lo'], N['cmp_abs_hi']))
N.update(amb_meas_end=f(h['amb']['case']['T'][-1], 1), sb40_e=f(1.5 * 24.0 / kg40, 2), comp_kgh=f(_CS().rated_kg_h, 0), refill_min=f(r0['m'] / _CS().rated_kg_h * 60.0, 1), cmp_cop05=f(cr["refrigeration work x 0.5"]["lean"]["d_rel"], 1))
dash = ""
chk_rows = [("Level of the mixing bound", "6 to 15 K, designs optimised again", "85.0 (constraint)", f"{min(N['b6_de'], N['b15_de'], key=float)} to {max(N['b6_de'], N['b15_de'], key=float)}"),
            ("same, 12 K designs not optimised again", "15 K", N["bx15_lean"], dash),
            ]
if "mg2_de" in N:
    _ms = [m for m in (2, 5) if "mg%d_de" % m in N]
    chk_rows.append(("Margin below 85 °C", "; ".join("%d K" % m for m in _ms), "; ".join(f(85.0 - m, 1) for m in _ms) + " (constraint)",
                     "; ".join(N["mg%d_de" % m] for m in _ms)))
chk_rows += [("Precooler as a cold block", f"one block temperature, {N['hx_Tb_lean']} °C", f(hs["base"]["T_weak"], 1) + " (chosen)", N["hx_save"]),
             ("Block effectiveness", "NTU 2 instead of 3", N["hx_ntu2"], dash),
             ("Block temperature", "5 K warmer at the start", N["hx_warm5"], dash),
             ("Tank state not known", "10 K above ambient", N["kn_soak10"], dash),
             ("Compressor efficiency", "0.50 to 0.80", dash, f"{N['cmp50']} to {N['cmp80']}"),
             ("same, by bank", "0.50 or 0.80 per bank", dash, f"{N['cm_rel_lo']} to {N['cm_rel_hi']}"),
             ("Auxiliary electricity", "0.5 kWh/kg", dash, N["cmp_aux05"]),
             ("Refrigeration work", "halved; doubled", dash, f"{N['cmp_cop05']}; {N['cmp_cop2']}"),
             ("Refrigerant", "five fluids", dash, f"{N['rf134_rel']} to {N['rf_max_rel']}")]
N["tab_checks"] = table(["Assumption", "Variation", "$T_{hot}^{weak}$, °C", "Saving, %"], chk_rows, align=["l", "l", "l", "l"])

json.dump({k: v for k, v in N.items() if not k.startswith("tab_")}, open(os.path.join(RES, "numbers.json"), "w"), indent=1, ensure_ascii=False)

# ---- fill the template ----------------------------------------------------------------------------------------------------
body = open(os.path.join(HERE, "manuscript_template.md"), encoding="utf-8").read()
sup_src = open(os.path.join(HERE, "supplement_template.md"), encoding="utf-8").read()
# supplementary sections, tables and figures are numbered in the order in which the supplement defines them:
# "# {S:key}. Title", "**Table {T:key}.**" and "![Fig. {F:key}." define a number, every other {S:..}, {T:..}, {F:..} refers to it
labels = {}
for kind, pat in (("S", r"^# \{S:(\w+)\}\."), ("T", r"\*\*Table \{T:(\w+)\}\.\*\*"), ("F", r"!\[Fig\. \{F:(\w+)\}\.")):
    for i, m in enumerate(re.finditer(pat, sup_src, re.M)):
        assert (kind, m.group(1)) not in labels, m.group(1)
        labels[(kind, m.group(1))] = "S%d" % (i + 1)


def resolve(txt):
    def one(m):
        assert (m.group(1), m.group(2)) in labels, m.group(0)
        return labels[(m.group(1), m.group(2))]
    return re.sub(r"\{([STF]):(\w+)\}", one, txt)


body = resolve(body)
missing = set(re.findall(r"<<(\w+)>>", body)) - set(N)
assert not missing, missing
for k, v in N.items():
    body = body.replace("<<" + k + ">>", v)
refs = json.load(open(os.path.join(HERE, "references.json"), encoding="utf-8"))
order = []
CITE_PREFIX = ""          # "S" in the supplement, so that its reference numbers differ from those of the article


def cite(m):
    out = []
    for key in m.group(1).split(";"):
        key = key.strip().lstrip("@")
        assert key in refs, key
        if key not in order:
            order.append(key)
        out.append(order.index(key) + 1)
    out.sort()
    s, i = [], 0
    while i < len(out):
        j = i
        while j + 1 < len(out) and out[j + 1] == out[j] + 1:
            j += 1
        P_ = CITE_PREFIX
        s.append(f"{P_}{out[i]}" if j == i else (f"{P_}{out[i]},{P_}{out[j]}" if j == i + 1 else f"{P_}{out[i]}\u2013{P_}{out[j]}"))
        i = j + 1
    return "[" + ",".join(s) + "]"


body = body.replace("[A11;A13]", "[@a11;@a13]").replace("[A11]", "[@a11]").replace("[A13]", "[@a13]")
body = re.sub(r"\[((?:@[\w-]+;?\s*)+)\]", cite, body)
REFS = [(i + 1, refs[k]) for i, k in enumerate(order)]
assert "\u2014" not in body, "em dash found"
md_core = body
open(os.path.join(HERE, "manuscript.md"), "w", encoding="utf-8").write(md_core)


def word_count(md):
    """Main text as counted against the journal limit: Sections 1 to 9 including tables, without the abstract, figure and
    table captions, display equations and references."""
    t = md.split("# 1. Introduction", 1)[1].split("# Funding")[0]
    t = re.sub(r"!\[.*?\]\(.*?\)\{[^}]*\}", "", t, flags=re.S)
    t = re.sub(r"\*\*Table \d+\.\*\*[^\n]*", "", t)
    t = re.sub(r"\$\$.*?\$\$", "", t, flags=re.S)
    return len([w for w in t.split() if re.search(r"[A-Za-z0-9]", w)])


WORDS = word_count(md_core)
print("main text words:", WORDS, "(limit 8000)")
assert WORDS <= 8000, WORDS
print("references:", len(order), "cited only in the supplement:", sorted(set(refs) - set(order)))

# supplementary material: same numbers, its own reference list in order of first citation
sup = resolve(sup_src)
for k, v in N.items():
    sup = sup.replace("<<" + k + ">>", v)
assert not re.findall(r"<<(\w+)>>", sup), re.findall(r"<<(\w+)>>", sup)
order_main = order
order = []
sup = sup.replace("[A11;A13]", "[@a11;@a13]").replace("[A11]", "[@a11]").replace("[A13]", "[@a13]")
CITE_PREFIX = "S"
sup = re.sub(r"\[((?:@[\w-]+;?\s*)+)\]", cite, sup)
CITE_PREFIX = ""
SUP_REFS = [("S%d" % (i + 1), refs[k]) for i, k in enumerate(order)]
order = order_main
assert "\u2014" not in sup, "em dash found"

# ==========================================================================================================
# Word submission file
# ==========================================================================================================
def build_docx(md_in=None, refs_in=None, out_name="H2 Fast-Fill Lab manuscript.docx", ga=True, title=TITLE):
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    md = (md_core if md_in is None else md_in).replace("FIGDIR/", FIG + "/")
    md = re.sub(r"\]\((" + re.escape(FIG) + r"/[\w]+)\)", r"](\1.png)", md)
    md = md.replace("{width=3.3in}", "{width=3.4in}")
    md += "\n\n# References\n\n" + "\n\n".join(f"[{i}] {t}" for i, t in (REFS if refs_in is None else refs_in)) + "\n"
    md += "" if not ga else ("\n\n# Graphical abstract\n\n![The two-zone tank model with the 85 °C limit applied to the hotter zone, "
           "and the Pareto fronts of fill time and station electricity at 25 °C for the nominal and the robust problem, with the SAE J2601 table fill.]"
           f"({FIG}/graphical_abstract.png){{width=6.5in}}\n")
    src = os.path.join(HERE, "manuscript_docx.md")
    open(src, "w", encoding="utf-8").write(md)
    out = os.path.join(HERE, out_name)
    subprocess.run(["pandoc", src, "-o", out, "--from", "markdown+pipe_tables+tex_math_dollars+implicit_figures",
                    "--reference-doc", os.path.join(HERE, "reference.docx")], check=True)
    os.remove(src)
    d = Document(out)

    def border(el, edges):
        bdr = OxmlElement("w:tcBorders")
        for e, sz in edges:
            x = OxmlElement("w:" + e); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), str(sz)); x.set(qn("w:color"), "000000"); bdr.append(x)
        el.get_or_add_tcPr().append(bdr)
    # page: A4, 2.5 cm margins, continuous line numbers
    for s in d.sections:
        fp = s.footer.paragraphs[0] if s.footer.paragraphs else s.footer.add_paragraph()
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp._p.get_or_add_pPr().append(OxmlElement("w:suppressLineNumbers"))
        r_ = fp.add_run()
        for kind, txt_ in (("begin", None), (None, "PAGE"), ("end", None)):
            if kind:
                fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r_._r.append(fc)
            else:
                it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = txt_; r_._r.append(it)
        r_.font.size = Pt(11); r_.font.name = "Times New Roman"
        s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)
        ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "340")
        s._sectPr.append(ln)
    # fonts: Times New Roman 12 pt for the body
    for st in d.styles:
        try:
            if st.type == 1 and st.font is not None:
                st.font.name = "Times New Roman"
                rpr = st.element.get_or_add_rPr()
                rf = rpr.find(qn("w:rFonts"))
                if rf is None:
                    rf = OxmlElement("w:rFonts"); rpr.append(rf)
                for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                    rf.set(qn(k), "Times New Roman")
        except Exception:
            pass
    for name, size in (("Normal", 12), ("Body Text", 12), ("First Paragraph", 12), ("Compact", 12), ("Title", 16),
                       ("Heading 1", 13), ("Heading 2", 12), ("Image Caption", 11), ("Table Caption", 11)):
        try:
            d.styles[name].font.size = Pt(size)
        except KeyError:
            pass
    for t in d.tables:
        tblPr = t._tbl.tblPr
        for old in tblPr.findall(qn("w:tblW")):
            tblPr.remove(old)
        w = OxmlElement("w:tblW"); w.set(qn("w:type"), "pct"); w.set(qn("w:w"), "5000"); tblPr.append(w)
        n = len(t.rows); ncol = len(t.columns)
        fs = 10 if ncol <= 5 else (9 if ncol <= 9 else 8)
        def wt(j):
            txt = lambda c: "".join(c._tc.itertext())
            body_ = [txt(row.cells[j]) for row in list(t.rows)[1:]] or [""]
            longest_word = max([len(w_) for c in [txt(t.rows[0].cells[j])] + body_ for w_ in c.split()] or [4])
            data = max(len(c) for c in body_)
            hdr = len(txt(t.rows[0].cells[j]))
            w0 = max(min(max(data, min(hdr, 14)), 40 if ncol <= 7 else (24 if j == 0 else 12)), 1.6 * longest_word + 3, 6)
            # the label column of a wide numeric table gets room for its longest label on one line
            return w0 * 1.45 if (j == 0 and ncol > 9) else w0
        wts = [wt(j) for j in range(ncol)]
        widths = [int(9070 * w_ / float(sum(wts))) for w_ in wts]
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        for j, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
            gc.set(qn("w:w"), str(widths[j]))
        for i, row in enumerate(t.rows):
            for j, c in enumerate(row.cells):
                tcPr = c._tc.get_or_add_tcPr()
                for old in tcPr.findall(qn("w:tcW")):
                    tcPr.remove(old)
                tw = OxmlElement("w:tcW"); tw.set(qn("w:type"), "dxa"); tw.set(qn("w:w"), str(widths[j])); tcPr.insert(0, tw)
                for p in c.paragraphs:
                    p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1); p.paragraph_format.line_spacing = 1.0
                    for r_ in p.runs:
                        r_.font.size = Pt(fs)
                        if i == 0:
                            r_.font.bold = True
                edges = []
                if i == 0:
                    edges += [("top", 8), ("bottom", 4)]
                if i == n - 1:
                    edges += [("bottom", 8)]
                if edges:
                    border(c._tc, edges)
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trPr.append(OxmlElement("w:tblHeader"))
                for p_ in row.cells[0].paragraphs:
                    p_.paragraph_format.keep_with_next = True
        nxt = t._tbl.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            from docx.text.paragraph import Paragraph
            Paragraph(nxt, t._parent).paragraph_format.space_before = Pt(10)
    # double spacing for all text outside tables; captions and references 1.5 is not allowed: keep double
    for p in d.paragraphs:
        pf = p.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE
        if p.style.name in ("Image Caption", "Captioned Figure"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if p.style.name == "Captioned Figure" else WD_ALIGN_PARAGRAPH.LEFT
        if p.text.startswith("Table ") and p.runs and p.runs[0].bold:
            pf.keep_with_next = True
    d.core_properties.author = "Aarya Chiripal"; d.core_properties.last_modified_by = "Aarya Chiripal"
    d.core_properties.title = title
    d.core_properties.comments = ""; d.core_properties.keywords = ""
    d.save(out)
    print("wrote", out)


# ==========================================================================================================
# Typeset article (XeLaTeX)
# ==========================================================================================================
def upright(tex):
    """Multi-letter subscripts and superscripts are labels, set upright (ISO 80000-2)."""
    def fix(m):
        body_ = m.group(2)
        parts = body_.split(",")
        if all(re.fullmatch(r"[A-Za-z]+\d*", p_) for p_ in parts) and any(len(p_) > 1 for p_ in parts):
            return m.group(1) + "{\\mathrm{" + body_ + "}}"
        return m.group(0)
    return re.sub(r"([_^])\{([A-Za-z0-9,]+)\}", fix, tex)


def tex_inline(s):
    """Convert the small amount of markdown that appears in table cells and captions to LaTeX."""
    s = s.replace("\\$", "\x00")
    parts = re.split(r"(\$[^$]+\$)", s)
    out = []
    for p in parts:
        if p.startswith("$") and p.endswith("$") and len(p) > 1:
            out.append(upright(p))
            continue
        p = p.replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_")
        p = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", p)
        p = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"\\textit{\1}", p)
        p = re.sub(r"(https?://\S+)", lambda m: "\\url{" + m.group(1) + "}", p)
        p = p.replace("\x00", "\\$")
        out.append(p)
    return "".join(out)


def tex_table(head, rows, caption, narrow=False):
    ncol = len(head)
    longest = [max(len(re.sub(r"\$[^$]*\$", "xx", str(r[j]))) for r in [head] + rows) for j in range(ncol)]
    textish = [j for j in range(ncol) if any(re.search(r"[A-Za-z]{3,}", re.sub(r"\$[^$]*\$", "", str(r[j]))) for r in rows)]
    wide = (ncol > 4 or sum(longest) > 70) and not narrow
    env = "table*" if wide else "table"
    size = "\\footnotesize" if ncol <= 8 else "\\scriptsize"
    # a full-width table with short content has room for one-line headers and unwrapped text cells
    need = sum(max(len(re.sub(r"\$[^$]*\$", "xx", str(head[j]))), max(len(re.sub(r"\$[^$]*\$", "xx", str(r[j]))) for r in rows))
               for j in range(ncol))
    roomy = wide and need <= 118
    spec = []
    wrap_cols = set()
    for j in range(ncol):
        if j in textish and longest[j] > 22 and not roomy:
            spec.append(">{\\raggedright\\arraybackslash}X")
        elif j in textish:
            spec.append("l")
        else:
            hl = len(re.sub(r"\$[^$]*\$", "xx", str(head[j])))
            dl = max(len(re.sub(r"\$[^$]*\$", "xx", str(r[j]))) for r in rows)
            spec.append("r")
            if hl > max(8, 1.6 * dl):
                wrap_cols.add(j)
    if roomy:
        wrap_cols = set()
    use_fill = "X" not in "".join(spec)
    if wrap_cols:
        wrap_cols |= {j for j in range(ncol) if spec[j] == "r" and len(re.sub(r"\$[^$]*\$", "xx", str(head[j]))) > 12}

    def split2(hh):
        toks = re.split(r"(\$[^$]*\$|\s+)", hh)
        words, cur = [], ""
        for t_ in toks:
            if t_ is None or t_ == "":
                continue
            if t_.isspace():
                words.append(cur); cur = ""
            else:
                cur += t_
        words.append(cur)
        best = None
        for k in range(1, len(words)):
            if re.fullmatch(r"[\d.,]+", words[k - 1]):
                continue                      # keep a number with its unit
            a_, b_ = " ".join(words[:k]), " ".join(words[k:])
            score = max(len(re.sub(r"\$[^$]*\$", "xx", a_)), len(re.sub(r"\$[^$]*\$", "xx", b_)))
            if best is None or score < best[0]:
                best = (score, a_, b_)
        return (best[1], best[2]) if best else (hh, None)

    def hcell(j, hh):
        if j in wrap_cols:
            a_, b_ = split2(hh)
            if b_:
                al = "r" if spec[j] == "r" else "l"
                return "\\begin{tabular}[b]{@{}%s@{}}%s\\\\ %s\\end{tabular}" % (al, tex_inline(a_), tex_inline(b_))
        return tex_inline(hh)
    head_tex = " & ".join(hcell(j, hh) for j, hh in enumerate(head))
    lines = [f"\\begin{{{env}}}[{'!htbp' if narrow else '!tbp'}]", "\\centering", size, f"\\caption{{{caption}}}",
             (f"\\begin{{tabular*}}{{\\{'textwidth' if wide else 'columnwidth'}}}{{@{{\\extracolsep{{\\fill}}}}{''.join(spec)}@{{}}}}" if use_fill else
              f"\\begin{{tabularx}}{{\\{'textwidth' if wide else 'columnwidth'}}}{{@{{}}{''.join(spec)}@{{}}}}"), "\\toprule",
             head_tex + " \\\\", "\\midrule"]
    for r in rows:
        cells = [tex_inline(str(c)) for c in r]
        cells = ["{}" + c if c.startswith("[") else c for c in cells]
        if cells[0].startswith("   "):
            cells[0] = "\\hspace{1em}" + cells[0].strip()
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}" if use_fill else "\\end{tabularx}", f"\\end{{{env}}}"]
    return "\n".join(lines)


def build_pdf():
    text = md_core
    # front matter
    fm = re.search(r"^---\n(.*?)\n---\n", text, re.S)
    text = text[fm.end():]
    pre, rest = text.split("# Highlights", 1)
    affil, corr = [l.strip() for l in pre.strip().split("\n\n")][:2]
    hl, rest = rest.split("# Abstract", 1)
    abstract, rest = rest.split("**Keywords:**", 1)
    keywords, rest = rest.split("\n", 1)
    highlights = [l[2:].strip() for l in hl.strip().splitlines() if l.startswith("- ")]
    # nomenclature table goes into its own float
    nomen_block = re.search(r"# Nomenclature\n\n(\|.*?)\n\n", rest, re.S)
    nomen_rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in nomen_block.group(1).splitlines()[2:]]
    rest = rest[:nomen_block.start()] + rest[nomen_block.end():]
    blocks = {}

    def stash(tex):
        key = f"RAWBLOCK{len(blocks):03d}"
        blocks[key] = tex
        return f"\n\n{key}\n\n"
    # tables: caption paragraph followed by a pipe table
    def repl_table(m):
        mm = re.match(r"\*\*(Table \d+\.)\*\*\s*(.*)", m.group(1).strip())
        caption = "\\textbf{" + mm.group(1) + "} " + tex_inline(mm.group(2))
        lines = [l for l in m.group(2).strip().splitlines()]
        head = [c.strip() for c in lines[0].strip().strip("|").split("|")]
        rows_ = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines[2:]]
        # Table 4 (checks of the assumptions) is set in one column so that it flows with Section 8
        return stash(tex_table(head, rows_, caption, narrow=False))
    rest = re.sub(r"\n(\*\*Table \d+\.\*\*[^\n]*)\n\n((?:\|[^\n]*\n?)+)", repl_table, rest)
    # figures
    def repl_fig(m):
        cap, path, width = m.group(1), m.group(2), m.group(3)
        lab = re.match(r"(Fig\. \d+\.)\s*(.*)", cap, re.S)
        capt = "\\textbf{" + lab.group(1) + "} " + tex_inline(lab.group(2))
        one = "3.3in" in width
        env = "figure" if one else "figure*"
        return stash(f"\\begin{{{env}}}[!tbp]\n\\centering\n\\includegraphics{{{path.replace('FIGDIR', FIG)}.pdf}}\n\\caption{{{capt}}}\n\\end{{{env}}}")
    rest = re.sub(r"!\[(.*?)\]\((FIGDIR/\w+)\)\{width=([\d.]+in)\}", repl_fig, rest, flags=re.S)
    # display equations with their number
    def repl_eq(m):
        body_, n = m.group(1).strip(), m.group(2)
        return stash(f"\\begin{{equation}}\n{body_}\n\\tag{{{n}}}\n\\end{{equation}}")
    rest = re.sub(r"\$\$(.*?)\\qquad \((\d+)\)\s*\$\$", repl_eq, rest, flags=re.S)
    assert "$$" not in rest, "unnumbered display equation left"
    tmp = os.path.join(HERE, "_body.md")
    open(tmp, "w", encoding="utf-8").write(rest)
    tex_body = subprocess.run(["pandoc", tmp, "-f", "markdown+tex_math_dollars-implicit_figures", "-t", "latex", "--wrap=none"],
                              capture_output=True, text=True, check=True).stdout
    os.remove(tmp)
    for k, v in blocks.items():
        tex_body = tex_body.replace(k, v)
    tex_body = re.sub(r"\\hypertarget\{[^}]*\}\{%\n(\\(?:sub)*section\{.*?\})\}", r"\1", tex_body)
    tex_body = re.sub(r"\\label\{[^}]*\}", "", tex_body)
    tex_body = tex_body.replace("\\tightlist\n", "")
    # nomenclature float
    # nomenclature: one full-width float with the symbols in two panels side by side
    sym = [r for r in nomen_rows if r[0] != "Subscripts"]
    subs = [r for r in nomen_rows if r[0] == "Subscripts"]
    half = (len(sym) + 1) // 2
    left, right = sym[:half], sym[half:] + [["", "", ""]] * (2 * half - len(sym))
    nom = ["\\begin{table*}[!tbp]", "\\scriptsize", "\\caption{\\textbf{Nomenclature}}",
           "\\begin{tabularx}{\\textwidth}{@{}l>{\\raggedright\\arraybackslash}X l@{\\hspace{1.5em}}l>{\\raggedright\\arraybackslash}X l@{}}", "\\toprule"]
    for a_, b_ in zip(left, right):
        nom.append(" & ".join(tex_inline(c) for c in a_) + " & " + " & ".join(tex_inline(c) for c in b_) + " \\\\")
    for r in subs:
        nom.append("\\midrule")
        nom.append("\\multicolumn{6}{@{}>{\\raggedright\\arraybackslash}p{\\textwidth}@{}}{\\textit{Subscripts:} " + tex_inline(r[1]) + "} \\\\")
    nom += ["\\bottomrule", "\\end{tabularx}", "\\end{table*}"]
    tex_body = tex_body.replace("\\section{1. Introduction", "\n".join(nom) + "\n\n\\section{1. Introduction", 1)
    tex_body = tex_body.replace("\\section{9. Conclusions", "\\FloatBarrier\n\\section{9. Conclusions", 1)
    refs_tex = "\n".join(f"\\bibitem{{r{i}}} {tex_inline(t)}" for i, t in REFS)
    hl_tex = "\n".join(f"\\item {tex_inline(x)}" for x in highlights)
    abs_tex = subprocess.run(["pandoc", "-f", "markdown", "-t", "latex", "--wrap=none"], input=abstract.strip(), capture_output=True, text=True, check=True).stdout
    kw = [k.strip().rstrip(".") for k in keywords.strip().split(";")]
    title = TITLE
    tex_body = upright(tex_body)
    doc = open(os.path.join(HERE, "article_template.tex"), encoding="utf-8").read()
    doc = (doc.replace("%%TITLE%%", title).replace("%%AFFIL%%", tex_inline(affil)).replace("%%CORR%%", tex_inline(corr.replace("Corresponding author: ", "")))
              .replace("%%HIGHLIGHTS%%", hl_tex).replace("%%ABSTRACT%%", abs_tex).replace("%%KEYWORDS%%", "\\\\\n".join(kw))
              .replace("%%BODY%%", tex_body).replace("%%REFS%%", refs_tex).replace("%%GA%%", FIG + "/graphical_abstract.pdf"))
    bdir = os.path.join(HERE, "_build")
    os.makedirs(bdir, exist_ok=True)
    texf = os.path.join(bdir, "article.tex")
    open(texf, "w", encoding="utf-8").write(doc)
    for _ in range(2):
        p = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "article.tex"], cwd=bdir, capture_output=True, text=True)
    log = open(os.path.join(bdir, "article.log"), encoding="utf-8", errors="replace").read()
    errs = [l for l in log.splitlines() if l.startswith("!")]
    over = [l for l in log.splitlines() if "Overfull" in l]
    print("latex errors:", len(errs), "overfull:", len(over))
    for l in errs[:10] + over[:20]:
        print("  ", l)
    if os.path.exists(os.path.join(bdir, "article.pdf")):
        shutil.copy(os.path.join(bdir, "article.pdf"), os.path.join(HERE, "H2 Fast-Fill Lab paper.pdf"))
        print("wrote", os.path.join(HERE, "H2 Fast-Fill Lab paper.pdf"))


if __name__ == "__main__":
    if "--no-docx" not in sys.argv:
        build_docx()
        build_docx(sup, SUP_REFS, "Supplementary material.docx", ga=False, title="Supplementary material: " + TITLE)
    if "--no-pdf" not in sys.argv:
        build_pdf()
