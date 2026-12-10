"""
Checks and sensitivity studies that support the assumptions of the manuscript. Each part writes one file to
paper/results/ and is read by build_manuscript.py and figures.py. run_all.py must have been run first.

Usage:  python paper/run_checks.py [part ...]
parts:  robust_region   maximum local temperature of every robust design over the whole plausible mixing region
        bound           robust fronts for other values of the spread bound, and the closure applied to other tanks
        split           calibration fills against independent validation fills, and input uncertainty of the validation
        tank_knowledge  the optimised fills applied to tanks and initial states they were not designed for
        precooler       precooler capacity, response time and delivered temperature
        compressor      compressor efficiency, intercooling and auxiliary power against the reported saving
        numerics        pressure projection, tolerances, stability numbers, step size and optimiser settings
        twozone         zone split, inlet split, tank shape and injector diameter
"""
import math, os, pickle, sys, time
from dataclasses import replace
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from h2lab.research import jrc, optimize as op
from h2lab.research.props import rho_PT
from h2lab.research.station import CompressorSpec, Economics, account, KWH
from h2lab.research.twozone import Closure, Fill, Tank, Wall, table

C0 = 273.15
OUT = os.path.join(HERE, "results")
L = lambda n: pickle.load(open(os.path.join(OUT, n + ".pkl"), "rb"))
BETA_LO, BETA_HI, RIC_LO, RIC_HI = 0.15, 1.0, 0.1, 10.0       # a-priori ranges of the closure parameters


def save(name, obj):
    with open(os.path.join(OUT, name + ".pkl"), "wb") as f:
        pickle.dump(obj, f)
    print("saved", name, flush=True)


def base_fill(T_amb_C=25.0, **kw):
    return Fill(T_amb=C0 + T_amb_C, **kw)


def spread29(b, r):
    """End-of-fill temperature difference between the zones for the calibration fill of [A11] Fig. 5."""
    o = jrc.run_history(jrc.FIG5, closure=Closure(beta=b, Ri_c=r))
    return o.Tu_end - o.Tl_end


def ric_on_bound(b, bound, lo=1e-3, hi=1e3):
    """Critical Richardson number at which mixing efficiency b gives the spread `bound` for the calibration fill."""
    if spread29(b, lo) <= bound:
        return lo
    if spread29(b, hi) > bound:
        return float("nan")
    lo, hi = math.log(lo), math.log(hi)
    for _ in range(30):
        m = 0.5 * (lo + hi)
        if spread29(b, math.exp(m)) > bound:
            lo = m
        else:
            hi = m
    return math.exp(hi)


def hot(base, x, b, r):
    o = op.apply(replace(base, closure=replace(base.closure, beta=b, Ri_c=r)), x).run()
    return o.T_hot - C0, o.Tbulk_max - C0, o.t_fill, o.soc


# ---------------------------------------------------------------------------------------------------------
def robust_region():
    """Is the robust constraint, imposed at one point (beta = 0.15 on the 12 K bound), enough for the whole region
    {0.15 <= beta <= 1, 0.1 <= Ri_c <= 10, spread of the calibration fill <= 12 K}? Every design of the robust
    fronts is evaluated on a grid over that region and along its boundary."""
    mix, opt = L("mixing"), L("optimise")
    bound = mix["spread_max"]
    betas = np.array([0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.42, 0.5, 0.6, 0.7, 0.85, 1.0])
    rics = np.exp(np.linspace(np.log(RIC_LO), np.log(RIC_HI), 25))
    S = np.array([[spread29(b, r) for r in rics] for b in betas])
    inside = S <= bound + 1e-9
    # boundary of the region: the bound contour, sampled densely in beta
    cb = np.exp(np.linspace(np.log(BETA_LO), np.log(BETA_HI), 25))
    contour = [(float(b), max(ric_on_bound(float(b), bound), RIC_LO)) for b in cb]
    pts = [(float(betas[i]), float(rics[j])) for i in range(len(betas)) for j in range(len(rics)) if inside[i, j]] + contour
    res = dict(betas=betas, rics=rics, spread=S, inside=inside, contour=contour, n_points=len(pts), bound=bound, fronts={})
    print("region points", len(pts), flush=True)
    for T in (25.0, 0.0, 40.0):
        base = base_fill(T)
        X = opt[T]["robust"]["X"]
        Tm = np.array([[hot(base, x, b, r)[0] for (b, r) in pts] for x in X])
        Tstar = np.array([hot(base, x, op.MIX_DATA["beta"], op.MIX_DATA["Ri_c"])[0] for x in X])
        res["fronts"][T] = dict(Tmax=Tm.max(axis=1), arg=[pts[k] for k in Tm.argmax(axis=1)], Tstar=Tstar,
                                n_over=int((Tm.max(axis=1) > 85.0 + 1e-9).sum()), t=opt[T]["robust"]["F"][:, 0])
        print(T, "max over region", Tm.max(), "designs above 85:", res["fronts"][T]["n_over"],
              "max excess over the constraint point", (Tm.max(axis=1) - Tstar).max(), flush=True)
    # maps of T_hot over the full a-priori box for the three selected designs and the J2601 fill (25 degC)
    base = base_fill(25.0)
    picks = {k: np.array(v["x"]) for k, v in opt[25.0]["robust"]["picks"].items() if k in ("fast", "knee", "lean")}
    picks["j2601"] = op.j2601(25.0)
    res["maps"] = {k: np.array([[hot(base, x, b, r)[0] for r in rics] for b in betas]) for k, x in picks.items()}
    # monotonicity inside the region: T_hot must not fall when beta or Ri_c falls
    mono = {}
    for k, M in res["maps"].items():
        d_b = np.diff(M, axis=0)       # increasing beta
        d_r = np.diff(M, axis=1)       # increasing Ri_c
        mono[k] = dict(max_rise_with_beta=float(d_b.max()), max_rise_with_ric=float(d_r.max()))
    res["monotone"] = mono
    # outside the a-priori range: smaller beta on the same bound
    ext = []
    for b in (0.15, 0.12, 0.10, 0.075, 0.05):
        r = ric_on_bound(b, bound)
        row = dict(beta=b, Ri_c=r)
        if r == r:
            for k, x in picks.items():
                row[k] = hot(base, x, b, r)[0]
        ext.append(row)
        print("extension", row, flush=True)
    res["extension"] = ext
    save("robust_region", res)


# ---------------------------------------------------------------------------------------------------------
def tank_of(volume, aspect=3.0, d_inj=0.005):
    """Type IV tank of another size with the wall of Table 1; the composite thickness scales with the diameter."""
    b = Tank()
    D0 = b.geometry()[0]
    tk = Tank(volume=volume, aspect=aspect, d_inj=d_inj)
    return replace(tk, wall=replace(b.wall, t_cfrp=b.wall.t_cfrp * tk.geometry()[0] / D0))


def jet_numbers(o):
    """Smallest injector velocity (m/s) while gas flows, and the largest Richardson number, from the stored series."""
    tab = table()
    s = o.s
    d = o.fill.tank.d_inj
    u = []
    for P, Td, md in zip(s["P"], s["T_del"], s["mdot"]):
        if md > 1e-4:
            u.append(md / (rho_PT(tab, P, Td) * 0.25 * math.pi * d * d))
    return (min(u) if u else float("nan")), float(np.max(s["Ri"]))


def _bound_fronts(mix, b25, base, x0, fr0):
    """The robust problem solved again for other values of the spread bound (2 to 5 times the measured spread; 4 is the base)."""
    out = []
    for mult in (2.0, 3.0, 4.0, 5.0):
        bd = mult * mix["measured"]
        r = ric_on_bound(BETA_LO, bd)
        row = dict(mult=mult, bound=bd, Ri_c=r)
        if abs(bd - mix["spread_max"]) < 1e-9:
            fr = b25["robust"]
        else:
            fr = op.nsga2(base, pop=100, gens=80, seed=11, robust=dict(beta=BETA_LO, Ri_c=r), seeds=(x0,))
        F = fr["F"]
        ok = F[:, 0] <= fr0[0] + 1e-9
        row.update(t_fast=float(F[:, 0].min()), e_lean=float(F[ok, 1].min()), n=len(F), t_ref=float(fr0[0]), e_ref=float(fr0[1]),
                   j2601_weak=hot(base, x0, BETA_LO, r)[0], F=F, X=fr["X"])
        out.append(row)
        print({k: v for k, v in row.items() if k not in ("F", "X")}, flush=True)
    return out


def bound():
    mix, opt = L("mixing"), L("optimise")
    b25 = opt[25.0]
    base = base_fill(25.0)
    x0 = op.j2601(25.0)
    fr0 = op.evaluate(x0, base)[0]
    res = dict(measured=mix["measured"], bounds=[])
    old = L("bound")["bounds"] if os.path.exists(os.path.join(OUT, "bound.pkl")) and "--fresh" not in sys.argv else None
    if old:
        res["bounds"] = old
    else:
        res["bounds"] = _bound_fronts(mix, b25, base, x0, fr0)
    # (b) what the closure, calibrated on the 29 L tank, predicts for other tanks and conditions
    lean = np.array(b25["robust"]["picks"]["lean"]["x"])
    rows = []
    cases = [("29 L, calibration fill", None, None, None)]
    for V in (0.060, 0.100, 0.141, 0.174):
        cases.append(("%d L" % round(V * 1000), V, 25.0, 5.0))
    cases += [("141 L, 0 °C", 0.141, 0.0, 5.0), ("141 L, 40 °C", 0.141, 40.0, 5.0), ("141 L, 2 MPa", 0.141, 25.0, 2.0),
              ("141 L, 15 MPa", 0.141, 25.0, 15.0), ("244 L, half ramp rate", 0.244, 25.0, 5.0)]
    for name, V, Ta, P0 in cases:
        row = dict(name=name)
        for cname, clo in (("cal", Closure(beta=jrc.BETA_FIT, Ri_c=1.0)), ("weak", Closure(**op.MIX_DATA))):
            if V is None:
                f = jrc.rig_fill(jrc.tank_29L(), jrc.FIG5["P0"], jrc.FIG5["Pf"], jrc.FIG5["T0"], jrc.FIG5["r1"], jrc.FIG5["r2"],
                                 jrc.FIG5["P_break"], T_in=jrc.FIG5["T_in"], closure=clo)
            else:
                xr = op.j2601(Ta)
                if "half" in name:
                    xr[0] = xr[1] = 0.5 * xr[0]
                f = replace(op.apply(base_fill(Ta, P0=P0 * 1e6), xr), tank=tank_of(V), closure=clo)
            f.store_every = 0.5
            o = f.run()
            u_min, Ri_max = jet_numbers(o)
            row[cname] = dict(dT_end=o.Tu_end - o.Tl_end, dT_hot_mix=o.T_hot - o.Tbulk_max, T_hot=o.T_hot - C0, t=o.t_fill,
                              mdot_max=o.mdot_max, u_min=u_min, Ri_max=Ri_max, soc=o.soc, D=f.tank.geometry()[0], L=f.tank.geometry()[1])
        rows.append(row)
        print(name, {k: (round(v["dT_end"], 2), round(v["T_hot"], 1), round(v["u_min"], 1), round(v["Ri_max"], 3), round(v["t"])) for k, v in row.items() if k != "name"}, flush=True)
    res["tanks"] = rows
    # the same for the robust least-electricity design in the 141 L tank
    row = {}
    for cname, clo in (("cal", Closure(beta=jrc.BETA_FIT, Ri_c=1.0)), ("weak", Closure(**op.MIX_DATA))):
        f = replace(op.apply(base, lean), closure=clo)
        f.store_every = 0.5
        o = f.run()
        u_min, Ri_max = jet_numbers(o)
        row[cname] = dict(dT_end=o.Tu_end - o.Tl_end, dT_hot_mix=o.T_hot - o.Tbulk_max, T_hot=o.T_hot - C0, u_min=u_min, Ri_max=Ri_max)
    res["lean"] = row
    print("lean", row, flush=True)
    save("bound", res)


# ---------------------------------------------------------------------------------------------------------
def split():
    """Calibration fills against independent validation fills, and the effect of the inputs that were not published."""
    fig5_row = [r for r in jrc.TABLES_2011 if r[0] == "B" and abs(r[1] - 3.86) < 1e-6 and abs(r[2] - 72.06) < 1e-6]
    assert len(fig5_row) == 1
    cal = list(jrc.CAL_ROWS) + fig5_row
    allr = jrc.table_rows()
    val = [r for r in allr if r not in cal]
    res = dict(n_cal=len(cal), n_val=len(val))
    vc, vv = jrc.table_validation(cal), jrc.table_validation(val)
    res["cal"], res["val"] = vc, vv
    e = np.array(vv["Tu"]) - np.array([r[5] for r in val])
    res["val_err"] = e
    grp = {"to72": [i for i, r in enumerate(val) if r[2] > 70], "from15": [i for i, r in enumerate(val) if 14 < r[1] < 16],
           "to30": [i for i, r in enumerate(val) if r[2] < 31]}
    res["val_groups"] = {g: jrc.metrics(np.array(vv["Tu"])[ix], np.array([val[i][5] for i in ix])) for g, ix in grp.items()}
    out_ix = [i for i, r in enumerate(val) if abs(r[1] - 2.23) < 1e-6 and abs(r[2] - 29.72) < 1e-6]
    keep = [i for i in range(len(val)) if i not in out_ix]
    res["val_wo_outlier"] = jrc.metrics(np.array(vv["Tu"])[keep], np.array([val[i][5] for i in keep]))
    print("cal TC5", vc["m_TC5"], "\nval TC5", vv["m_TC5"], "\nval boss", vv["m_boss"], "\nval top", vv["m_top"],
          "\nval groups", res["val_groups"], "\nwithout the 30 MPa outlier", res["val_wo_outlier"], flush=True)

    # --- one-at-a-time changes of the inputs that the sources do not give ---------------------------------
    def table8(T_shift=0.0, liner=0.004, boss=1.0, profile="two-stage", T_amb=jrc.T_AMB, Tw_shift=0.0, closure=None):
        Ti = jrc.table8_implied_T()
        pred, soc = [], []
        for Tpc, T0, Pe, aprr, s in jrc.TABLE8:
            dur = (Pe - 2.0) / aprr * 60.0
            if profile == "linear":
                r1 = r2 = aprr
                Pb = 2.0e6 + 1e4
            else:
                r1, r2, Pb = jrc.two_stage(2.0e6, Pe * 1e6, dur)
            f = jrc.rig_fill(jrc.tank_29L(boss_area=jrc.BOSS_AREA_FIT * boss, liner=liner), 2.0e6, Pe * 1e6, C0 + T0, r1, r2, Pb,
                             T_in=C0 + Tpc + T_shift, closure=closure, T_amb=T_amb)
            if Tw_shift:
                f.T_wall0 = C0 + T0 + Tw_shift
            o = f.run()
            pred.append(0.5 * (o.Tu_end + o.Tl_end) - C0)
            soc.append(o.soc)
        e = np.array(pred) - Ti
        return dict(bias=float(e.mean()), lo=float(e.min()), hi=float(e.max()), soc_bias=float(np.mean(np.array(soc) - np.array([r[4] for r in jrc.TABLE8]))))

    def tc5(T_in=jrc.T_INLET, liner=0.004, boss=1.0, profile="two-stage"):
        v = jrc.table_validation(val, tank=jrc.tank_29L(boss_area=jrc.BOSS_AREA_FIT * boss, liner=liner), profile=profile, T_in=T_in)
        return dict(bias=v["m_TC5"]["bias"], rmse=v["m_TC5"]["rmse"])

    oat = []
    b8, b5 = table8(), tc5()
    oat.append(("base", b8, b5))
    for name, k8, k5 in (
            ("inlet gas 5 K colder", dict(T_shift=-5.0), dict(T_in=jrc.T_INLET - 5.0)),
            ("inlet gas 5 K warmer", dict(T_shift=5.0), dict(T_in=jrc.T_INLET + 5.0)),
            ("inlet gas 10 K colder", dict(T_shift=-10.0), dict(T_in=jrc.T_INLET - 10.0)),
            ("liner 3 mm", dict(liner=0.003), dict(liner=0.003)),
            ("liner 6 mm", dict(liner=0.006), dict(liner=0.006)),
            ("boss area halved", dict(boss=0.5), dict(boss=0.5)),
            ("boss area 1.5 times", dict(boss=1.5), dict(boss=1.5)),
            ("single linear ramp", dict(profile="linear"), dict(profile="linear")),
            ("ambient 5 K colder", dict(T_amb=jrc.T_AMB - 5.0), None),
            ("ambient 5 K warmer", dict(T_amb=jrc.T_AMB + 5.0), None),
            ("wall starts 5 K warmer than the gas", dict(Tw_shift=5.0), None),
            ("weakest plausible mixing", dict(closure=Closure(**op.MIX_DATA)), None)):
        r8 = table8(**k8)
        r5 = tc5(**k5) if k5 is not None else None
        oat.append((name, r8, r5))
        print(name, r8, r5, flush=True)
    res["oat"] = oat
    # mass delivered: the pressure history fixes it, so the unknown shape of the history is the mass-flow uncertainty
    o1 = jrc.run_table_row(val[0]); o2 = jrc.run_table_row(val[0], profile="linear")
    res["mdot_shape"] = dict(mdot_max_two_stage=o1.mdot_max, mdot_max_linear=o2.mdot_max, m_two_stage=o1.m_added, m_linear=o2.m_added)
    save("split", res)


# ---------------------------------------------------------------------------------------------------------
def tank_knowledge():
    """The optimised fills were found for one known tank. Here they are applied, unchanged, to tanks and initial
    states inside the same SAE J2601 capacity category (4 to 7 kg) that the optimiser did not know about."""
    opt = L("optimise")[25.0]
    designs = [("j2601", op.j2601(25.0))] + [(k, np.array(opt["robust"]["picks"][k]["x"])) for k in ("fast", "knee", "lean")]
    base = base_fill(25.0)
    type3 = replace(Wall(), k_liner=167.0, rho_liner=2700.0, cp_liner=900.0, t_liner=0.004)   # aluminium liner (Type III)
    cases = [("design tank (141 L, 5 MPa, at ambient)", base),
             ("tank and gas 10 K above ambient", replace(base, T0=base.T_amb + 10.0)),
             ("tank and gas 20 K above ambient", replace(base, T0=base.T_amb + 20.0)),
             ("initial pressure 2 MPa", replace(base, P0=2.0e6)),
             ("initial pressure 15 MPa", replace(base, P0=15.0e6)),
             ("100 L tank (4.0 kg)", replace(base, tank=tank_of(0.100))),
             ("174 L tank (7.0 kg)", replace(base, tank=tank_of(0.174))),
             ("length-to-diameter ratio 5", replace(base, tank=tank_of(0.141, aspect=5.0))),
             ("injector 10 mm", replace(base, tank=tank_of(0.141, d_inj=0.010))),
             ("liner 5 mm", replace(base, tank=replace(base.tank, wall=replace(base.tank.wall, t_liner=0.005)))),
             ("delivery 5 K above the set point", "dT5")]
    rows = []
    for name, f in cases:
        row = dict(name=name)
        for dn, x in designs:
            xx = np.array(x, float)
            ff = base if isinstance(f, str) else f
            if isinstance(f, str):
                xx[5] += 5.0; xx[6] += 5.0
            on = op.apply(ff, xx).run()
            ow = op.apply(op.low_mixing(ff, op.MIX_DATA), xx).run()
            row[dn] = dict(T_nom=on.T_hot - C0, T_weak=ow.T_hot - C0, t=on.t_fill, soc=on.soc, P_max=on.P_max / 1e6)
        rows.append(row)
        print(name, {k: (round(v["T_nom"], 1), round(v["T_weak"], 1), round(v["t"]), round(v["soc"], 1)) for k, v in row.items() if k != "name"}, flush=True)
    save("tank_knowledge", dict(rows=rows, designs=[d for d, _ in designs]))


# ---------------------------------------------------------------------------------------------------------
def precooler():
    optall = L("optimise")
    res = dict(front={}, capacity=[], lag=[], offset=[])
    for T in (25.0, 0.0, 40.0):
        base = base_fill(T)
        rows = []
        for x in [op.j2601(T)] + list(optall[T]["robust"]["X"]):
            o = op.apply(base, x).run()
            oi = op.apply(replace(base, control=replace(base.control, Q_max=1e12)), x).run()
            rows.append((o.t_fill, o.t_pc_capacity, o.E_pc_short / max(o.E_cool + o.E_pc_short, 1.0), o.dT_del_max, o.dT_del_mean,
                         o.Qpc_max / 1e3, oi.Qpc_max / 1e3, o.E_cool / o.t_fill / 1e3, o.T_hot - C0, oi.T_hot - C0, oi.t_fill,
                         o.Wref_max / 0.9 / 1e3))
        res["front"][T] = np.array(rows)       # row 0 is the J2601 fill
        r = res["front"][T]
        print(T, "time at capacity, max share %.3f; unmet cooling max share %.4f; mean excess delivery T max %.2f K; ideal peak %.0f kW; "
              "T_hot change with unlimited capacity %.2f K" % ((r[:, 1] / r[:, 0]).max(), r[:, 2].max(), r[:, 4].max(), r[:, 6].max(),
                                                                 np.abs(r[:, 8] - r[:, 9]).max()), flush=True)
    opt = optall[25.0]
    base = base_fill(25.0)
    designs = [("j2601", op.j2601(25.0))] + [(k, np.array(opt["robust"]["picks"][k]["x"])) for k in ("fast", "knee", "lean")]

    def both(f, x):
        on = op.apply(f, x).run()
        ow = op.apply(op.low_mixing(f, op.MIX_DATA), x).run()
        a = account(on)
        return dict(T_nom=on.T_hot - C0, T_weak=ow.T_hot - C0, t=on.t_fill, e=a["e_station"], e_ref=a["e_ref"], soc=on.soc,
                    t_cap=on.t_pc_capacity, dT_mean=on.dT_del_mean, dT_max=on.dT_del_max, T_del=on.T_del_mean - C0)
    for Q in (15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 1e9):
        f = replace(base, control=replace(base.control, Q_max=Q * 1e3))
        row = dict(Q=Q, **{dn: both(f, x) for dn, x in designs})
        res["capacity"].append(row)
        print("Q", Q, {dn: (round(row[dn]["T_nom"], 1), round(row[dn]["T_weak"], 1), round(row[dn]["t"]), round(row[dn]["t_cap"], 1)) for dn, _ in designs}, flush=True)
    for tau, warm in ((0.0, False), (5.0, False), (10.0, False), (20.0, False), (30.0, False), (5.0, True), (10.0, True), (20.0, True), (30.0, True)):
        f = replace(base, control=replace(base.control, tau_pc=tau, pc_warm_start=warm))
        row = dict(tau=tau, warm=warm, **{dn: both(f, x) for dn, x in designs})
        # time until the delivered temperature of the J2601 fill is inside the T40 window (below -33 degC)
        fj = op.apply(replace(f, store_every=0.25), designs[0][1]); oj = fj.run()
        ix = np.where((oj.s["T_del"] - C0 <= -33.0) & (oj.s["mdot"] > 0))[0]
        row["t_window"] = float(oj.s["t"][ix[0]]) if len(ix) else float("nan")
        res["lag"].append(row)
        print("tau", tau, warm, row["t_window"], {dn: (round(row[dn]["T_nom"], 1), round(row[dn]["T_weak"], 1)) for dn, _ in designs}, flush=True)
    for dT in (0.0, 1.0, 2.0, 3.0, 5.0):
        row = dict(dT=dT)
        for dn, x in designs:
            xx = np.array(x, float); xx[5] += dT; xx[6] += dT
            row[dn] = both(base, xx)
        res["offset"].append(row)
        print("offset", dT, {dn: (round(row[dn]["T_nom"], 1), round(row[dn]["T_weak"], 1)) for dn, _ in designs}, flush=True)
    # set point that restores the robust constraint for the least-electricity design when the block responds in 10 s from warm
    save("precooler", res)


# ---------------------------------------------------------------------------------------------------------
def compressor():
    opt = L("optimise")[25.0]
    base = base_fill(25.0)
    oj = op.apply(base, op.j2601(25.0)).run()
    outs = {k: op.apply(base, opt["robust"]["picks"][k]["x"]).run() for k in ("fast", "knee", "lean")}
    res = dict(rows=[])
    eco = Economics()

    def line(name, spec=None, aux=0.0, ref_mult=1.0):
        aj = account(oj, spec)
        row = dict(name=name, aux=aux, ref_mult=ref_mult, j=dict(e_c=aj["e_comp"], e_r=aj["e_ref"] * ref_mult, e=aj["e_comp"] + aj["e_ref"] * ref_mult + aux))
        for k, o in outs.items():
            a = account(o, spec)
            e = a["e_comp"] + a["e_ref"] * ref_mult + aux
            row[k] = dict(e_c=a["e_comp"], e_r=a["e_ref"] * ref_mult, e=e, d_abs=row["j"]["e"] - e, d_rel=100 * (1 - e / row["j"]["e"]))
        res["rows"].append(row)
        print(name, round(row["j"]["e"], 3), {k: (round(row[k]["d_abs"], 3), round(row[k]["d_rel"], 2)) for k in outs}, flush=True)
    line("base")
    for eta in (0.50, 0.60, 0.80):
        line("eta_s %.2f" % eta, CompressorSpec(eta_s=eta))
    for dT in (20.0, 30.0):
        line("intercooler %d K" % dT, CompressorSpec(dT_ic=dT))
    for n in (3, 4):
        line("%d stages" % n, CompressorSpec(stages=n))
    for aux in (0.2, 0.5, 1.0):
        line("auxiliary %.1f kWh/kg" % aux, aux=aux)
    for m in (0.5, 2.0):
        line("refrigeration work x %.1f" % m, ref_mult=m)
    line("worst combination", CompressorSpec(eta_s=0.50, dT_ic=30.0), aux=0.5, ref_mult=0.5)
    save("compressor", res)


# ---------------------------------------------------------------------------------------------------------
def numerics():
    num, opt = L("numerics"), L("optimise")[25.0]
    base = base_fill(25.0)
    X = opt["robust"]["X"]
    lean = np.array(opt["robust"]["picks"]["lean"]["x"])
    res = {}
    # (a) pressure projection: iterations and residual, baseline fill and every robust design under both closures
    st = []
    for x in [op.j2601(25.0)] + list(X):
        for f in (base, op.low_mixing(base, op.MIX_DATA)):
            o = op.apply(f, x).run()
            st.append((o.steps, o.proj_iter_mean, o.proj_iter_max, o.proj_residual_max, o.mix_limited_steps, o.closure_gas, o.closure_wall))
    st = np.array(st)
    res["projection"] = dict(fills=len(st), iter_mean=float(st[:, 1].mean()), iter_max=int(st[:, 2].max()), residual_max=float(st[:, 3].max()),
                             mix_limited=int(st[:, 4].sum()), steps=int(st[:, 0].sum()), closure_gas=float(st[:, 5].max()), closure_wall=float(st[:, 6].max()))
    print(res["projection"], flush=True)
    # (b) tolerance of the projection
    tol = []
    for tp in (1e-3, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4):
        row = [tp]
        for x in (op.j2601(25.0), lean):
            o = op.apply(replace(base, tol_P=tp), x).run()
            ow = op.apply(replace(op.low_mixing(base, op.MIX_DATA), tol_P=tp), x).run()
            row += [o.t_fill, o.T_hot - C0, ow.T_hot - C0, account(o)["e_station"], o.proj_iter_mean]
        tol.append(row)
        print("tol", row, flush=True)
    res["tol"] = np.array(tol)
    # (c) stability numbers of the explicit wall scheme
    fo = {}
    for dt in (0.2, 0.1, 0.05, 0.0125):
        dx, k, rc = Wall().grid(dt)
        fo[dt] = dict(n=len(dx), Fo_max=float(np.max(k * dt / (rc * dx ** 2))), dx_min_mm=float(dx.min() * 1e3))
    res["fourier"] = fo
    dxb, kb, rcb = jrc.tank_29L().boss_grid(0.05)
    res["fourier_boss"] = float(np.max(kb * 0.05 / (rcb * dxb ** 2)))
    # largest fraction of a zone mass exchanged by mixing in one step, and of the gas-wall coupling
    f = op.apply(replace(op.low_mixing(base, dict(beta=1.0, Ri_c=10.0)), store_every=0.05), op.j2601(25.0)); o = f.run()
    res["mix_fraction_max"] = float(np.max(o.s["m_x"]) * 0.05 / (0.5 * 0.141 * rho_PT(table(), 5e6, base.T_amb)))
    print("Fourier", fo, res["fourier_boss"], "mix fraction", res["mix_fraction_max"], flush=True)
    # (d) observed order of the time integration, baseline fill (from run_all.numerics) and the least-electricity design
    dts = np.array([(r[0], r[2]) for r in num["dt"]])
    order = [math.log(abs(dts[i, 1] - dts[i + 1, 1]) / abs(dts[i + 1, 1] - dts[i + 2, 1]), 2) for i in range(len(dts) - 2)
             if abs(dts[i + 1, 1] - dts[i + 2, 1]) > 0]
    res["order_baseline"] = order
    res["richardson_baseline"] = float(dts[-1, 1] - (dts[-2, 1] - dts[-1, 1]))      # first-order extrapolation to dt = 0
    dl = []
    for dt in (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625):
        o = op.apply(replace(base, dt=dt), lean).run()
        ow = op.apply(replace(op.low_mixing(base, op.MIX_DATA), dt=dt), lean).run()
        dl.append((dt, o.t_fill, o.T_hot - C0, ow.T_hot - C0, account(o)["e_station"], o.soc))
    res["dt_lean"] = np.array(dl)
    print("order", order, "richardson", res["richardson_baseline"], "\n", res["dt_lean"], flush=True)
    # (e) the whole robust front evaluated again with a four times smaller step, a finer wall and a tighter tolerance
    fine = lambda f: replace(f, dt=0.0125, tol_P=1e-3, tank=replace(f.tank, wall=replace(f.tank.wall, n_liner=12, n_cfrp=16)))
    d = []
    for x, F in zip(X, opt["robust"]["F"]):
        o = op.apply(fine(base), x).run()
        ow = op.apply(fine(op.low_mixing(base, op.MIX_DATA)), x).run()
        o0 = op.apply(base, x).run()
        ow0 = op.apply(op.low_mixing(base, op.MIX_DATA), x).run()
        d.append((o.t_fill - o0.t_fill, account(o)["e_station"] - account(o0)["e_station"], o.T_hot - o0.T_hot, ow.T_hot - ow0.T_hot,
                  ow.T_hot - C0, o.T_hot - C0, o.soc, ow0.T_hot - C0, account(o0)["e_station"]))
    d = np.array(d)
    res["front_fine"] = d
    print("fine front: max |dt_f| %.2f s, max |de| %.4f kWh/kg (%.3f %%), dT_hot %.3f..%.3f K, dT_weak %.3f..%.3f K, designs above 85 degC: %d (max %.3f), "
          "SOC min %.3f" % (np.abs(d[:, 0]).max(), np.abs(d[:, 1]).max(), 100 * np.abs(d[:, 1] / d[:, 8]).max(), d[:, 2].min(), d[:, 2].max(),
                            d[:, 3].min(), d[:, 3].max(), int((np.maximum(d[:, 4], d[:, 5]) > 85.0 + 1e-9).sum()), np.maximum(d[:, 4], d[:, 5]).max(), d[:, 6].min()), flush=True)
    save("numerics_checks", res)
    # (f) optimiser settings: twice the number of generations, same seed
    t0 = time.time()
    fr = op.nsga2(base, pop=100, gens=160, seed=11, robust=op.MIX_DATA, seeds=(op.j2601(25.0),))
    res["gens160"] = dict(F=fr["F"], X=fr["X"], wall_s=time.time() - t0)
    save("numerics_checks", res)


# ---------------------------------------------------------------------------------------------------------
def twozone():
    opt = L("optimise")[25.0]
    base = base_fill(25.0)
    designs = [("j2601", op.j2601(25.0)), ("lean", np.array(opt["robust"]["picks"]["lean"]["x"]))]
    res = {}

    def run(f, x):
        row = {}
        for cn, mixc in (("cal", None), ("weak", op.MIX_DATA)):
            ff = op.apply(op.low_mixing(f, mixc) if mixc else f, x)
            ff.store_every = 0.5
            o = ff.run()
            u_min, Ri_max = jet_numbers(o)
            row[cn] = dict(T_hot=o.T_hot - C0, T_mix=o.Tbulk_max - C0, Tu=o.Tu_max - C0, Tl=o.Tl_max - C0, dT_end=o.Tu_end - o.Tl_end,
                           u_min=u_min, Ri_max=Ri_max, t=o.t_fill, soc=o.soc,
                           lower_hotter_s=float(np.sum(o.s["T_l"] > o.s["T_u"] + 0.05) * 0.5))
        return row
    for key, vals, mk in (("phi", (0.3, 0.4, 0.5, 0.6, 0.7), lambda v: replace(base, closure=replace(base.closure, phi=v))),
                          ("chi", (0.0, 0.25, 0.5, 0.75, 1.0), lambda v: replace(base, closure=replace(base.closure, chi=v))),
                          ("aspect", (2.0, 3.0, 4.0, 5.0, 6.0), lambda v: replace(base, tank=tank_of(0.141, aspect=v))),
                          ("d_inj", (0.003, 0.005, 0.008, 0.010, 0.015), lambda v: replace(base, tank=tank_of(0.141, d_inj=v)))):
        res[key] = []
        for v in vals:
            row = dict(v=v, **{dn: run(mk(v), x) for dn, x in designs})
            res[key].append(row)
            print(key, v, {dn: (round(row[dn]["cal"]["T_hot"], 1), round(row[dn]["weak"]["T_hot"], 1), round(row[dn]["weak"]["dT_end"], 1),
                                round(row[dn]["cal"]["u_min"], 1), round(row[dn]["weak"]["lower_hotter_s"], 1)) for dn, _ in designs}, flush=True)
    # fill without precooling: is the upper zone still the hotter one?
    f = replace(base, control=replace(base.control, precool=False, r1=5.0, r2=5.0))
    f.store_every = 0.5
    o = f.run()
    res["no_precool"] = dict(Tu=o.Tu_max - C0, Tl=o.Tl_max - C0, lower_hotter_s=float(np.sum(o.s["T_l"] > o.s["T_u"] + 0.05) * 0.5), t=o.t_fill)
    print("no precool", res["no_precool"], flush=True)
    save("twozone_checks", res)


if __name__ == "__main__":
    parts = [a for a in sys.argv[1:] if not a.startswith("--")] or ["robust_region", "bound", "split", "tank_knowledge", "precooler", "compressor", "numerics", "twozone"]
    for p in parts:
        t0 = time.time()
        globals()[p]()
        print(p, "done in %.0f s" % (time.time() - t0), flush=True)
