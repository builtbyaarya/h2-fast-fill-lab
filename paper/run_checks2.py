"""
Further checks of the assumptions. Each part writes one file to
paper/results/ and is read by build_manuscript.py. run_all.py and run_checks.py must have been run first.

Usage:  python paper/run_checks2.py [part ...]
parts:  hx_block      precooler as a heat exchanger block with thermal mass, flow- and pressure-dependent
                      effectiveness and a chiller of limited capacity
        bound_cross   the fills designed for the base bound evaluated under the closures of the other bounds, and the
                      fronts of the smaller bounds under the closure of the base bound
        margin        the robust problem solved again with a temperature margin below 85 degC
        chi           inlet split for every selected design and ambient temperature
        refrigerant   other refrigerants in the precooling cycle
        comp_map      bounds on the saving for any compressor efficiency map between 0.50 and 0.80
        precooled_mc  joint sampling of the unpublished inputs of the six precooled validation fills
        monotone      maximum local temperature over the full grid of closure parameters for 60 robust designs
        ramp_bound    the shortest fill with a higher bound on the ramp rate, and constant ramps at -40 degC
        refine        local refinement of the least-electricity designs to resolve the cost of robustness
"""
import math, os, pickle, sys, time
from dataclasses import replace
from itertools import product
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from h2lab.research import jrc, optimize as op
from h2lab.research.station import CompressorSpec, account, refill_work, KWH
from h2lab.research.twozone import Closure, Fill, Station, cop_curve

C0 = 273.15
OUT = os.path.join(HERE, "results")
L = lambda n: pickle.load(open(os.path.join(OUT, n + ".pkl"), "rb"))
ETA_REF = 0.90          # motor and mechanical efficiency of the refrigeration compressor, as in station.py
AL_MASS, AL_CP = 1400.0, 900.0     # kg of aluminium (Elgowainy et al. 2017) and its specific heat, J/(kg K)
CHILLER = 13.0e3                   # W (Elgowainy et al. 2017)


def save(name, obj):
    with open(os.path.join(OUT, name + ".pkl"), "wb") as f:
        pickle.dump(obj, f)
    print("saved", name, flush=True)


def base_fill(T_amb_C=25.0, **kw):
    return Fill(T_amb=C0 + T_amb_C, **kw)


def picks25():
    opt = L("optimise")[25.0]
    return [("j2601", op.j2601(25.0))] + [(k, np.array(opt["robust"]["picks"][k]["x"])) for k in ("fast", "knee", "lean")]


def cop_at(st, T_amb, T_evap):
    c = cop_curve(st, T_amb)
    j = min(max((T_evap - c[0]) / c[1], 0.0), len(c) - 3.000001)
    j0 = int(j)
    return c[2 + j0] * (1 - (j - j0)) + c[3 + j0] * (j - j0)


# ---------------------------------------------------------------------------------------------------------
def hx_block():
    base = base_fill(25.0)
    C = AL_MASS * AL_CP
    res = dict(C=C, chiller=CHILLER, follow=[], const=[], sens=[], b2b=[])

    def run(x, C=C, Q=CHILLER, ntu=3.0, T0=0.0):
        f = replace(base, control=replace(base.control, hx_C=C, hx_Q=Q, hx_NTU=ntu, hx_T0=T0), store_every=0.5)
        on = op.apply(f, x).run()
        ow = op.apply(op.low_mixing(f, op.MIX_DATA), x).run()
        a = account(on)
        Tb = 0.5 * (C0 + x[5] + on.T_block_end)
        e_ref = on.E_cool / cop_at(base.station, base.T_amb, Tb - base.station.pinch) / ETA_REF / on.m_added / KWH
        return dict(T_nom=on.T_hot - C0, T_weak=ow.T_hot - C0, t=on.t_fill, soc=on.soc, e_c=a["e_comp"], e_r=e_ref,
                    e=a["e_comp"] + e_ref, E_cool=on.E_cool, blk_rise=on.T_block_end - (C0 + x[5]), eps_min=on.hx_eps_min,
                    dT_del_max=on.dT_del_max, dT_del_mean=on.dT_del_mean, T_del=on.T_del_mean - C0, m=on.m_added,
                    eps_series=None)

    ideal = {}
    for dn, x in picks25():
        on = op.apply(base, x).run(); ow = op.apply(op.low_mixing(base, op.MIX_DATA), x).run(); a = account(on)
        ideal[dn] = dict(T_nom=on.T_hot - C0, T_weak=ow.T_hot - C0, t=on.t_fill, e=a["e_station"], e_c=a["e_comp"], e_r=a["e_ref"],
                         E_cool=on.E_cool, m=on.m_added)
    res["ideal"] = ideal
    # (a) the block held at the set point of the start of the fill, with the set-point profile of each design as target
    for dn, x in picks25():
        r = run(x)
        res["follow"].append(dict(design=dn, **r))
        print("follow", dn, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    # (b) one block temperature for the whole fill: the warmest block that keeps the weak-mixing temperature at 85 degC
    for dn, x in picks25():
        if dn in ("j2601", "fast"):
            xx = np.array(x, float); xx[6] = xx[5]
            r = run(xx); r.update(design=dn, T_block=xx[5]); res["const"].append(r)
            continue
        lo, hi = -40.0, 0.0
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            xx = np.array(x, float); xx[5] = xx[6] = mid
            if run(xx)["T_weak"] > 85.0:
                hi = mid
            else:
                lo = mid
        xx = np.array(x, float); xx[5] = xx[6] = lo
        r = run(xx); r.update(design=dn, T_block=lo); res["const"].append(r)
        print("const", dn, "block %.2f degC" % lo, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    # (c) sensitivity of the least-electricity result to the block and the chiller
    lean_c = [r for r in res["const"] if r["design"] == "lean"][0]
    xl = np.array(dict(picks25())["lean"], float); xl[5] = xl[6] = lean_c["T_block"]
    for name, kw in (("base", {}), ("NTU 2", dict(ntu=2.0)), ("NTU 5", dict(ntu=5.0)), ("block 1000 kg", dict(C=1000.0 * AL_CP)),
                     ("block 500 kg", dict(C=500.0 * AL_CP)), ("chiller 8 kW", dict(Q=8.0e3)), ("chiller 20 kW", dict(Q=20.0e3)), ("chiller 30 kW", dict(Q=30.0e3)),
                     ("block 5 K warm at the start", dict(T0=C0 + lean_c["T_block"] + 5.0)),
                     ("block at ambient at the start", dict(T0=base.T_amb))):
        r = run(xl, **kw); r.update(name=name); res["sens"].append(r)
        print("sens", name, round(r["T_weak"], 2), round(r["blk_rise"], 2), round(r["eps_min"], 3), round(r["dT_del_max"], 2), flush=True)
    # (d) back-to-back fills: rise of the block temperature per fill when the chiller cannot remove the heat of one
    #     fill within the fill and the idle time of 120 s
    for r in res["const"]:
        for Q in (8.0e3, 13.0e3, 20.0e3, 30.0e3):
            rise = max(0.0, r["E_cool"] - Q * (r["t"] + 120.0)) / C
            res["b2b"].append(dict(design=r["design"], Q=Q, rise_per_fill=rise, E_cool_kWh=r["E_cool"] / KWH,
                                   mean_load_kW=r["E_cool"] / (r["t"] + 120.0) / 1e3))
    for b in res["b2b"]:
        print("b2b", b, flush=True)
    res["cooldown_h"] = C * (base.T_amb - (C0 - 40.0)) / CHILLER / 3600.0
    save("hx_block", res)


# ---------------------------------------------------------------------------------------------------------
def bound_cross():
    bd, opt = L("bound"), L("optimise")[25.0]
    base = base_fill(25.0)
    X6 = opt["robust"]["X"]; F6 = opt["robust"]["F"]
    t_ref = op.evaluate(op.j2601(25.0), base)[0][0]
    pk = dict(picks25())
    res = dict(rows=[])
    for row in bd["bounds"]:
        r = row["Ri_c"]
        T = np.array([op.apply(op.low_mixing(base, dict(beta=0.15, Ri_c=r)), x).run().T_hot - C0 for x in X6])
        out = dict(bound=row["bound"], Ri_c=r, n_over=int((T > 85.0 + 1e-9).sum()), n=len(T), T_max=float(T.max()),
                   over_max=float(T.max() - 85.0), e_lean_own=row["e_lean"], e_ref=row["e_ref"])
        for k, x in pk.items():
            out[k] = op.apply(op.low_mixing(base, dict(beta=0.15, Ri_c=r)), x).run().T_hot - C0
        res["rows"].append(out)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
    # for comparison: the fronts optimised for the smaller bounds evaluated with the closure of the base bound
    mix = L("mixing")
    r_base = [row["Ri_c"] for row in bd["bounds"] if abs(row["bound"] - mix["spread_max"]) < 1e-9][0]
    res["lower"] = []
    for row in bd["bounds"]:
        if row["bound"] >= mix["spread_max"] - 1e-9:
            continue
        T = np.array([op.apply(op.low_mixing(base, dict(beta=0.15, Ri_c=r_base)), x).run().T_hot - C0 for x in row["X"]])
        out = dict(bound=row["bound"], n_over=int((T > 85.0 + 1e-9).sum()), n=len(T), over_max=float(T.max() - 85.0))
        res["lower"].append(out)
        print("designs for", row["bound"], "K under the base closure:", out, flush=True)
    save("bound_cross", res)


# ---------------------------------------------------------------------------------------------------------
def margin():
    base = base_fill(25.0)
    x0 = op.j2601(25.0)
    fr0 = op.evaluate(x0, base)[0]
    res = dict(rows=[], t_ref=float(fr0[0]), e_ref=float(fr0[1]))
    T_keep = op.T_LIMIT
    for m in (2.0, 5.0):
        op.T_LIMIT = T_keep - m
        fr = op.nsga2(base, pop=100, gens=80, seed=11, robust=op.MIX_DATA, seeds=(x0,))
        F = fr["F"]
        ok = F[:, 0] <= fr0[0] + 1e-9
        row = dict(margin=m, t_fast=float(F[:, 0].min()), e_lean=float(F[ok, 1].min()), n=len(F), F=F, X=fr["X"])
        res["rows"].append(row)
        print({k: v for k, v in row.items() if k not in ("F", "X")}, flush=True)
        save("margin", res)
    op.T_LIMIT = T_keep


# ---------------------------------------------------------------------------------------------------------
def chi():
    optall = L("optimise")
    res = dict(rows=[])
    for T in (25.0, 0.0, 40.0):
        base = base_fill(T)
        pk = optall[T]["robust"]["picks"]
        designs = [("j2601", op.j2601(T))] + [(k, np.array(pk[k]["x"])) for k in ("fast", "knee", "lean") if k in pk]
        for dn, x in designs:
            row = dict(T_amb=T, design=dn, chi=[], T_weak=[], T_nom=[], hot_zone=[])
            for c in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0):
                f = replace(base, closure=replace(base.closure, chi=c))
                on = op.apply(f, x).run(); ow = op.apply(op.low_mixing(f, op.MIX_DATA), x).run()
                row["chi"].append(c); row["T_weak"].append(ow.T_hot - C0); row["T_nom"].append(on.T_hot - C0)
                row["hot_zone"].append("upper" if ow.Tu_max >= ow.Tl_max else "lower")
            row["argmax"] = row["chi"][int(np.argmax(row["T_weak"]))]
            res["rows"].append(row)
            print(T, dn, "max at chi", row["argmax"], [round(v, 1) for v in row["T_weak"]], row["hot_zone"], flush=True)
    save("chi", res)


# ---------------------------------------------------------------------------------------------------------
def refrigerant():
    import CoolProp.CoolProp as CP
    opt = L("optimise")[25.0]
    lean = np.array(opt["robust"]["picks"]["lean"]["x"])
    res = dict(rows=[])
    for name in ("R134a", "R404A", "R507A", "Propane", "R1234yf"):
        base = base_fill(25.0, station=Station(refrigerant=name))
        oj = op.apply(base, op.j2601(25.0)).run(); ol = op.apply(base, lean).run()
        aj, al = account(oj), account(ol)
        row = dict(name=name, j_e=aj["e_station"], j_er=aj["e_ref"], l_e=al["e_station"], l_er=al["e_ref"],
                   d_abs=aj["e_station"] - al["e_station"], d_rel=100 * (1 - al["e_station"] / aj["e_station"]),
                   cop_j=oj.E_cool / oj.E_ref, cop_l=ol.E_cool / ol.E_ref,
                   p_evap_j=CP.PropsSI("P", "T", C0 - 48.0, "Q", 1, name) / 1e5,
                   p_evap_l=CP.PropsSI("P", "T", C0 + lean[5] - 8.0, "Q", 1, name) / 1e5)
        res["rows"].append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    save("refrigerant", res)


# ---------------------------------------------------------------------------------------------------------
def comp_map():
    """The compressor efficiency of a real machine varies with the delivery pressure and the load. Whatever the map,
    it acts on the refill of each bank. Here each bank is refilled with an efficiency of 0.50 or 0.80 (8 combinations)."""
    opt = L("optimise")[25.0]
    base = base_fill(25.0)
    outs = dict(j=op.apply(base, op.j2601(25.0)).run(), lean=op.apply(base, opt["robust"]["picks"]["lean"]["x"]).run(),
                fast=op.apply(base, opt["robust"]["picks"]["fast"]["x"]).run())
    rw = {k: {eta: refill_work(o, CompressorSpec(eta_s=eta)) for eta in (0.50, 0.70, 0.80)} for k, o in outs.items()}
    er = {k: account(o)["e_ref"] for k, o in outs.items()}
    res = dict(bank_mass={k: [r["m"] for r in rw[k][0.70]["rows"]] for k in outs}, combos=[], m={k: o.m_added for k, o in outs.items()})

    def e_of(k, etas):
        W = sum(rw[k][eta]["rows"][i]["w"] * rw[k][eta]["rows"][i]["m"] for i, eta in enumerate(etas))
        return W / (0.95 * 0.95) / outs[k].m_added / KWH + er[k]
    for etas in product((0.50, 0.80), repeat=3):
        ej = e_of("j", etas)
        row = dict(etas=etas, e_j=ej)
        for k in ("lean", "fast"):
            e = e_of(k, etas)
            row[k] = dict(e=e, d_abs=ej - e, d_rel=100 * (1 - e / ej))
        res["combos"].append(row)
        print(etas, round(ej, 3), {k: (round(row[k]["d_abs"], 3), round(row[k]["d_rel"], 2)) for k in ("lean", "fast")}, flush=True)
    for k in ("lean", "fast"):
        res[k + "_abs"] = (min(r[k]["d_abs"] for r in res["combos"]), max(r[k]["d_abs"] for r in res["combos"]))
        res[k + "_rel"] = (min(r[k]["d_rel"] for r in res["combos"]), max(r[k]["d_rel"] for r in res["combos"]))
    print(res["bank_mass"], res["lean_abs"], res["lean_rel"], res["fast_abs"], res["fast_rel"], flush=True)
    save("comp_map", res)


# ---------------------------------------------------------------------------------------------------------
def precooled_mc(n=400, seed=3):
    """Joint sampling of the inputs that the sources of the six precooled 29 L fills do not give."""
    rng = np.random.default_rng(seed)
    Ti = jrc.table8_implied_T()
    bias, lo, hi, samples = [], [], [], []
    for _ in range(n):
        dT_in = rng.uniform(-10.0, 5.0); liner = rng.uniform(0.003, 0.006); boss = rng.uniform(0.5, 1.5)
        dTamb = rng.uniform(-5.0, 5.0); dTw = rng.uniform(0.0, 5.0)
        pred = []
        for Tpc, T0, Pe, aprr, s in jrc.TABLE8:
            dur = (Pe - 2.0) / aprr * 60.0
            r1, r2, Pb = jrc.two_stage(2.0e6, Pe * 1e6, dur)
            f = jrc.rig_fill(jrc.tank_29L(boss_area=jrc.BOSS_AREA_FIT * boss, liner=liner), 2.0e6, Pe * 1e6, C0 + T0, r1, r2, Pb,
                             T_in=C0 + Tpc + dT_in, T_amb=jrc.T_AMB + dTamb)
            f.T_wall0 = C0 + T0 + dTw
            o = f.run()
            pred.append(0.5 * (o.Tu_end + o.Tl_end) - C0)
        e = np.array(pred) - Ti
        bias.append(e.mean()); lo.append(e.min()); hi.append(e.max()); samples.append((dT_in, liner, boss, dTamb, dTw))
    bias = np.array(bias); S = np.array(samples)
    res = dict(n=n, bias=bias, lo=np.array(lo), hi=np.array(hi), samples=S, p025=float(np.percentile(bias, 2.5)),
               p50=float(np.percentile(bias, 50)), p975=float(np.percentile(bias, 97.5)), frac_pos=float((bias > 0).mean()),
               corr=[float(np.corrcoef(S[:, i], bias)[0, 1]) for i in range(S.shape[1])])
    print({k: v for k, v in res.items() if k not in ("bias", "lo", "hi", "samples")}, flush=True)
    save("precooled_mc", res)


# ---------------------------------------------------------------------------------------------------------
def monotone():
    reg, optall = L("robust_region"), L("optimise")
    betas, rics = reg["betas"], reg["rics"]
    res = dict(rows=[], n_designs=0)
    worst_b, worst_r = -1e9, -1e9
    for T in (25.0, 0.0, 40.0):
        base = base_fill(T)
        X = optall[T]["robust"]["X"]
        for x in X[np.linspace(0, len(X) - 1, 20).round().astype(int)]:
            M = np.array([[op.apply(op.low_mixing(base, dict(beta=float(b), Ri_c=float(r))), x).run().T_hot for r in rics] for b in betas])
            db, dr = float(np.diff(M, axis=0).max()), float(np.diff(M, axis=1).max())
            worst_b, worst_r = max(worst_b, db), max(worst_r, dr)
            res["rows"].append((T, db, dr)); res["n_designs"] += 1
        print(T, "largest rise with beta %.4f K, with Ri_c %.4f K" % (worst_b, worst_r), flush=True)
        res["max_rise_beta"], res["max_rise_ric"] = worst_b, worst_r
        save("monotone", res)


# ---------------------------------------------------------------------------------------------------------
def ramp_bound():
    """The shortest fill sits on the upper bound of the ramp rate (40 MPa/min). Here the bound is raised to see what
    limits the fill time then, and a single constant ramp at -40 degC is given as a tank-specific comparator."""
    base = base_fill(25.0)
    x0 = op.j2601(25.0)
    t_ref = op.evaluate(x0, base)[0][0]
    res = dict(t_ref=float(t_ref), const=[], fronts=[])
    for r in (18.5, 25.0, 30.0, 40.0, 60.0, 80.0):
        x = np.array([r, r, 0.5, 2.0, 2.0, -40.0, -40.0])
        on = op.apply(base, x).run(); ow = op.apply(op.low_mixing(base, op.MIX_DATA), x).run(); a = account(on)
        row = dict(r=r, t=on.t_fill, T_nom=on.T_hot - C0, T_weak=ow.T_hot - C0, e=a["e_station"], mdot_max=on.mdot_max,
                   t_cap=on.t_pc_capacity, soc=on.soc, P_max=on.P_max / 1e6, dT_del_max=on.dT_del_max)
        res["const"].append(row)
        print("const ramp", {k: round(float(v), 3) for k, v in row.items()}, flush=True)
    for rmax in (60.0, 80.0):
        up = np.array(op.UPPER, float); up[0] = up[1] = rmax
        fr = op.nsga2(base, pop=100, gens=80, seed=11, robust=op.MIX_DATA, seeds=(x0,), upper=up)
        F, X = fr["F"], fr["X"]
        i = int(np.argmin(F[:, 0]))
        on = op.apply(base, X[i]).run(); ow = op.apply(op.low_mixing(base, op.MIX_DATA), X[i]).run()
        ok = F[:, 0] <= t_ref + 1e-9
        row = dict(rmax=rmax, t_fast=float(F[i, 0]), e_fast=float(F[i, 1]), x_fast=X[i], T_nom=on.T_hot - C0, T_weak=ow.T_hot - C0,
                   mdot_max=on.mdot_max, t_cap=on.t_pc_capacity, dT_del_max=on.dT_del_max, P_max=on.P_max / 1e6,
                   e_lean=float(F[ok, 1].min()), F=F, X=X)
        res["fronts"].append(row)
        print({k: (np.round(v, 3) if not isinstance(v, np.ndarray) or v.size < 10 else "...") for k, v in row.items() if k not in ("F", "X")}, flush=True)
        save("ramp_bound", res)
    save("ramp_bound", res)


# ---------------------------------------------------------------------------------------------------------
def refine():
    """Least station electricity at a fill time up to the J2601 fill time, nominal and robust, refined with a
    deterministic local search (Nelder-Mead with restarts) from the NSGA-II designs, to resolve the cost of robustness."""
    from scipy.optimize import minimize
    opt = L("optimise")[25.0]
    base = base_fill(25.0)
    x0 = op.j2601(25.0)
    fj = op.evaluate(x0, base)[0]
    t_ref, e_ref = float(fj[0]), float(fj[1])
    lo, up = np.array(op.LOWER, float), np.array(op.UPPER, float)
    res = dict(t_ref=t_ref, e_ref=e_ref)

    def solve(robust, starts):
        def obj(z):
            x = np.clip(lo + (up - lo) * z, lo, up)
            f, g = op.evaluate(x, base, robust=robust)
            pen = 0.0
            for gi, w in ((g[0], 0.05), (g[1], 0.05), (g[2], 0.5), (g[3] if robust else -1.0, 0.05), ((f[0] - t_ref), 0.005)):
                if gi > 0:
                    pen += 0.02 + w * gi
            return f[1] + pen
        best = None
        for xs in starts:
            z = (np.clip(xs, lo, up) - lo) / (up - lo)
            for _ in range(4):
                r = minimize(obj, z, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=1500, maxfev=1500, adaptive=True))
                z = np.clip(r.x, 0, 1)
            x = np.clip(lo + (up - lo) * z, lo, up)
            f, g = op.evaluate(x, base, robust=robust)
            feas = g[0] <= 1e-9 and g[1] <= 1e-9 and g[2] <= 1e-9 and (not robust or g[3] <= 1e-9) and f[0] <= t_ref + 1e-9
            print("  start ->", np.round(x, 2), np.round(f, 4), "feasible", feas, flush=True)
            if feas and (best is None or f[1] < best[1][1]):
                best = (x, f, g)
        return best
    for name, robust in (("nominal", None), ("robust", op.MIX_DATA)):
        F, X = opt[name]["F"], opt[name]["X"]
        ok = np.where(F[:, 0] <= t_ref + 1e-9)[0]
        order = ok[np.argsort(F[ok, 1])][:3]
        b = solve(robust, [X[i] for i in order])
        e_ga = float(F[ok, 1].min())
        res[name] = dict(x=b[0], t=float(b[1][0]), e=float(b[1][1]), e_ga=e_ga, saving=100 * (1 - b[1][1] / e_ref), saving_ga=100 * (1 - e_ga / e_ref))
        print(name, res[name], flush=True)
        save("refine", res)
    res["cost_pct"] = 100 * (res["robust"]["e"] / res["nominal"]["e"] - 1)
    res["cost_abs"] = res["robust"]["e"] - res["nominal"]["e"]
    # the refined nominal design under the weakest plausible mixing
    res["nominal_weak"] = op.apply(op.low_mixing(base, op.MIX_DATA), res["nominal"]["x"]).run().T_hot - C0
    print("cost of robustness %.3f %% (%.4f kWh/kg); refined nominal design under weak mixing %.2f degC" % (res["cost_pct"], res["cost_abs"], res["nominal_weak"]), flush=True)
    save("refine", res)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["hx_block", "bound_cross", "chi", "refrigerant", "comp_map", "precooled_mc", "margin", "monotone"]
    for p in parts:
        t0 = time.time()
        globals()[p]()
        print(p, "done in %.0f s" % (time.time() - t0), flush=True)
