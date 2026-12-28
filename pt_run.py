r"""pt_run.py INIT B0 B1 OUT -- run breaks B0..B1-1 of INIT in pooltool 1.0.1 (2D resolver, its own collision models;
ball and cloth parameters matched to ours). Run with the pooltool environment: .venv_pt\Scripts\python.exe."""
import sys, time
import numpy as np
import pooltool as pt
from pooltool.physics.resolve.resolver import Resolver
from pooltool.evolution.engine import SimulationEngine

R = 0.02625
import os
if os.environ.get("GAME_MOD", "core_run") == "pool_run":
    # pool (values as pool_run.POOL; sources in Table S5 of the supplement); 9-ft table with our pocket mouths and
    # cushion height, other jaw geometry pooltool's defaults (the same defaults pool_run.table uses)
    from pooltool.objects.table.specs import PocketTableSpecs
    R = 0.028575
    PAR = dict(R=R, m=0.165, u_s=0.21, u_r=0.010, e_b=0.93, e_c=0.79, f_c=0.17, u_sp_proportionality=2 * 10.0 / (5 * 9.81))
    _pw = 0.1016 if os.environ.get("POOL_TABLE", "wpa") == "pro" else 0.11589
    TABLE = pt.Table.from_table_specs(PocketTableSpecs(l=2.54, w=1.27, cushion_height=0.635 * 2 * R,
                                                       corner_pocket_width=_pw, side_pocket_width=0.12859, cushion_nose_radius=1e-6))
elif os.environ.get("REALSIM_PSET", "base") == "sourced":   # measured snooker values (Mathavan et al. 2009, 2010, 2014)
    # sidespin decay 22 rad/s^2 (Mathavan et al. 2014): same convention as ours, decay = 5 * prop * g / 2
    # e_c 1.04 (2026-12-16): pooltool's cushion gives the same head-on rolling rebound as ours, 0.818 (pt_cushion_check.py)
    PAR = dict(R=R, m=0.1406, u_s=0.212, u_r=0.0128, e_b=0.89, e_c=float(os.environ.get("REALSIM_EC", "1.04")), f_c=0.14, u_sp_proportionality=2 * 22.0 / (5 * 9.81))
    # our snooker table (realsim.snooker_table, WPBSA 3569 x 1778 mm), cushion height 0.7 x 2R, no nose radius (2026-12-13;
    # before this, pooltool's own snooker preset table was used: 3.5445 x 1.7465 m, 28 mm cushions, other pockets)
    from pooltool.objects.table.specs import SnookerTableSpecs
    TABLE = pt.Table.from_table_specs(SnookerTableSpecs(l=3.569, w=1.778, cushion_width=0.04763, cushion_height=0.7 * 2 * R,
        cushion_nose_radius=1e-6, corner_pocket_width=0.08014, corner_pocket_angle=0, corner_pocket_depth=0.06735,
        corner_pocket_radius=0.0889, corner_jaw_radius=0.0889, side_pocket_width=0.08457, side_pocket_angle=0,
        side_pocket_depth=0.05159, side_pocket_radius=0.05319, side_jaw_radius=0.0669))
else:
    PAR = dict(R=R, m=0.142, u_s=0.2, u_r=0.01, e_b=0.95, e_c=0.85, f_c=0.2)
    TABLE = pt.Table.from_game_type(pt.GameType.SNOOKER)
ENGINE = SimulationEngine(is_3d=False, resolver=Resolver.default(is_3d=False))


def make_system(S):
    balls = {}
    for i in range(S.shape[0]):
        b = pt.Ball.create(str(i), xy=(S[i, 0], S[i, 1]), **PAR)
        if i == 0:
            b.state.rvw[1, :2] = S[0, 2:4]; b.state.rvw[2] = S[0, 4:7]; b.state.s = 2   # sliding
        balls[str(i)] = b
    return pt.System(cue=pt.Cue(cue_ball_id="0"), table=TABLE, balls=balls)


def run(S, TG=None):
    sysm = make_system(S)
    try:
        pt.simulate(sysm, engine=ENGINE, inplace=True, max_events=20000)
    except Exception as ex:
        return -1, 0, None
    mask = 0; nbb = 0; tbb = []
    for ev in sysm.events:
        if ev.event_type == pt.EventType.BALL_POCKET:
            mask |= 1 << int(ev.ids[0] if ev.ids[0].isdigit() else ev.ids[1])
        elif ev.event_type == pt.EventType.BALL_BALL:
            nbb += 1; tbb.append(ev.time)
    XY = None
    if TG is not None:
        XY = np.zeros((len(TG), S.shape[0], 2))
        for i in range(S.shape[0]):
            st = pt.interpolate_ball_states(sysm.balls[str(i)], TG, extrapolate=True)
            XY[:, i] = [s.rvw[0, :2] for s in st]
        XY = (XY, np.searchsorted(np.sort(tbb), TG, side="right"), max(tbb) if tbb else 0.0)
    return mask, nbb, XY


def main():
    init, b0, b1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    d = np.load(init); ST = d["ST"][b0:b1]; DEL = d["DEL"]; TG = d["TG"]; n, nk = ST.shape[:2]; nd = len(DEL)
    PO = np.zeros((n, nk), np.int64); NB = np.zeros(n, np.int64); D = np.zeros((n, nd, len(TG)), np.float32)
    CN = np.zeros((n, len(TG)), np.float32); LA = np.zeros(n); t0 = time.time()
    for b in range(n):
        PO[b, 0], NB[b], g0 = run(ST[b, 0], TG)
        if g0 is not None: CN[b] = g0[1]; LA[b] = g0[2]
        for k in range(1, nk):
            m, _, g = run(ST[b, k], TG if k <= nd else None); PO[b, k] = m
            if g is not None and g0 is not None: D[b, k - 1] = np.sqrt(((g[0] - g0[0]) ** 2).sum(2).sum(1))
        if (b + 1) % 2 == 0 or b + 1 == n:
            np.savez_compressed(out, PO=PO[:b + 1], NB=NB[:b + 1], D=D[:b + 1], CN=CN[:b + 1], LA=LA[:b + 1], DEL=DEL, TG=TG, EPS=d["EPS"], NR=d["NR"])
            print(time.strftime("%H:%M:%S"), b + 1, "breaks, %.1f s per break" % ((time.time() - t0) / (b + 1)), flush=True)


if __name__ == "__main__":
    main()
