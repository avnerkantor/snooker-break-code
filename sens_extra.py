r"""sens_extra.py -- the snooker sensitivity runs of Section IV C and Table S6: one parameter of the main set changed at a time.
Usage: python sens_extra.py VARIANT N SEED OUT [CFG]   (as sens_run.py; the paper uses N = 300, SEED = 900)
fin_base is the main set. fin_<name>_lo / fin_<name>_hi change one parameter:
  mus 0.15/0.25, mur 0.005/0.02, fb (ball-ball friction) x0.5/x2, ec (cushion restitution) 0.98/1.19, E (contact stiffness) x0.5/x2,
  damp (contact damping) x0.5/x1.5, spin (sidespin decay) 11/44 rad/s^2.
fin_pk84 and fin_pk89 widen the pocket mouths to 84/87 mm and 88.9/92 mm (corner/middle; the main set has 80.14/84.57 mm)."""
import os, sys
import sens_run as SR
B = {"mus": 0.212, "mur": 0.0128, "f_c": 0.14, "m": 0.1406, "spin_decay": 22.0, "e_c": float(os.environ.get("REALSIM_EC", "1.04"))}; A = -6.7e-7
def kw(**ch): d = dict(B); d.update(ch); return d
SR.VARIANTS.update({
    "fin_base": (kw(), 1.0, A),
    "fin_mus_lo": (kw(mus=0.15), 1.0, A), "fin_mus_hi": (kw(mus=0.25), 1.0, A),
    "fin_mur_lo": (kw(mur=0.005), 1.0, A), "fin_mur_hi": (kw(mur=0.02), 1.0, A),
    "fin_fb_lo": (kw(), 0.5, A), "fin_fb_hi": (kw(), 2.0, A),
    "fin_ec_lo": (kw(e_c=0.98), 1.0, A), "fin_ec_hi": (kw(e_c=1.19), 1.0, A),
    "fin_E_lo": (kw(E=2.92e9), 1.0, A), "fin_E_hi": (kw(E=1.168e10), 1.0, A),
    "fin_damp_lo": (kw(), 1.0, 0.5 * A), "fin_damp_hi": (kw(), 1.0, 1.5 * A),
    "fin_spin_lo": (kw(spin_decay=11.0), 1.0, A), "fin_spin_hi": (kw(spin_decay=44.0), 1.0, A),
})
import realsim as RS
SR.VARIANTS.update({"fin_pk84": (kw(), 1.0, A), "fin_pk89": (kw(), 1.0, A)})
_PK = {"fin_pk84": (0.084, 0.087), "fin_pk89": (0.0889, 0.092)}.get(sys.argv[1] if len(sys.argv) > 1 else "")
if _PK:
    SR.RS.snooker_table = lambda: RS.table(3.569, 1.778, 0.04763, _PK[0], 0, 0.06735, 0.0889, 0.0889, _PK[1], 0, 0.05159, 0.05319, 0.0669)
if __name__ == "__main__":
    SR.main()
