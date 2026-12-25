"""Follow-up to v21_design_checks.py: (a) NI rule p = max(item score, template t), both x1.11;
(b) end-to-end probability = futility gate (>= 22 of 32) x sealed joint power. ~1 min."""
import math, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from v21_design_checks import A9, SCORE_INFLATE, cluster_t_p, corr_binom, ret_p, save, sim_clusters, strat_score_z
from v21_power import holm_reject
rng = np.random.default_rng(4)
H = 6

def rej(g, l_, m):
    n = g.shape[2] * m
    ps = stats.norm.sf(strat_score_z(g.sum(2), l_.sum(2), np.full(H, n), .05, H)) * SCORE_INFLATE
    pt = cluster_t_p((g - l_) / m) * SCORE_INFLATE
    p = np.maximum(ps, pt)
    return np.array([(p <= A9).sum(), (p <= .05 / 3).sum()])

rows = []
for T, m in ((8, 38), (30, 10)):
    for sc in ("sd=0,q=.2", "sd=.06,q=.2", "sd=.08,q=.2", "q=.06 homogeneous", "10% templates lose 50%", "25% templates lose 20%"):
        row = {"templates": T, "items": m, "scenario": sc}
        for lab, mu, N in (("size", -.05, 60_000), ("power", 0., 10_000)):
            acc = np.zeros(2)
            for _ in range(N // 5000):
                b = 5000
                if sc.startswith("sd"):
                    g, l_ = sim_clusters(rng, b, T, m, .2, mu, float(sc[3:].split(",")[0]))
                else:
                    if sc.startswith("q"):
                        pl = np.full((b, H, T), (.06 - mu) / 2); pg = np.full((b, H, T), (.06 + mu) / 2)
                    elif mu == 0:
                        g = None; break
                    else:
                        f, hit = (.1, .5) if sc.startswith("10") else (.25, .2)
                        pl = np.where(rng.random((b, H, T)) < f, hit, 0.) + .01; pg = np.full((b, H, T), f * hit + .01 - .05)
                    g = rng.binomial(m, pg); l_ = rng.binomial(m - g, pl / (1 - pg))
                acc += rej(g, l_, m)
            else:
                row[lab + "_a9"], row[lab + "_a3"] = acc / N
        rows.append(row)
save("3d_ni_max_rule", rows)

rows = []
N = 20_000
for G in (64, 96, 128):
    for tB, tR in ((.8, .8), (.8, .75), (.8, .7), (.8, .65)):
        gate = stats.binom.sf(21, 32, tR)
        c = corr_binom(rng, G, [tB, tR, tB, tR], .5, N)
        e = corr_binom(rng, G, [tB, tR], .5, N)
        pv = stats.binom.sf(np.concatenate([c, e], 1) - 1, G, .5)
        pr = np.stack([ret_p(rng, 300, .2, -.01, N) for _ in range(3)], 1)
        p = np.concatenate([pv, pr], 1)
        idx = [[0, 1, 6], [2, 3, 7], [4, 5, 8]]
        p[:, idx[1]] = 1                                    # Mistral inadmissible
        h9 = holm_reject(p)[:, idx[0]].all(1).mean()
        iut = holm_reject(np.stack([p[:, i].max(1) for i in idx], 1))[:, 0].mean()
        rows.append({"G": G, "th_B": tB, "th_R": tR, "gate_pass": gate, "power_target_holm9": h9, "power_target_iut3": iut,
                     "end_to_end_holm9": gate * h9, "end_to_end_iut3": gate * iut})
save("2d_end_to_end_mistral_out", rows)
