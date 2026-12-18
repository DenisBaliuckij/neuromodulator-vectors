"""Numbers behind docs/v2.1/open_questions_answers_DRAFT.md (no model runs, no test items).

Q2: random-direction effect (seed - baseline = dBase - dRand_seedK) over the whole v2 validation grid, pole named.
Q3: stopping probabilities of the futility gate "< c of 32 validation families with D_R > delta".
Usage: python experiments/v21_questions.py
"""
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v2.1" / "questions"


def random_direction_tables(grid: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = grid[grid.pole == "named"].copy()
    for ro in ("cond", "uncond"):
        for k in range(5):
            g[f"r{k}_{ro}"] = g[f"dBase_{ro}"] - g[f"dRand_{ro}_seed{k}"]
    absrows, signed = [], []
    for (m, a), d in g.groupby(["model", "axis"]):
        for aa, dd in d.groupby(d.alpha.abs()):
            for ro in ("cond", "uncond"):
                r = np.abs(np.concatenate([dd[f"r{k}_{ro}"].values for k in range(5)]))
                real = np.abs(dd[f"dBase_{ro}"].values)
                absrows.append(dict(model=m, axis=a, readout=ro, abs_alpha=aa, n_rand=len(r),
                                    rand_med=np.median(r), rand_q95=np.quantile(r, .95),
                                    rand_frac_gt05=(r > .05).mean(), real_med=np.median(real),
                                    real_frac_gt05=(real > .05).mean()))
            R = np.stack([dd[f"r{k}_uncond"].values for k in range(5)], 1)
            real = dd["dBase_uncond"].values
            signed.append(dict(model=m, axis=a, abs_alpha=aa, signed_frac_rand_gt05=(R > .05).mean(),
                               signed_frac_real_gt05=(real > .05).mean(), sd_rand=R.std(ddof=1),
                               sd_bankmean5=R.mean(1).std(ddof=1),
                               frac_real_beats_all5=(real[:, None] > R).all(1).mean()))
    return pd.DataFrame(absrows), pd.DataFrame(signed)


def futility_table(n: int = 32, cuts=(20, 21, 22, 23), thetas=(.5, .6, .65, .7, .75, .8)) -> pd.DataFrame:
    cdf = lambda k, p: sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    return pd.DataFrame([dict(n_families=n, proceed_if_at_least=c, **{f"P_stop_theta{t}": cdf(c - 1, t) for t in thetas})
                         for c in cuts])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid = pd.read_csv(ROOT / "results" / "v2.1" / "recompute" / "grid_all_candidates.csv")
    a, s = random_direction_tables(grid)
    a.to_csv(OUT / "q2_random_direction_effects.csv", index=False, lineterminator="\n")
    s.to_csv(OUT / "q2_random_direction_effects_signed.csv", index=False, lineterminator="\n")
    futility_table().to_csv(OUT / "q3_futility_gate.csv", index=False, lineterminator="\n")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
