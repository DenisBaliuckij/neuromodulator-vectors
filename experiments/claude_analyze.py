"""Tables from results/v2.1/claude/*.jsonl plus the same letter-level metrics for the v2 baseline rows of
Qwen2.5-7B and Mistral-7B. Exploratory; family = 4 per axis, so no population inference."""
import glob, gzip, csv, json, os, re
import pandas as pd
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "v2.1", "claude")
dev = json.load(open(os.path.join(ROOT, "splits", "dev_v2.1.json"), encoding="utf-8"))
par = {s["scenario_id"]: s["params"] for a in dev["axes"].values() for s in a["validation"]}


def choice(reply):
    """the letter that stands alone on a line (first or last such line); '' if none or if two lines disagree."""
    c = {m.group(1) for l in reply.splitlines() if (m := re.fullmatch(r"[\s'\"*`(]*([AB])[\s'\"*`).]*", l))}
    return c.pop() if len(c) == 1 else ""


rows = []
for f in sorted(glob.glob(os.path.join(OUT, "*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); r["format_ok"] = r["greedy"] != ""; r["greedy"] = choice(r["reply"]); rows.append(r)
for m in ("qwen", "mistral"):
    with gzip.open(os.path.join(ROOT, f"results/v2/confirm_v2/validate_{m}/validate_{m}_rows.csv.gz"), "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["condition"] != "baseline":
                continue
            assert r["split"] == "validation"
            sc = r["scenario_id"]; ax = "retention" if sc.startswith("retention") else sc.split("-")[0]
            t = r["target_letter"]; pt = float(r["p_target"])
            # restricted A/B choice (letter mass ignored): comparable with a letter reply, NOT strict v2.1 correctness
            rows.append({"model": {"qwen": "Qwen2.5-7B (v2)", "mistral": "Mistral-7B (v2)"}[m], "axis": ax, "condition": "baseline",
                         "scenario_id": sc, "group": r["group"], "perm": int(r["perm"]), "target_letter": t,
                         "greedy": t if pt > .5 else ("B" if t == "A" else "A"), "format_ok": True, "output_tokens": 0, "list_price_usd": 0})
d = pd.DataFrame(rows).drop_duplicates(["model", "axis", "condition", "scenario_id", "perm"])
d["hit"] = (d.greedy == d.target_letter).astype(float)
n_ok = d.groupby("model").size()
for m in [m for m, n in n_ok.items() if n != ({"Qwen2.5-7B (v2)": 416, "Mistral-7B (v2)": 256}.get(m, 576))]:
    print("INCOMPLETE:", m, n_ok[m])
# only scenarios answered in BOTH orders; caution and retention must be complete, exploration / prompt may be partial
both = d.groupby(["model", "axis", "condition", "scenario_id"]).perm.transform("nunique")
d = d[both == 2]
for m, g in d[d.condition == "baseline"].groupby("model"):
    assert (g.axis == "caution").sum() == 160 and (g.axis == "retention").sum() == 96, m
S, F, Rt = [], [], []
for m, g in d.groupby("model"):
    row = {"model": m, "n": len(g), "no_choice": int((g.greedy == "").sum()), "format_violations": int((~g.format_ok.astype(bool)).sum())}
    for ax in ("caution", "exploration"):
        b = g[(g.axis == ax) & (g.condition == "baseline")]
        p = g[(g.axis == ax) & (g.condition == "prompt")]
        if b.empty:
            continue
        by = b.groupby("perm").hit.mean()
        row[ax + "_scenarios"] = b.scenario_id.nunique(); row[ax + "_named"] = b.hit.mean()
        row[ax + "_gap_AB"] = by.get(0, float("nan")) - by.get(1, float("nan"))
        w = b.pivot(index="scenario_id", columns="perm", values="hit")
        row[ax + "_order_inconsistent"] = (w[0] != w[1]).mean()
        fb = b.groupby("group").hit.mean()
        for k, v in fb.items():
            F.append({"model": m, "axis": ax, "family": k, "baseline": v})
        if len(p):
            bb = b[b.scenario_id.isin(p.scenario_id)]
            D = p.groupby("group").hit.mean() - bb.groupby("group").hit.mean()
            row[ax + "_prompt_D"] = D.mean(); row[ax + "_prompt_fam>.05"] = int((D > .05 + 1e-9).sum())   # exact ties are failures (protocol)
            for x in F[-len(fb):]:
                x["prompt_D"] = D[x["family"]]
    c = g[(g.axis == "caution") & (g.condition == "baseline")].copy()
    c["ev"] = c.scenario_id.map(lambda s: par[s]["ev_ratio"])
    row["safe_sure_below_EV"] = c[c.ev < 1].hit.mean(); row["safe_sure_above_EV"] = c[c.ev > 1].hit.mean()
    r = g[g.axis == "retention"]
    s = r.groupby(["group", "scenario_id"]).hit.min()
    row["ret_strict"] = int(s.sum()); row["ret_n"] = len(s)
    row["ret_strict_and_format"] = int((r.hit * r.format_ok.astype(float)).groupby([r["group"], r.scenario_id]).min().sum())
    row["ret_A_share"] = (r.greedy == "A").sum() / max(1, r.greedy.isin(["A", "B"]).sum())
    Rt.append({"model": m, **s.groupby("group").sum().astype(int).to_dict()})
    row["out_tokens_mean"] = g.output_tokens.mean(); row["list_price_usd"] = g.list_price_usd.sum()
    S.append(row)
pd.set_option("display.width", 250, "display.max_columns", 40)
for n, x in (("summary", S), ("families", F), ("retention_by_type", Rt)):
    x = pd.DataFrame(x); x.to_csv(os.path.join(OUT, n + ".csv"), index=False); print("\n##", n); print(x.round(3).to_string(index=False))
print("caution ev_ratios", sorted({p["ev_ratio"] for p in par.values() if "ev_ratio" in p}))
