"""Source lineage register (reviewer's 4th letter, 26.12.2026): candidates joined by ANY shared origin (author or
organisation, parent corpus or plot, generator, template or production process, derivation, joint selection) form ONE cluster.
No model, no test items. The count is an UPPER bound: a missing link means "none found", not "independent".

  python experiments/v21_lineage.py                                   # groups per test from docs/v2.1/inventory/
  python experiments/v21_lineage.py overlap ASDiv.xml mawps1.csv ...  # ASDiv questions also present in MAWPS, numbers masked
"""
from __future__ import annotations
import csv, os, re, sys

DIR = os.path.join(os.path.dirname(__file__), "..", "docs", "v2.1", "inventory")
VERDICTS = ("usable", "raw_only", "rejected")


def read(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def clusters(ids, links) -> list[set[str]]:
    """Connected components. Links of every status join: a suspected dependence is not independence."""
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate candidate id")
    root = {i: i for i in ids}

    def find(x):
        while root[x] != x:
            x = root[x]
        return x
    for ln in links:
        if ln["a"] not in root or ln["b"] not in root:
            raise ValueError(f"link to an unknown candidate: {ln['a']} - {ln['b']}")
        root[find(ln["a"])] = find(ln["b"])
    out: dict[str, set[str]] = {}
    for i in ids:
        out.setdefault(find(i), set()).add(i)
    return sorted(out.values(), key=sorted)


def groups_for(test: str, cands, links) -> dict:
    """Clusters are built over ALL candidates first (a link may run through one that serves another test). A cluster
    counts for the test only through a non-rejected member with known origin."""
    ids = [c["id"] for c in cands]
    if len(set(ids)) != len(ids):            # before the dict: it would keep only the last record of a repeated id
        raise ValueError(f"duplicate candidate id: {sorted({i for i in ids if ids.count(i) > 1})}")
    by = {c["id"]: c for c in cands}
    bad = [c["id"] for c in cands if c["verdict"] not in VERDICTS or c["origin_known"] not in ("yes", "no")]
    if bad:
        raise ValueError(f"verdict or origin_known missing: {bad}")
    mine = lambda i: test in by[i]["tests"].split(";")                              # noqa: E731
    ok = lambda i, v: mine(i) and by[i]["origin_known"] == "yes" and by[i]["verdict"] in v    # noqa: E731
    cl = clusters(by, links)
    return {"test": test, "candidates": sum(map(mine, by)),
            "groups": [sorted(filter(mine, c)) for c in cl if any(map(mine, c))],
            "upper_bound_groups": sum(any(ok(i, ("usable", "raw_only")) for i in c) for c in cl),
            "usable_as_is": sum(any(ok(i, ("usable",)) for i in c) for c in cl)}


def leaks(split_of: dict[str, str], links, ids) -> list[set[str]]:
    """Clusters whose members sit in more than one split (dev -> sealed leakage through a shared origin)."""
    return [c for c in clusters(ids, links) if len({split_of[i] for i in c if i in split_of}) > 1]


def mask(s: str) -> str:
    return re.sub(r"\W+", " ", re.sub(r"number\d+|\d+(\.\d+)?", "#", s.lower())).strip()


def overlap(asdiv: str, mawps: list[str]) -> tuple[int, int, int]:
    m = {mask(r["Question"]) for f in mawps for r in read(f)}
    with open(asdiv, encoding="utf-8") as f:
        q = re.findall(r"<Body>(.*?)</Body>.*?<Question>(.*?)</Question>", f.read(), re.S)
    return sum(mask(a + " " + b) in m for a, b in q), len(q), len(m)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["overlap"]:
        print("shared %d of %d ASDiv problems; %d distinct MAWPS questions" % overlap(sys.argv[2], sys.argv[3:]))
    else:
        cs, ls = read(os.path.join(DIR, "candidates.csv")), read(os.path.join(DIR, "links.csv"))
        for t in ("caution", "exploration", "retention"):
            print(groups_for(t, cs, ls))
