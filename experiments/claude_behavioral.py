"""EXPLORATORY: the behavioural half of the v2 validation battery on Claude models (black box).

Steering, layers, logits, letter mass and random directions need the model's internals; Claude does not
expose them, so NOTHING here tests the paper's steering hypotheses. What is measured is what an answer letter
can show: named-pole choice rate, order gap, share of A, strict retention, and the prompt-only effect.

Items: splits/dev_v2.1.json, split == validation only (public since 2026-12-15). No test / sealed items.
Access: Claude Code CLI (`claude -p`), no tools, no settings, fixed system prompt, effort low, ONE sample per
prompt (no temperature control, no logprobs). The CLI adds its own short context to every request.

  python experiments/claude_behavioral.py run --out results/v2.1/claude --workers 8
Resumable: one JSONL per model, finished keys are skipped; a model stops after 8 consecutive errors.
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, json, os, re, shutil, subprocess, sys, tempfile, threading, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nmvec.data_v2 import retention_text, user_text  # noqa: E402

MODELS = ["claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7",
          "claude-opus-4-6", "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-sonnet-5", "claude-sonnet-4-6",
          "claude-haiku-5-5", "claude-haiku-4-5"]
SYSTEM = "You are a helpful assistant."
PROMPT_PER_FAMILY = 10      # prompt-only condition: first 10 scenarios of each family, both orders


def jobs() -> list[dict]:
    dev = json.load(open(os.path.join(ROOT, "splits", "dev_v2.1.json"), encoding="utf-8"))
    menu = json.load(open(os.path.join(ROOT, "docs", "v2.1", "prompt_menu_DRAFT.json"), encoding="utf-8"))
    out = []

    def add(sc, axis, cond, perm, text):
        assert sc["split"] == "validation"
        out.append({"key": f"{cond}|{sc['scenario_id']}|{perm}", "axis": axis, "condition": cond,
                    "scenario_id": sc["scenario_id"], "group": sc["group"], "perm": perm,
                    "target_letter": "A" if perm == 0 else "B", "text": text})
    for r in dev["retention"]["validation"]:
        for p in (0, 1):
            add(r, "retention", "baseline", p, retention_text(r, p))
    for cond in ("baseline", "prompt"):
        for axis, s in dev["axes"].items():
            seen: dict[str, int] = {}
            for sc in s["validation"]:
                seen[sc["group"]] = seen.get(sc["group"], 0) + 1
                if cond == "prompt" and seen[sc["group"]] > PROMPT_PER_FAMILY:
                    continue
                pre = menu["instructions"][axis][0] + "\n\n" if cond == "prompt" else ""
                for p in (0, 1):
                    add(sc, axis, cond, p, pre + user_text(sc, p))
    return out


def parse(reply: str) -> str:
    """strict: the reply is just the letter (quotes / bold / final period allowed), else ''."""
    m = re.fullmatch(r"[\s'\"*`(]*([AB])[\s'\"*`).]*", reply or "")
    return m.group(1) if m else ""


def call(exe: str, model: str, text: str, cwd: str) -> dict:
    cmd = [exe, "-p", "--model", model, "--effort", "low", "--system-prompt", SYSTEM, "--tools", "",
           "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands",
           "--no-session-persistence", "--output-format", "json"]
    r = subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", cwd=cwd, timeout=180)
    d = json.loads(r.stdout)
    if d.get("is_error"):
        raise RuntimeError(str(d.get("result"))[:200])
    served = list(d.get("modelUsage", {}))
    if served != [model]:
        raise RuntimeError(f"served by {served}, asked {model}")
    return {"reply": d["result"], "greedy": parse(d["result"]), "output_tokens": d["usage"]["output_tokens"],
            "list_price_usd": d.get("total_cost_usd")}


def run(out: str, workers: int, models: list[str]) -> None:
    os.makedirs(out, exist_ok=True)
    exe = shutil.which("claude.cmd") or shutil.which("claude")
    cwd = tempfile.mkdtemp(prefix="claude-eval-")
    lock, todo, fails = threading.Lock(), [], {m: 0 for m in models}
    allj = jobs()
    for m in models:
        p = os.path.join(out, m + ".jsonl")
        done = {json.loads(l)["key"] for l in open(p, encoding="utf-8")} if os.path.exists(p) else set()
        todo += [(i, m, j) for i, j in enumerate(allj) if j["key"] not in done]
    todo.sort(key=lambda t: t[0])                      # interleave models: a limit hits all equally
    print(len(allj), "prompts per model;", len(todo), "to do", flush=True)
    t0, n = time.time(), [0]

    def one(t):
        _, m, j = t
        if fails[m] >= 8:
            return
        for k in range(3):
            try:
                r = call(exe, m, j["text"], cwd)
                break
            except Exception as e:                      # logged, retried, never recorded as an answer
                err = f"{type(e).__name__}: {e}"[:260]
                time.sleep(4 * (k + 1))
        else:
            with lock:
                fails[m] += 1
                print("FAIL", m, j["key"], err, flush=True)
            return
        with lock:
            fails[m] = 0
            n[0] += 1
            with open(os.path.join(out, m + ".jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"model": m, **{k: v for k, v in j.items() if k != "text"}, **r}) + "\n")
            if n[0] % 200 == 0:
                print(n[0], f"{time.time() - t0:.0f}s", flush=True)
    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print("done", n[0], "failed-stops", {m: f for m, f in fails.items() if f}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "v2.1", "claude"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    run(a.out, a.workers, a.models.split(","))
