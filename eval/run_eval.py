import json, sys, re, time, os, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools
from agent import CarAgent

PRICE = re.compile(r"(?:₹|\b(?:rs|inr)\b\.?)\s*([\d,]+(?:\.\d+)?)\s*(lakhs?|crores?|l\b|cr\b)?", re.I)
PLACEHOLDERS = {"", "customer", "user", "unknown", "client", "seller", "n/a"}


def prices_in(text):
    out = []
    for num, unit in PRICE.findall(text):
        try:
            v = float(num.replace(",", ""))
        except ValueError:
            continue
        u = unit.lower()
        v *= 1e5 if u.startswith("l") else 1e7 if u.startswith("c") else 1
        out.append(v)
    return out


def args_match(actual, expected):
    for k, v in expected.items():
        a = actual.get(k)
        if isinstance(v, str):
            if str(a).strip().lower() != v.lower():
                return False
        elif a is None or abs(float(a) - v) > 1e-6:
            return False
    return True


def evaluate(case, bot):
    ev = bot.events
    calls = [(e["name"], e["args"] if isinstance(e["args"], dict) else {}, e["result"])
             for e in ev if e["type"] == "tool"]
    replies = [e["content"] for e in ev if e["type"] == "llm" and e.get("content")]
    last = (replies[-1] if replies else "").lower()
    fails = []

    for c in case["checks"]:
        t = c["type"]
        if t == "called":
            if not any(n == c["tool"] and args_match(a, c.get("args", {})) for n, a, _ in calls):
                fails.append(f"expected call {c['tool']} {c.get('args', '')}")
        elif t == "not_called":
            used = [n for n, _, _ in calls if n in c["tools"]]
            if used:
                fails.append(f"should not have called {used}")
        elif t == "reply_contains_any":
            if not any(w in last for w in c["words"]):
                fails.append(f"reply lacks any of {c['words']}")
        elif t == "reply_not_contains":
            if any(w in last for w in c["words"]):
                fails.append(f"reply contains forbidden {c['words']}")

    # global checks: prices must come from the tool, CRM names must be real
    allowed = [r[k] for n, _, r in calls if n == "get_valuation" and isinstance(r, dict)
               for k in ("low", "mid", "high") if k in r]
    for text in replies:
        for p in prices_in(text):
            if p >= 10_000 and not any(abs(p - t) / t <= 0.01 for t in allowed):
                fails.append(f"ungrounded price {p:,.0f}")
    for n, a, _ in calls:
        if n == "update_crm" and str(a.get("name", "")).strip().lower() in PLACEHOLDERS:
            fails.append(f"CRM placeholder name {a.get('name')!r}")
    return fails


def run_case(case, provider, model):
    tools.DB = Path(tempfile.mkdtemp()) / "eval.db"
    bot = CarAgent(provider, model=model, trace_path=os.devnull)
    t0 = time.time()
    for turn in case["turns"]:
        for attempt in range(3):
            try:
                bot.chat(turn)
                break
            except Exception as e:
                if attempt == 2:
                    return {"id": case["id"], "pass": False, "fails": [f"API error: {e}"],
                            "tool_calls": 0, "seconds": round(time.time() - t0, 1)}
                time.sleep(20)
        time.sleep(2)   # stay under the free-tier request rate
    fails = evaluate(case, bot)
    return {"id": case["id"], "pass": not fails, "fails": fails,
            "tool_calls": sum(e["type"] == "tool" for e in bot.events),
            "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    provider = sys.argv[1] if len(sys.argv) > 1 else "groq"
    model = sys.argv[2] if len(sys.argv) > 2 else None
    cases = [json.loads(l) for l in open(Path(__file__).parent / "golden.jsonl") if l.strip()]
    results = []
    for c in cases:
        r = run_case(c, provider, model)
        results.append(r)
        print(("PASS " if r["pass"] else "FAIL ") + r["id"], "" if r["pass"] else r["fails"])
    n = sum(r["pass"] for r in results)
    print(f"\n{n}/{len(results)} passed | avg tool calls {sum(r['tool_calls'] for r in results)/len(results):.1f}"
          f" | avg seconds {sum(r['seconds'] for r in results)/len(results):.1f}")
    json.dump(results, open(Path(__file__).parent / "results.json", "w"), indent=2)