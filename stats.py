"""Print the numbers the test is judged on: python stats.py"""
import json
import os
from collections import Counter
from pathlib import Path

log = Path(os.environ.get("VC_DATA", Path.home() / ".local/share/paper-to-product")) / "events.jsonl"
ev = [json.loads(line) for line in log.open()] if log.exists() else []
n = Counter(e["event"] for e in ev)
checks = [e for e in ev if e["event"] == "check"]
own = [e for e in checks if e["source"] != "sample"]
print(f"page views        {n['view']}\nchecks            {len(checks)} ({len(own)} with people's own audio)")
print(f"verdicts          {dict(Counter(e['verdict'] for e in own))}")
print(f"useful yes / no   {n['useful']} / {n['not_useful']}\nshares            {n['share']}\nwant more tools   {n['want_more']}")
if checks:
    c = sorted(e["compute_s"] for e in checks)
    print(f"compute per check median {c[len(c) // 2]}s, worst {c[-1]}s (GPU cost: $0, runs on CPU)")
