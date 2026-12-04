"""Offline test of api_probe.py stall mode (D-078): exactly 3 requests, non-random, no restricted data read, aggregates only."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PROBE_MODE"] = "stall"; os.environ["PROBE_MAX_REQUESTS"] = "20"
import types; sys.modules.setdefault("hvac", types.ModuleType("hvac"))   # Vault client not needed offline
import api_probe as ap

tmp = tempfile.mkdtemp(); ap.LOG_DIR = tmp; ap.REQ_LOG = os.path.join(tmp, "req.jsonl"); ap.time.sleep = lambda s: None
bodies = []
class R:
    status_code = 200
    def __init__(self, n): self.n = n
    def json(self): return {"data": {"videos": [{"id": 1, "create_time": 1758500000 + 3600 * i} for i in range(self.n)], "has_more": self.n > 0}}
def post(url, json=None, **kw):
    bodies.append(json); return R(5 if json["start_date"] == "20260922" else 0)
ap.requests.post = post; ap.get_token = lambda: "t"
ap.load_ids = lambda *a, **k: (_ for _ in ()).throw(AssertionError("restricted data read"))
ap.main()
res = ap.results["tests"]["stall_non_random"]; rep = open(os.path.join(tmp, f"api_probe_{ap.RUN_ID}.md")).read()
C = [("exactly 3 requests", ap.used == 3 == len(bodies)),
     ("no is_random in any body (non-random query)", all("is_random" not in b for b in bodies)),
     ("days 22, 23, 29 Sep, GB only", [b["start_date"] for b in bodies] == ["20260922", "20260923", "20260929"]
      and all(b["query"]["and"][0]["field_values"] == ["GB"] for b in bodies)),
     ("aggregates: 22 Sep 5 videos, 23 Sep 0", res["20260922"]["videos_page1"] == 5 and res["20260923"]["videos_page1"] == 0),
     ("report has no video IDs (only counts)", '"id"' not in rep)]
for n, p in C: print(("PASS " if p else "FAIL ") + n)
ok = all(p for _, p in C); print(f"{sum(p for _, p in C)}/{len(C)} " + ("ALL PASS" if ok else "SOME FAILED")); sys.exit(0 if ok else 1)
