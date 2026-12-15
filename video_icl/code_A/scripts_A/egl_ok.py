"""exit 0 if every given render_check --child output holds the M0 frame (pixel sums 17989059 / 18617173)."""
import json
import sys

ok = True
for f in sys.argv[1:]:
    line = [x for x in open(f) if x.startswith("RESULT ")]
    r = json.loads(line[-1][7:]) if line else {}
    ok &= (r.get("top_sum"), r.get("wrist_sum")) == (17989059, 18617173)
sys.exit(0 if ok else 1)
