#!/bin/bash
# M0 (GOAL.md section 8): every file of the three checkpoints has the size and sha256 its MANIFEST line names, and no
# checkpoint holds a file that its MANIFEST does not list. Read only (checkpoints/ is the user's).
# Writes logs/m0/manifest_<run>.txt (one line per file: OK|BAD path size sha256) and logs/m0/manifest_check.json.
# Start: setsid nohup bash $CO/scripts/m0_manifest_check.sh >> $CO/logs/m0/manifest_check.log 2>&1 < /dev/null &
CO=/high_perf_store3/users/fuhu/zero-wam/cf_official
L=$CO/logs/m0
mkdir -p $L
echo "$(date -u '+%F %T') $(hostname) manifest check start"
check_run() {
  local run=$1 m=$CO/checkpoints/MANIFEST_ContextFlow_$1.txt out=$L/manifest_$1.txt
  : > $out
  grep -v '^#' $m | while IFS=$'\t' read -r rel size sha; do
    f=$CO/checkpoints/$rel
    if [ ! -f "$f" ]; then echo "BAD missing $rel" >> $out; continue; fi
    s=$(stat -c %s "$f"); h=$(sha256sum "$f" | cut -d' ' -f1)
    if [ "$s" = "$size" ] && [ "$h" = "$sha" ]; then echo "OK $rel $s $h" >> $out; else echo "BAD $rel $s $h (manifest $size $sha)" >> $out; fi
  done
  # files on disk that the manifest does not list
  (cd $CO/checkpoints && find ContextFlow/ContextFlow_$run -type f | sort) > $L/files_$run.txt
  grep -v '^#' $m | cut -f1 | sort > $L/listed_$run.txt
  comm -23 $L/files_$run.txt $L/listed_$run.txt | sed 's/^/BAD unlisted /' >> $out
}
for r in run1 run2 run3; do check_run $r & done
wait
python3 - <<'EOF'
import json, socket, time
CO = "/high_perf_store3/users/fuhu/zero-wam/cf_official"
res = {"host": socket.gethostname(), "time_utc": time.strftime("%F %T", time.gmtime()), "runs": {}}
import hashlib
for r in ("run1", "run2", "run3"):
    lines = open(f"{CO}/logs/m0/manifest_{r}.txt").read().split("\n")
    lines = [x for x in lines if x]
    man = open(f"{CO}/checkpoints/MANIFEST_ContextFlow_{r}.txt", "rb").read()
    res["runs"][r] = {"files_ok": sum(x.startswith("OK ") for x in lines), "bad": [x for x in lines if not x.startswith("OK ")],
                      "manifest_sha256": hashlib.sha256(man).hexdigest(),
                      "manifest_files": sum(1 for x in man.decode().split("\n") if x and not x.startswith("#"))}
res["all_ok"] = all(not v["bad"] and v["files_ok"] == v["manifest_files"] for v in res["runs"].values())
json.dump(res, open(f"{CO}/logs/m0/manifest_check.json", "w"), indent=1)
print(json.dumps(res, indent=1))
EOF
echo "$(date -u '+%F %T') manifest check done"
