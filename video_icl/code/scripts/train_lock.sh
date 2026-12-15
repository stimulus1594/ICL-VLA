# Cross-machine training lock on the shared vePFS (sourced by pipeline.sh and remote_jobs.sh).
#
#   run_locked_training NAME LOCKFILE FINAL_DIR cmd...   train unless FINAL_DIR exists; wait if another machine holds
#                                                        a fresh lock; hold the lock (heartbeat) while training
# A lock whose heartbeat is older than 15 minutes is stale (crashed holder) and is taken over.

lock_fresh() {
  [ -f "$1" ] && [ $(( $(date +%s) - $(stat -c %Y "$1") )) -lt 900 ]
}

run_locked_training() {
  local name=$1 lock=$2 final=$3; shift 3
  while true; do
    if [ -d "$final" ]; then
      echo "[$(date '+%F %T')] $name: final checkpoint $final exists, skipping training"
      return 0
    fi
    if lock_fresh "$lock"; then
      echo "[$(date '+%F %T')] $name: held by $(cat "$lock" 2>/dev/null), waiting"
      sleep 300
      continue
    fi
    echo "$(hostname) $$ $(date '+%F %T')" > "$lock"
    ( while true; do touch "$lock"; sleep 60; done ) &
    local hb=$!
    echo "[$(date '+%F %T')] $name: training on $(hostname)"
    "$@"
    local rc=$?
    kill "$hb" 2>/dev/null
    rm -f "$lock"
    echo "[$(date '+%F %T')] $name: training exited with $rc"
    [ -d "$final" ] && return 0
    return "$rc"
  done
}
