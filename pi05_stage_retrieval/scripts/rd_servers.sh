#!/bin/bash
# Start / stop the retriever services (psr.rd_server, RD environment): one per evaluation GPU, port 8100 + GPU,
# 127.0.0.1 only; startup metadata in logs/rd/server_<g>.json, log logs/rd/server_<g>.log, pid logs/rd/server_<g>.pid.
# usage: rd_servers.sh start "0 1 2 3 4 5 7" | stop | status
PSR=/high_perf_store3/users/fuhu/zero-wam/pi05_stage_retrieval
mkdir -p $PSR/logs/rd
case $1 in
  start)
    for g in $2; do
      p=$PSR/logs/rd/server_$g.pid
      if [ -f $p ] && kill -0 $(cat $p) 2>/dev/null; then echo "GPU $g: running (pid $(cat $p))"; continue; fi
      ( source $PSR/env_rd.sh; cd $PSR/code
        echo "$(date -u '+%F %T') $(hostname) start rd_server GPU $g port $((8100 + g)), code $(git -C $PSR/code describe --tags --always --dirty)" >> $PSR/logs/rd/server_$g.log
        OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$g setsid nohup python -m psr.rd_server --port $((8100 + g)) \
          --log $PSR/logs/rd/server_$g.json >> $PSR/logs/rd/server_$g.log 2>&1 < /dev/null &
        echo $! > $p )
      echo "GPU $g: started pid $(cat $p)"
    done
    for g in $2; do
      for i in $(seq 1 120); do grep -q "serving on" $PSR/logs/rd/server_$g.log && break; sleep 2; done
      grep -q "serving on" $PSR/logs/rd/server_$g.log && echo "GPU $g: serving on port $((8100 + g))" || echo "GPU $g: NOT ready"
    done ;;
  stop)
    for p in $PSR/logs/rd/server_*.pid; do [ -f $p ] || continue; kill $(cat $p) 2>/dev/null && echo "stopped $(cat $p)"; rm -f $p; done ;;
  status)
    for p in $PSR/logs/rd/server_*.pid; do [ -f $p ] || continue; kill -0 $(cat $p) 2>/dev/null && echo "$p running $(cat $p)" || echo "$p dead"; done ;;
esac
