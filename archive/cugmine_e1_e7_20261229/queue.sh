#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec 9>gpu0_e1_e7.lock
flock -n 9 || exit 3
echo "$$" > queue.pid
uuid="$1"
parent="$2"
birth="$3"
shift 3
log(){ echo "$(date -Is) $*"; }
parent_alive(){
    [[ -r /proc/$parent/stat ]] && [[ "$(awk '{print $22}' /proc/"$parent"/stat 2>/dev/null || true)" == "$birth" ]]
}
idle(){
    local apps free
    apps=$(nvidia-smi -i "$uuid" --query-compute-apps=process_name,used_memory --format=csv,noheader,nounits) || return 1
    free=$(nvidia-smi -i "$uuid" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    [[ "$free" =~ ^[0-9]+$ ]] && ((free>=21500)) || return 1
    awk -F, 'NF {if ($1 ~ /\/(ptyxis|nautilus|baobab|xdg-desktop-portal-gnome|awesun_desktop)$/ && $2+0<=512) next; busy=1} END {exit busy}' <<< "$apps"
}
export CUDA_VISIBLE_DEVICES="$uuid"
log "QUEUED GPU0 $uuid after $parent/$birth CUGmine E1 E2 E3 E4 E5 E6 E7 patience=10"
failures=0
for v in E{1..7};do
    [[ ! -s "runs/$v/final.json" ]] || continue
    log "WAIT $v"
    checks=0
    while ((checks<3)); do
        if ! parent_alive && idle;then checks=$((checks+1));else checks=0;fi
        if ((checks<3));then sleep 15;fi
    done
    log "START $v"
    if "$(python_for "$v")" -u experiment.py "$v" >> "logs/$v.log" 2>&1;then
        log "DONE $v"
    else
        log "FAILED $v see logs/$v.log"
        failures=$((failures+1))
    fi
done
log "FINISHED failures=$failures"
exit "$failures"
