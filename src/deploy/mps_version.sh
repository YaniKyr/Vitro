#!/usr/bin/env bash
# mps_version.sh - which MPS does this node have, and are its daemons answering?
#
# This deployment uses MPS protocol 2, the one every driver offers, including
# those older than 620 (e.g. 535.x). Protocol 2 has no namespaces and no SM
# partitions: limits are set per client through its environment
# (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE, CUDA_MPS_PINNED_DEVICE_MEM_LIMIT).
#
#   ./mps_version.sh [pipe dir ...]     report; default: every /var/run/nvidia-mps/gpu*
#   exit status: 0  every daemon found answers protocol 2
#                1  a daemon directory exists but its daemon does not answer
#                2  no MPS control binary or no driver
#
# Can also be sourced for the functions (it then prints nothing):
#   mps_driver_version     e.g. 535.274.02
#   mps_daemon_protocol D  2, or none: whether the daemon of pipe directory D answers

MPS_PROTOCOL_VERSION=2
MPS_CTL=${MPS_CTL:-nvidia-cuda-mps-control}

mps_driver_version() {
  nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1
}

mps_daemon_protocol() {
  local dir=$1
  [ -S "$dir/control" ] || { echo none; return; }
  if echo get_default_active_thread_percentage |
     CUDA_MPS_PIPE_DIRECTORY="$dir" CUDA_MPS_PROTOCOL_VERSION=$MPS_PROTOCOL_VERSION \
       timeout 10 "$MPS_CTL" >/dev/null 2>&1; then
    echo 2
  else
    echo none
  fi
}

# Sourced: stop here.
if [ "${BASH_SOURCE[0]}" != "$0" ]; then return 0; fi

command -v "$MPS_CTL" >/dev/null || { echo "MPS control binary not found"; exit 2; }
driver=$(mps_driver_version)
[ -n "$driver" ] || { echo "no NVIDIA driver (nvidia-smi failed)"; exit 2; }
echo "driver          $driver"
echo "control binary  $("$MPS_CTL" -v 2>/dev/null | sed -n 's/.*Binary version: *//p' | head -n1)"
echo "protocol        2 (limits per client; no namespaces)"
status=0
dirs=("$@")
[ ${#dirs[@]} -gt 0 ] || dirs=(/var/run/nvidia-mps/gpu*)
for d in "${dirs[@]}"; do
  [ -d "$d" ] || continue
  p=$(mps_daemon_protocol "$d")
  echo "daemon $d  protocol $p"
  [ "$p" = 2 ] || status=1
done
exit $status
