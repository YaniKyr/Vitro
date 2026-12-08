#!/usr/bin/env bash
# mps_split.sh - divide one GPU evenly into N shares (MPS protocol 2).
#
# Protocol 2 has no namespaces and no SM partitions. The limits belong to each
# client, through two variables in the client's environment:
#   CUDA_MPS_ACTIVE_THREAD_PERCENTAGE   share of the SMs the client may use
#   CUDA_MPS_PINNED_DEVICE_MEM_LIMIT    GPU memory the client may allocate (0=400M)
# This script works out the share of 1/N of the GPU (SM percentage = 100 / N,
# rounded down; the same memory limit for every share), sets it as the daemon's
# default, which a client that sets nothing itself gets, and prints the docker
# options that give a container exactly that share.
#
#   sudo ./mps_split.sh N [memory per share, e.g. 400M or 2G]
#   GPU=0 DEV=0    GPU index (selects the daemon), device ordinal as the daemon sees it
#
# Without a memory size the GPU's currently free memory is divided by N, less
# 16 MiB each.
#
# What differs from MPS namespaces (protocol 3):
#   - The percentage caps how many SMs a client uses; it does not reserve SMs.
#     The SMs of different clients are not disjoint, and the shares are not
#     isolated from each other the way SM partitions are.
#   - A limit applies to each client PROCESS, not to a container as a whole.
#   - A client can set its own variables and so override the default. The
#     container's environment is trusted: whoever starts it sets the limits.
#   - Daemon defaults reach only the NEXT MPS server. A server that is already
#     running (it exits after its last client) keeps the limits it started with.
set -euo pipefail

N=${1:?usage: mps_split.sh N [memory per share]}
MEM=${2:-}
GPU=${GPU:-0}
DEV=${DEV:-0}   # the unit starts the daemon with CUDA_VISIBLE_DEVICES=<GPU>, so its device is 0
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/var/run/nvidia-mps/gpu$GPU}
export CUDA_MPS_PROTOCOL_VERSION=2
ctl() { echo "$*" | nvidia-cuda-mps-control; }

[[ $N =~ ^[0-9]+$ ]] && [ "$N" -ge 1 ] || { echo "ERROR: N must be a positive whole number"; exit 1; }
[ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] \
  || { echo "ERROR: no MPS control socket in $CUDA_MPS_PIPE_DIRECTORY: the daemon is not running" \
            "(setup_nvidia_node.sh starts it; see mps_version.sh)"; exit 1; }
out=$(ctl get_default_active_thread_percentage 2>&1) \
  || { echo "ERROR: the MPS daemon in $CUDA_MPS_PIPE_DIRECTORY does not answer (run as root?): $out"; exit 1; }
PCT=$((100 / N))
[ "$PCT" -ge 1 ] || { echo "ERROR: a GPU cannot be divided into $N shares"; exit 1; }
if [ -z "$MEM" ]; then
  free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
  MEM="$((free / N - 16))M"
fi
[[ $MEM =~ ^[1-9][0-9]*[MG]$ ]] \
  || { echo "ERROR: invalid memory limit '$MEM': a whole number plus M or G (is the GPU nearly full?)"; exit 1; }

if [ -n "$(ctl get_server_list 2>/dev/null | tr -d '[:space:]')" ]; then
  echo "WARN: an MPS server is running on GPU $GPU; the new defaults apply from the next one" \
       "(after its last client has exited)"
fi
ctl set_default_active_thread_percentage "$PCT" >/dev/null
ctl set_default_device_pinned_mem_limit "$DEV" "$MEM" >/dev/null

# Read the defaults back: a daemon that rejected a command must not pass as configured.
got_pct=$(ctl get_default_active_thread_percentage | tr -d '[:space:]')
got_mem=$(ctl get_default_device_pinned_mem_limit "$DEV" | tr -d '\n')
awk -v a="$got_pct" -v b="$PCT" 'BEGIN { exit !(a != "" && a + 0 == b + 0) }' \
  || { echo "ERROR: the daemon reports active thread percentage '$got_pct', expected $PCT"; exit 1; }

echo "GPU $GPU: $N shares of $PCT% of the SMs and $MEM each, $((100 - PCT * N))% of the SMs unassigned (MPS protocol 2)"
echo "daemon defaults: active thread percentage $got_pct, pinned memory limit ${got_mem:-?}"
echo "container options for one share:"
echo "  -v $CUDA_MPS_PIPE_DIRECTORY:/run/nvidia-mps -e CUDA_MPS_PIPE_DIRECTORY=/run/nvidia-mps" \
     "-e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$PCT -e CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=$DEV=$MEM" \
     "-e VITRO_MEM_CAP=$MEM"
