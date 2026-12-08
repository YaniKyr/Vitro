#!/usr/bin/env bash
# setup_nvidia_node.sh - prepare an NVIDIA GPU node for MPS-based sharing.
# Installs the systemd unit and starts one MPS control daemon PER GPU, so each
# GPU is its own fault domain. Everything printed (including errors) is also
# appended to /var/log/nvidia-mps/setup.log.
# Without systemd as init (typically inside a container, or NO_SYSTEMD=1) there
# is no unit: the daemons are started directly, with the unit's environment, and
# a nvidia-smi setting the container may not change (persistence mode, compute
# mode) is a warning, not an error. A daemon started that way is stopped with
#   echo quit | CUDA_MPS_PIPE_DIRECTORY=/var/run/nvidia-mps/gpuN nvidia-cuda-mps-control
# and is not restarted by anything: run this script again after it stops.
# MPS protocol 2 is used (see mps_version.sh): it works with every driver, 535.x
# included, and sets limits per client (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE,
# CUDA_MPS_PINNED_DEVICE_MEM_LIMIT), not through namespaces. mps_split.sh
# divides a GPU into equal shares.
# Usage: sudo ./setup_nvidia_node.sh                     (all GPUs)
#        sudo ./setup_nvidia_node.sh 0 2                 (selected GPUs)
#        sudo VALIDATION_GPU=3 ./setup_nvidia_node.sh    (GPU 3 kept without MPS)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
MPS_ROOT=/var/run/nvidia-mps
LOG_ROOT=/var/log/nvidia-mps
LOG="$LOG_ROOT/setup.log"
UNIT=/etc/systemd/system/nvidia-mps@.service
SM_HELPER="$HERE/../tests/mps_sm_count.py"

[ "$(id -u)" -eq 0 ] || { echo "run as root (sudo)"; exit 1; }
mkdir -p "$LOG_ROOT"
exec > >(tee -a "$LOG") 2>&1
trap 'echo "ERROR: line $LINENO: \"$BASH_COMMAND\" exited with $?"' ERR
echo "===== $(date '+%F %T') setup_nvidia_node.sh $* ====="

command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi not found"; exit 1; }
command -v nvidia-cuda-mps-control >/dev/null || { echo "ERROR: MPS control binary not found"; exit 1; }

. "$HERE/mps_version.sh"
echo "driver $(mps_driver_version); MPS protocol $MPS_PROTOCOL_VERSION (limits per client, no namespaces)"
docker info 2>/dev/null | grep -qi nvidia || echo "WARN: NVIDIA container runtime not detected (install nvidia-container-toolkit)"

# systemd runs the daemons where it is the init system; elsewhere they are started directly.
if [ "${NO_SYSTEMD:-0}" != 1 ] && [ -d /run/systemd/system ] && command -v systemctl >/dev/null; then
  SYSTEMD=1
else
  SYSTEMD=0
  echo "systemd is not the init system (container?): starting the MPS daemons directly"
fi

# Run a nvidia-smi setting; without systemd (a container) it may lack the privilege.
soft() {
  if [ "$SYSTEMD" = 1 ]; then "$@"; return; fi
  "$@" || echo "WARN: '$*' failed (a container usually lacks the privilege); set it on the host"
}

# What nvidia-mps@.service does, for a node without systemd.
start_daemon() {
  local g=$1 dir="$MPS_ROOT/gpu$1" i
  if [ "$(mps_daemon_protocol "$dir")" = 2 ]; then echo "MPS daemon of GPU $g already running"; return 0; fi
  CUDA_VISIBLE_DEVICES=$g CUDA_MPS_PIPE_DIRECTORY=$dir CUDA_MPS_LOG_DIRECTORY="$LOG_ROOT/gpu$g" \
    CUDA_MPS_PROTOCOL_VERSION=$MPS_PROTOCOL_VERSION nvidia-cuda-mps-control -d
  for i in 1 2 3 4 5 6 7 8 9 10; do
    if [ "$(mps_daemon_protocol "$dir")" = 2 ]; then return 0; fi
    sleep 0.5
  done
  echo "ERROR: the MPS daemon of GPU $g did not start; $LOG_ROOT/gpu$g/control.log ends:"
  tail -n 20 "$LOG_ROOT/gpu$g/control.log" 2>/dev/null || true
  return 1
}

# Install (or refresh) the systemd template unit that runs the daemons.
if [ "$SYSTEMD" = 1 ] && ! cmp -s "$HERE/nvidia-mps@.service" "$UNIT"; then
  install -m 644 "$HERE/nvidia-mps@.service" "$UNIT"
  command -v restorecon >/dev/null && restorecon "$UNIT"
  systemctl daemon-reload
  echo "installed $UNIT"
fi

GPUS=("$@")
if [ ${#GPUS[@]} -eq 0 ]; then
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi

for g in "${GPUS[@]}"; do
  echo "== GPU $g =="
  nvidia-smi -i "$g" --format=csv,noheader \
    --query-gpu=name,memory.total,driver_version,pci.bus_id,uuid | sed 's/^/info: /'
  if [ "$g" = "${VALIDATION_GPU:-}" ]; then
    soft nvidia-smi -i "$g" -c DEFAULT         # validation GPU: no MPS, checker needs it
    echo "GPU $g reserved for image validation"; continue
  fi
  soft nvidia-smi -i "$g" -pm 1                # persistence mode
  soft nvidia-smi -i "$g" -c EXCLUSIVE_PROCESS # only the MPS server may own the GPU
  mkdir -p "$MPS_ROOT/gpu$g" "$LOG_ROOT/gpu$g"
  if [ "$SYSTEMD" = 1 ]; then
    if ! systemctl enable --now "nvidia-mps@$g.service"; then
      echo "ERROR: nvidia-mps@$g.service did not start"
      systemctl status "nvidia-mps@$g.service" --no-pager -n 20 || true
      exit 1
    fi
  else
    start_daemon "$g" || exit 1
  fi
done

# Verify each daemon and record what an MPS client sees (SM count per percentage).
for g in "${GPUS[@]}"; do
  [ "$g" = "${VALIDATION_GPU:-}" ] && continue
  export CUDA_MPS_PIPE_DIRECTORY="$MPS_ROOT/gpu$g"
  proto=$(mps_daemon_protocol "$CUDA_MPS_PIPE_DIRECTORY")
  if [ "$proto" != 2 ]; then
    echo "ERROR: GPU $g: MPS daemon not reachable"; exit 1
  fi
  echo "GPU $g: MPS daemon reachable, protocol $proto (pipe dir $CUDA_MPS_PIPE_DIRECTORY)"
  if command -v python3 >/dev/null && [ -f "$SM_HELPER" ]; then
    echo "GPU $g: SMs visible to an MPS client:"
    python3 "$SM_HELPER" 100 50 25 | sed 's/^/  /'
  else
    echo "WARN: GPU $g: SM count skipped (python3 or $SM_HELPER missing)"
  fi
done
echo "done; log: $LOG"
