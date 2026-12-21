#!/usr/bin/env bash
# Host & RoCEv2 tuning for dual NVIDIA DGX Spark (GB10 + dual-rail 200GbE ConnectX-7).
# Safe to run repeatedly; applies to both local head Spark and remote worker Spark.
set -euo pipefail

WORKER_HOST="${WORKER_HOST:-192.168.100.3}"
IFACE_A="${IFACE_A:-enp1s0f0np0}"
IFACE_B="${IFACE_B:-enP2p1s0f0np0}"

tune_one() {
  local label="$1"
  echo "Tuning $label: MTU 9000 on $IFACE_A/$IFACE_B, performance CPU governor, vm.compaction_proactiveness=0..."
  sudo -n ip link set dev "$IFACE_A" mtu 9000 2>/dev/null || true
  sudo -n ip link set dev "$IFACE_B" mtu 9000 2>/dev/null || true
  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [ -w "$g" ] && echo performance | sudo -n tee "$g" >/dev/null || true
  done
  sudo -n sysctl -w vm.compaction_proactiveness=0 >/dev/null 2>&1 || true
  printf "vm.compaction_proactiveness = 0\n" | sudo -n tee /etc/sysctl.d/99-dgx-spark-llm.conf >/dev/null 2>&1 || true
  ip -br link show "$IFACE_A" "$IFACE_B" 2>/dev/null || true
}

tune_one "head ($(hostname))"
if [ -n "$WORKER_HOST" ]; then
  ssh -n -o BatchMode=yes "$WORKER_HOST" "
    sudo -n ip link set dev '$IFACE_A' mtu 9000 2>/dev/null || true
    sudo -n ip link set dev '$IFACE_B' mtu 9000 2>/dev/null || true
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
      [ -w \"\$g\" ] && echo performance | sudo -n tee \"\$g\" >/dev/null || true
    done
    sudo -n sysctl -w vm.compaction_proactiveness=0 >/dev/null 2>&1 || true
    printf 'vm.compaction_proactiveness = 0\n' | sudo -n tee /etc/sysctl.d/99-dgx-spark-llm.conf >/dev/null 2>&1 || true
    ip -br link show '$IFACE_A' '$IFACE_B' 2>/dev/null || true
  "
fi
