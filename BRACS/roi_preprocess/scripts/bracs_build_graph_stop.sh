#!/usr/bin/env bash
# 停止所有正在跑的 build_graph_tiles 分片（按命令行匹配，不误杀其它 python）
set -euo pipefail
for h in 32_lulab 33_lulab 34_lulab; do
  echo "[stop] $h"
  ssh -o BatchMode=yes "$h" "pkill -f 'roi_preprocess\.cli build_graph_tiles' 2>/dev/null || true; pgrep -af 'roi_preprocess\.cli build_graph_tiles' 2>/dev/null || echo '(none)'"
done
echo "[stop] done"
