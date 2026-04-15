#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# CUDA MPS 启停辅助脚本
# ----------------------------------------------------------------------------
# 当 data_parallel.workers_per_gpu > 1 时，需要开启 MPS 才能让多进程的
# CUDA kernel 真正并发占用 SM，否则驱动会做 time-slice，吞吐收益有限。
#
# 默认使用 MPS 的内建路径 /tmp/nvidia-mps 与 /tmp/nvidia-log，
# 任何 shell 中启动的 CUDA 进程都能自动连上 daemon，无需设环境变量。
# 适用于独占节点场景（本项目默认假设）。
#
# 多租户场景（共享节点 / 多个 SLURM job 跑在同一台机器上）：
#   CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-$SLURM_JOB_ID \
#   CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log-$SLURM_JOB_ID \
#   bash scripts/start_mps.sh start
# 此时所有 CUDA 进程也必须 export 这两个相同的变量，否则连不上。
#
# 典型用法（独占节点）：
#   bash scripts/start_mps.sh start    # 只需一次，后续所有 eval 自动受益
#   python infer.py ...
#   ... 更多 eval ...
#   bash scripts/start_mps.sh stop     # 训练 / session 结束时清理
# ----------------------------------------------------------------------------

# 不加后缀：使用 MPS 的默认路径，让客户端无需任何 env var 即可连上。
# 若用户显式 export 过 CUDA_MPS_PIPE_DIRECTORY，则尊重用户设置。
export CUDA_MPS_PIPE_DIRECTORY="${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}"
export CUDA_MPS_LOG_DIRECTORY="${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-log}"

start_mps() {
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    # 若已有 daemon 在该 pipe 目录监听则跳过
    if echo get_server_list | nvidia-cuda-mps-control 2>/dev/null | grep -q '.'; then
        echo "[MPS] daemon already running at $CUDA_MPS_PIPE_DIRECTORY"
        return 0
    fi
    nvidia-cuda-mps-control -d
    # 等 daemon 完全起来
    for _ in 1 2 3 4 5; do
        sleep 0.3
        if echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
            echo "[MPS] started (pipe=$CUDA_MPS_PIPE_DIRECTORY)"
            return 0
        fi
    done
    echo "[MPS] WARNING: daemon process spawned but control pipe not responsive" >&2
    return 1
}

stop_mps() {
    if echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
        echo quit | nvidia-cuda-mps-control 2>/dev/null || true
        echo "[MPS] stopped"
    fi
    # 仅清理空目录，避免误删其它 daemon 仍在使用的 socket
    rmdir "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY" 2>/dev/null || true
}

status_mps() {
    echo "pipe: $CUDA_MPS_PIPE_DIRECTORY"
    echo "log:  $CUDA_MPS_LOG_DIRECTORY"
    echo "--- daemon ---"
    ps -ef | grep -E "[n]vidia-cuda-mps" || echo "(no daemon running)"
    echo "--- clients connected via MPS ---"
    echo get_device_client_list | nvidia-cuda-mps-control 2>&1
}

# 当脚本被直接执行（而非 source）时，根据参数分派
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    case "${1:-start}" in
        start)  start_mps ;;
        stop)   stop_mps ;;
        status) status_mps ;;
        *)
            echo "Usage: $0 {start|stop|status}" >&2
            exit 1
            ;;
    esac
fi
