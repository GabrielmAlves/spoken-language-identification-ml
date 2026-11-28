#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
	echo "uso: $0 <pasta_modelo> <arquivo.wav> [processos=5] [repetições=200]" >&2
	exit 2
fi

MODEL_DIR=$1
WAV=$2
PROCESSES=${3:-5}
RUNS=${4:-200}
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH="$HERE/build/lid_bench"
OUT="$HERE/../reports/benchmark"
mkdir -p "$OUT"
CSV="$OUT/benchmark.csv"
LOG="$OUT/benchmark.txt"
rm -f "$CSV"

{
	echo "data: $(date -Iseconds)"
	echo "SO: $(uname -srm) | $(grep PRETTY_NAME /etc/os-release | cut -d= -f2 | tr -d '\"')"
	echo "commit: $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo '?')"
	echo
	for THREADS in 1 0; do
		for i in $(seq 1 "$PROCESSES"); do
			echo "=== threads=$THREADS processo $i/$PROCESSES"
			"$BENCH" "$MODEL_DIR" "$WAV" --runs "$RUNS" --threads "$THREADS" --csv "$CSV"
			echo
		done
	done
} | tee "$LOG"

echo "resultados em $CSV e $LOG"
