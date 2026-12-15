#!/usr/bin/env bash
# 코스 완주 측정: 최종 정책 + 최종 드라이버로 화면 없이 코스를 여러 판 돌려 완주율과 랩타임을 낸다.
# 시연(화면)과 같은 조건: 시작 위치 오차 0, 넘어지면 1초 뒤 자동으로 다시 세움.
# 실행 (저장소 루트에서):  bash course/evaluate.sh [판 수, 기본 48] [묶음 수, 기본 3]
# 결과: results/course/run_<i>.csv (판별 기록), run_<i>.txt (요약: 완주 수, 랩타임, 구간별 시간)
set -eo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS=${1:-48}; BATCHES=${2:-3}
O="$R/results/course"; mkdir -p "$O"
source "$R/activate.sh"
for i in $(seq 1 "$BATCHES"); do
  echo "===== batch $i / $BATCHES ($RUNS runs) ====="
  python scripts/run_course.py --checkpoint-file "$R/models/final_ar0.5.pt" --driver "$R/course/driver.py:make_driver" \
    --no-viewer --runs "$RUNS" --fall respawn --spawn-noise 0 --quiet --csv "$O/run_$i.csv" 2>&1 | tee "$O/run_$i.txt" | tail -n 8
done
