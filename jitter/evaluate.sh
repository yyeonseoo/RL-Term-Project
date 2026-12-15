#!/usr/bin/env bash
# 떨림 측정: 각 정책으로 최종 드라이버를 써서 코스 16판을 돌며 관절 명령/관절 속도를 기록하고 표로 만든다.
# 실행 (저장소 루트에서):  bash jitter/evaluate.sh            (models/ 안의 정책 전부)
#                          bash jitter/evaluate.sh final_ar0.5   (하나만)
# 결과: results/jitter/<정책>.npz, .csv(랩 기록), .txt, jitter_table.csv, jitter_psd.png
set -eo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
O="$R/results/jitter"; mkdir -p "$O"
NAMES=("$@"); [ ${#NAMES[@]} -gt 0 ] || NAMES=(original_ar0.1 final_ar0.5 ar1.0 ar_ramp jacobian0.002 jacobian0.01)
source "$R/activate.sh"
for k in "${NAMES[@]}"; do
  [ -f "$R/models/$k.pt" ] || { echo "skip $k (models/$k.pt 없음)"; continue; }
  echo "===== $k ====="
  CKPT="$R/models/$k.pt" ACTLOG="$O/$k.npz" python scripts/run_course.py \
    --policy "$R/jitter/record_policy.py:make_policy" --driver "$R/course/driver.py:make_driver" \
    --no-viewer --runs 16 --fall respawn --quiet --csv "$O/$k.csv" 2>&1 | tee "$O/$k.txt" | tail -n 6
done
cd "$R"
NPZ=(); for k in original_ar0.1 final_ar0.5 ar1.0 ar_ramp jacobian0.002 jacobian0.01; do [ -f "$O/$k.npz" ] && NPZ+=("$O/$k.npz"); done
python jitter/analyze.py "${NPZ[@]}"
