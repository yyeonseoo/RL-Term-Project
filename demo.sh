#!/usr/bin/env bash
# 시연: 최종 정책 + 최종 드라이버로 코스 한 바퀴를 MuJoCo 화면에서 실시간으로 달린다.
#   ./demo.sh                 화면(viewer)으로 시연
#   ./demo.sh --no-viewer     화면 없이 1판 돌려 설치 확인 (결과 표 출력)
# 넘어지면 1초 뒤 자동으로 다시 세운다(--auto-respawn 1). 화면 키: R 다시 세우기, Enter 새 판, Space 일시정지.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/activate.sh"        # .venv 활성화 + mission/ 으로 이동
export MYDRV_VERSION=v5           # 최종 드라이버 (course/driver.py)
POLICY="$ROOT/models/final_ar0.5.pt"  # 최종 정책: 행동 변화 벌점 0.5로 처음부터 5300번 학습
if [ "${1:-}" = "--no-viewer" ]; then
  shift
  python scripts/run_course.py --checkpoint-file "$POLICY" --driver "$ROOT/course/driver.py:make_driver" \
    --no-viewer --runs 1 --fall respawn --spawn-noise 0 --csv "$ROOT/demo_runs.csv" "$@"
else
  python scripts/run_course.py --checkpoint-file "$POLICY" --driver "$ROOT/course/driver.py:make_driver" \
    --auto-respawn 1 --csv "$ROOT/demo_runs.csv" "$@"
fi
