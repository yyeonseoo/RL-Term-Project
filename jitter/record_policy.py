"""코스를 돌면서 정책 출력(관절 명령)을 기록하는 정책 래퍼.

run_course.py --policy ../jitter/record_policy.py:make_policy 로 사용 (mission 폴더에서).
환경변수
  CKPT    정책 체크포인트 (.pt)
  ACTLOG  저장할 파일 (.npz). 실행이 끝나면 저장됨
기록 내용 (스텝마다, 50 Hz)
  act  (T, N, 23)  정책 출력 a_t
  cmd  (T, N, 3)   드라이버 속도 명령 (vx, vy, wz). 0이면 정지/완주 후
  qvel (T, N, 23)  관절 속도 (obs 34~56)
"""

import atexit
import os

import numpy as np
import torch

from k1_course.policy import load_checkpoint_policy


def make_policy(env, device):
  base = load_checkpoint_policy(env, os.environ["CKPT"], device)
  out = os.environ.get("ACTLOG", "actions.npz")
  act, cmd, qvel = [], [], []

  def policy(obs):
    a = base(obs)
    o = obs["actor"]
    act.append(a.detach().float().cpu().numpy().astype(np.float32))
    cmd.append(o[:, 6:9].detach().float().cpu().numpy().astype(np.float32))
    qvel.append(o[:, 34:57].detach().float().cpu().numpy().astype(np.float16))
    return a

  def save():
    if act:
      np.savez_compressed(out, act=np.stack(act), cmd=np.stack(cmd), qvel=np.stack(qvel),
                          ckpt=os.environ["CKPT"])
      print(f"[jitter] saved {len(act)} steps -> {out}", flush=True)

  atexit.register(save)
  return policy
