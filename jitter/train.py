"""떨림 실험용 학습 스크립트: 과제 기본 학습(PPO, 5300번)을 처음부터 돌리되 떨림 관련 항만 바꾼다.

실행 (저장소 루트에서):
  AR=-0.5 RUN=ar0.5 python jitter/train.py                          # 행동 변화 벌점 0.5 (최종 정책)
  AR=-1.0 RUN=ar1.0 python jitter/train.py                          # 행동 변화 벌점 1.0
  AR_START=-0.1 AR=-1.0 RUN=ar_ramp python jitter/train.py          # 벌점을 0.1 -> 1.0 으로 점점 키우기
  JAC=0.002 RUN=jacobian0.002 python jitter/train.py                # 비교: 논문의 행동 야코비안 벌점
결과(체크포인트, 로그): third_party/cyclo_mjlab_locomotion/logs/rsl_rl/k1_velocity_stairs/<날짜>_<RUN>/

환경변수
  AR        보상의 행동 변화 벌점 action_rate_l2 가중치 (기본 -0.1 = 과제 기본값)
  AR_START  주면 벌점을 점점 키운다: RAMP_FROM ~ RAMP_TO 번째 학습 사이에 AR_START -> AR 로 직선 변화
  RAMP_FROM, RAMP_TO  (기본 1500, 4000)
  JAC       행동 야코비안 벌점 가중치 (기본 0 = 안 씀). Xie et al. 2026 (arXiv 2602.18312)의 벌점 항:
            PPO 손실에 JAC * E_s[ ||d mu(s) / d s||_F^2 ]를 더한다 (mu = 정책 평균 행동, s = 정규화된 관측)
  ITERS     학습 횟수 (기본 5300)
  ENVS      병렬 환경 수 (기본 2048)
  RUN       로그 폴더 이름 끝에 붙는 이름
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO / "third_party/cyclo_mjlab_locomotion")   # 학습 프레임워크 폴더에서 실행

import mjlab.tasks  # noqa: F401
import source.tasks  # noqa: F401

import cyclo_mjlab_locomotion  # noqa: F401
from cyclo_mjlab_locomotion.upstream import load_upstream_script

TASK = "Cyclo-Velocity-Loco-Stairs-K1-Rev1-v0"
AR = float(os.environ.get("AR", "-0.1"))
AR_START = os.environ.get("AR_START")
RAMP_FROM = int(os.environ.get("RAMP_FROM", "1500"))
RAMP_TO = int(os.environ.get("RAMP_TO", "4000"))
JAC = float(os.environ.get("JAC", "0"))
ITERS = os.environ.get("ITERS", "5300")
ENVS = os.environ.get("ENVS", "2048")
RUN = os.environ.get("RUN", f"ar{abs(AR)}")
STEPS_PER_ITER = 24  # rsl_rl num_steps_per_env

# 1) 보상의 행동 변화 벌점 가중치 (나머지 설정은 과제 기본 학습과 같음)
train = load_upstream_script("train")
_orig_load_env_cfg = train.load_env_cfg


def _patched_load_env_cfg(task_id, *args, **kwargs):
  cfg = _orig_load_env_cfg(task_id, *args, **kwargs)
  term = cfg.rewards["action_rate_l2"]
  term.weight = AR
  if AR_START is not None:
    # 가중치는 최종값 AR로 두고, 보상 값에 (현재 가중치 / AR) 배율을 곱한다.
    start, f0 = float(AR_START), term.func

    def ramped(env, *a, **k):
      it = env.common_step_counter / STEPS_PER_ITER
      u = min(max((it - RAMP_FROM) / max(RAMP_TO - RAMP_FROM, 1), 0.0), 1.0)
      return f0(env, *a, **k) * ((start + (AR - start) * u) / AR)

    term.func = ramped
  print(f"[jitter] action_rate_l2 {AR_START + ' -> ' if AR_START else ''}{AR}  jacobian={JAC}  run={RUN}",
        flush=True)
  return cfg


train.load_env_cfg = _patched_load_env_cfg


# 2) (선택) 행동 야코비안 벌점: PPO 업데이트의 매 미니배치에서 기울기에 더한다.
def install_jacobian_penalty(alg, lam):
  import torch

  actor = alg.actor
  holder = {}
  stats = {"sum": 0.0, "n": 0}
  orig_forward = actor.forward

  def forward(obs, *a, **k):
    if torch.is_grad_enabled() and actor.training:
      holder["obs"] = obs  # 지금 PPO 업데이트 중인 미니배치 관측
    return orig_forward(obs, *a, **k)

  actor.forward = forward
  real_step = alg.optimizer.step

  def step(*a, **k):
    obs = holder.pop("obs", None)
    if obs is not None:
      lat = actor.get_latent(obs).detach()[:1024].clone().requires_grad_(True)  # 정규화된 관측
      mu = actor.mlp(lat)
      jac_sq = 0.0
      for i in range(mu.shape[1]):  # 행동 23개 각각을 관측 80개로 미분해 제곱합 (자동미분, 정확한 값)
        g = torch.autograd.grad(mu[:, i].sum(), lat, create_graph=True)[0]
        jac_sq = jac_sq + (g ** 2).sum(-1)
      jac_sq = jac_sq.mean()
      (lam * jac_sq).backward()  # PPO 손실의 기울기에 더해짐
      torch.nn.utils.clip_grad_norm_(actor.parameters(), alg.max_grad_norm)
      stats["sum"] += float(jac_sq.detach())
      stats["n"] += 1
    return real_step(*a, **k)

  alg.optimizer.step = step
  return stats


if JAC != 0.0:
  from rsl_rl.algorithms.ppo import PPO

  _orig_update = PPO.update

  def _update_with_jac(self):
    if not hasattr(self, "_jac_stats"):
      self._jac_stats = install_jacobian_penalty(self, JAC)
    out = _orig_update(self)
    s = self._jac_stats
    out["jacobian_sq"] = s["sum"] / max(s["n"], 1)  # 학습 로그에 Loss/jacobian_sq 로 기록
    s["sum"], s["n"] = 0.0, 0
    return out

  PPO.update = _update_with_jac

# 3) 처음부터 ITERS번 학습
sys.argv = [
  sys.argv[0], TASK,
  "--env.scene.num-envs", ENVS,
  "--agent.max-iterations", ITERS,
  "--agent.run-name", RUN,
] + sys.argv[1:]

if __name__ == "__main__":
  train.main()
