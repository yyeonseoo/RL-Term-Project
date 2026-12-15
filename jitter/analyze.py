"""떨림 비교: record_policy.py가 저장한 .npz들을 읽어 표와 그래프를 만든다.

사용: python jitter/analyze.py results/jitter/original_ar0.1.npz results/jitter/final_ar0.5.npz ...
출력: 화면 표, 첫 npz와 같은 폴더에 jitter_table.csv, jitter_psd.png

지표 (다리 관절 12개, 드라이버 명령이 있는(걷는) 구간만)
  action_rate  mean_t sum_j (a_t - a_{t-1})^2           ← 학습 보상 action_rate_l2와 같은 식
  action_acc   mean_t mean_j |a_t - 2a_{t-1} + a_{t-2}|  ← 학습 로그 mean_action_acc와 같은 식
  hf_ratio     관절 명령 파워 중 6 Hz 이상 비율 (정책 50 Hz, 보행 주기 0.6 s = 1.67 Hz)
  qvel_hf      실제 관절 속도의 6 Hz 이상 성분 크기 (파워 합, (rad/s)^2): 실제 관절의 떨림
  qacc         실제 관절 가속도 크기 mean_t mean_j |dq/dt| [rad/s^2]
  (비율 지표 qvel_hf_ratio는 걸음 자체가 작아지면 같이 작아져서 떨림 감소를 가린다. 참고용.)
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

FS = 50.0
F_CUT = 6.0
SEG = 128          # 2.56 s 구간
LEGS = slice(0, 12)


def segments(mask):
  """True가 SEG 이상 연속인 구간들의 (시작, 끝)."""
  out, start = [], None
  for t, m in enumerate(list(mask) + [False]):
    if m and start is None:
      start = t
    elif not m and start is not None:
      if t - start >= SEG:
        out.append((start, t))
      start = None
  return out


def analyze(path):
  d = np.load(path)
  act, cmd, qv = d["act"][:, :, LEGS], d["cmd"], d["qvel"][:, :, LEGS].astype(np.float32)
  moving = np.linalg.norm(cmd, axis=-1) > 0.1           # (T, N)
  rate, acc, qacc, psd_a, psd_q, n_steps = [], [], [], [], [], 0
  for i in range(act.shape[1]):
    for s, e in segments(moving[:, i]):
      a, q = act[s:e, i], qv[s:e, i]
      da = np.diff(a, axis=0)
      dda = np.diff(a, n=2, axis=0)
      rate.append(np.sum(da ** 2, axis=1))
      acc.append(np.mean(np.abs(dda), axis=1))
      qacc.append(np.mean(np.abs(np.diff(q, axis=0) * FS), axis=1))
      f, pa = welch(a - a.mean(0), fs=FS, nperseg=SEG, axis=0)
      _, pq = welch(q - q.mean(0), fs=FS, nperseg=SEG, axis=0)
      psd_a.append(pa.mean(1) * (e - s))
      psd_q.append(pq.mean(1) * (e - s))
      n_steps += e - s
  pa = np.sum(psd_a, 0) / n_steps
  pq = np.sum(psd_q, 0) / n_steps
  band = f >= 0.5
  hf = f >= F_CUT
  return dict(
    name=Path(path).stem,
    steps=n_steps,
    action_rate=float(np.mean(np.concatenate(rate))),
    action_acc=float(np.mean(np.concatenate(acc))),
    hf_ratio=float(pa[hf].sum() / pa[band].sum()),
    qvel_hf=float(pq[hf].sum()),
    qacc=float(np.mean(np.concatenate(qacc))),
    qvel_hf_ratio=float(pq[hf].sum() / pq[band].sum()),
  ), f, pa


def main(paths):
  rows, curves = [], []
  for p in paths:
    r, f, pa = analyze(p)
    rows.append(r)
    curves.append((r["name"], f, pa))
  keys = ["name", "steps", "action_rate", "action_acc", "hf_ratio", "qvel_hf", "qacc", "qvel_hf_ratio"]
  print(" | ".join(f"{k:>11}" for k in keys))
  for r in rows:
    print(" | ".join(f"{r[k]:>11.4f}" if isinstance(r[k], float) else f"{r[k]:>11}" for k in keys))
  out = Path(paths[0]).parent
  with open(out / "jitter_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig, ax = plt.subplots(figsize=(7, 4))
  for name, f, pa in curves:
    ax.semilogy(f, pa, label=name)
  ax.axvline(F_CUT, color="gray", ls="--", lw=1)
  ax.axvline(1 / 0.6, color="gray", ls=":", lw=1)
  ax.set_xlabel("frequency [Hz]")
  ax.set_ylabel("leg action power")
  ax.set_title("Leg joint command spectrum (walking segments)")
  ax.legend()
  fig.tight_layout()
  fig.savefig(out / "jitter_psd.png", dpi=150)
  print(f"saved {out / 'jitter_table.csv'} and {out / 'jitter_psd.png'}")


if __name__ == "__main__":
  main(sys.argv[1:])
