"""K1 시연용 보행 정책. 월드 좌표에서 환경 원점을 빼고 구간별 출력을 혼합한다."""
from pathlib import Path

import torch

from k1_course import CourseCfg
from k1_course.policy import load_checkpoint_policy


MODELS = Path(__file__).resolve().parents[1] / "models"


def make_policy(env, device):
    course = CourseCfg()
    main = load_checkpoint_policy(env, MODELS / "final_ar0.5.pt", device)
    lane = load_checkpoint_policy(env, MODELS / "lane_ar0.1_6798.pt", device)
    stairs = load_checkpoint_policy(env, MODELS / "stairs_ar0.1_6298.pt", device)
    scene = env.unwrapped.scene

    def policy(obs):
        pos = scene["robot"].data.root_link_pos_w - scene.env_origins
        x, y = pos[:, 0], pos[:, 1]
        # 낮은 허들 통로 양쪽 끝에서 55 cm에 걸쳐 전환한다.
        bar = torch.minimum((8.55 - y) / .55, (y - 1.8) / .55)
        bar = torch.minimum(bar, (1.5 - x.abs()) / .4).clamp(0, 1)
        action = torch.lerp(main(obs), lane(obs), bar[:, None])

        # 첫 단 70 cm 전부터 전환하고 마지막 단을 지난 뒤 기본 보행으로 복귀한다.
        distance = torch.minimum(y - course.stairs_y0 + .7, course.stairs_y1 + .7 - y)
        side = course.half_w + .2 - (x - course.L).abs()
        weight = torch.minimum(distance / .55, side / .2).clamp(0, 1)
        return torch.lerp(action, stairs(obs), weight[:, None])

    return policy
