"""driver.py: 코스 완주용 주행 규칙(드라이버).

걷기 정책(강화학습)은 속도 명령 (vx, vy, wz)를 받아 걷는다. 이 드라이버는 로봇과 공의
위치를 보고 매 스텝 그 속도 명령을 만든다.

  # mission 폴더에서
  python scripts/run_course.py --checkpoint-file ../models/final_ar0.5.pt --driver ../course/driver.py:make_driver

과제 기본 드라이버(mission/src/k1_course/follower.py)와 같은 경로로 코스를 돌고,
다음을 바꿨다.

1. 공 넣기 (SoccerTask): 공을 매 스텝 보면서 공 뒤에 서기 -> 조준 -> 밀기를 골이 들어갈 때까지 반복.
   기본 드라이버는 한 번 조준하고 한 번 밀면 결과를 확인하지 않는다.
   첫 슛이 빗나가는 원인은 걷기가 아니라 공이 발에 맞아 튀는 것이었다(1 cm 옆에 서면 약 3도).
   그래서 공 뒤에 좌우 2 cm 안으로 정확히 선 뒤에 민다.
   공이 골대에서 멀면 짧게 툭 치고 다시 조준한다.
   공은 거의 멈추지 않고 굴러가므로, 굴러가는 공은 1초 뒤 위치를 기준으로 조준한다.
   공에 조금 너무 붙어도(0.45 m까지) 놓쳤다고 포기하지 않고 그 자리에서 계속 맞춘다.
   공이 벽이나 칸막이에 끼어 밀어도 안 움직이면 다른 방향으로 빼낸다.
2. 험지: 옆으로 기운 경사면(banks)에서는 경사의 낮은 쪽으로 붙어 간다.
   경사로가 시작되기 0.5 m 전부터 미리 옮겨 간다.
3. 막힘 탈출 (Escape): 3초 동안 0.15 m도 못 가면 옆으로 90도 돌아 몇 걸음 걷고 다시 돈다.
   경사면에서는 항상 낮은 쪽으로 빠진다.
4. 공 넣기 뒤 돌아갈 때는 칸막이 사이 틈으로 지나간다.
5. 경로 구간 속도 제한 x1.3.
"""

from __future__ import annotations

import math
import os
from collections import deque

import numpy as np

from k1_course.controller import CourseState
from k1_course.course_cfg import CourseCfg
from k1_course.follower import Leg, PathTask, PoseTask, VX_MAX, VY_MAX, WZ_MAX

SPEED = 1.3                                        # path speed limits x1.3 (reference = 1.0)
LOG = os.environ.get("MYDRV_LOG", "0") == "1"      # print the soccer state when a goal takes long


def _wrap(a: float) -> float:
  return math.atan2(math.sin(a), math.cos(a))


def _clip(v: float, lo: float, hi: float) -> float:
  return max(lo, min(hi, v))


def _to_body(dx: float, dy: float, yaw: float) -> tuple[float, float]:
  """World offset -> robot frame (forward, left)."""
  c, s = math.cos(yaw), math.sin(yaw)
  return c * dx + s * dy, -s * dx + c * dy


def _goto(s: CourseState, tx: float, ty: float, v_max: float):
  """Face the target point and walk to it."""
  dx, dy = tx - s.x, ty - s.y
  dist = math.hypot(dx, dy)
  err = _wrap(math.atan2(dy, dx) - s.yaw)
  wz = _clip(2.0 * err, -WZ_MAX, WZ_MAX)
  if abs(err) > 0.6:  # badly off heading: turn in place first
    return 0.0, 0.0, wz
  v = _clip(1.2 * dist, 0.15, v_max) * max(0.0, math.cos(err))
  return v, 0.0, wz


# --------------------------------------------------------------------------
# Soccer: closed loop until the goal is in
# --------------------------------------------------------------------------
class SoccerTask:
  """STAGE -> ALIGN -> PUSH -> WAIT -> back to STAGE until the goal is in.

  STAGE  pick a push direction (at the goal if possible, otherwise one that
         frees a ball stuck at a wall/fin), then walk round the ball - never
         through it - to a point behind it.
  ALIGN  small forward/sideways/turn steps until we stand right behind the
         ball, facing the push direction.
  PUSH   walk through the ball, re-aiming at the goal from the ball's current
         position every step and side-stepping so the ball stays in front.
  WAIT   stand still a moment, then line up again if there is no goal yet.
  """

  STAGE, ALIGN, PUSH, WAIT = "stage", "align", "push", "wait"
  # (stage distance, contact distance, wall margin of stage, of the approach, roll-out length)
  NORMAL = (0.70, 0.40, 0.30, 0.22, 0.50)
  TIGHT = (0.45, 0.33, 0.17, 0.15, 0.35)    # ball close to a wall: accept a tight fit
  TIGHTER = (0.36, 0.31, 0.14, 0.13, 0.30)  # ball in a pocket (wall + fin): squeeze in

  PUSH_SPEED = 0.6    # [m/s] pushing at the goal
  FREE_SPEED = 0.4    # [m/s] freeing a trapped ball ...
  FREE_TIME = 1.5     # ... for this long [s]
  TAP_DIST = 0.30     # dribble: stop pushing once the ball moved this far ...
  FINAL_DIST = 0.80   # ... while it is farther than this from the goal mouth
  ALIGN_TOL = 0.02    # lateral alignment for a still ball [m] (1 cm off = ~3 deg ball error)
  T_PRED = 1.0        # rolling ball: line up on where it will be in this many seconds

  def __init__(self, c: CourseCfg, max_time: float = 400.0, env_id: int = 0):
    self.c, self.env_id, self.t_log = c, env_id, -1e9
    self.goal = np.array([c.goal_centre_x, c.top_y1 + 0.3])  # aim inside the goal
    self.mouth = np.array([c.goal_centre_x, c.top_y1])
    self.max_time = max_time
    # Obstacles in the soccer corridor: outer walls and the zig-zag fins.
    self.fins = [(f.x - c.wall_thickness / 2, f.x + c.wall_thickness / 2, f.y0, f.y1) for f in c.fins()]
    self.gaps = [(f.x, f.gap_y) for f in c.fins()]  # free opening next to each fin
    self.box = (-c.half_w, c.L + c.half_w, c.top_y0, c.top_y1)
    # The ball can roll out of the soccer corridor into the side lanes.
    self.lanes = [(-c.half_w, c.half_w, -c.stem_length, c.top_y1),
                  (c.L - c.half_w, c.L + c.half_w, 0.0, c.top_y1)]
    self.reset()

  def reset(self) -> None:
    self.state, self.t_state, self.t0, self.scored = self.STAGE, None, None, False
    self.alt, self.d_lock, self.dims, self.sgn, self.off = 0.0, None, self.NORMAL, None, 0.0
    self.first = True
    self.hist = deque()          # stall watchdog: (t, x, y) of the robot or the ball
    self.block_until = -1.0      # straight pushes stalled here: free the ball first until then
    self.now = 0.0
    self.ball0 = None            # ball position when the current push started
    self.tap = False             # the last push was a short dribble tap
    self.prev_b, self.bvel, self.moving = None, np.zeros(2), False   # rolling-ball tracking

  def relocalize(self) -> None:  # after a respawn
    self._enter(self.STAGE, None)

  def _enter(self, state: str, t) -> None:
    self.state, self.t_state = state, t
    self.hist.clear()
    if state == self.STAGE:
      self.sgn = None

  # --- stall watchdog --------------------------------------------------------
  def _mark(self, s, p) -> None:
    self.hist.clear()
    self.hist.append((s.t, float(p[0]), float(p[1])))

  def _stalled(self, s, p, window: float, min_move: float) -> bool:
    """True once p moved less than min_move over the last `window` seconds."""
    self.hist.append((s.t, float(p[0]), float(p[1])))
    while self.hist and s.t - self.hist[0][0] > window:
      self.hist.popleft()
    t0, x0, y0 = self.hist[0]
    if s.t - t0 > window - 0.1 and math.hypot(p[0] - x0, p[1] - y0) < min_move:
      self.hist.clear()
      return True
    return False

  # --- geometry ------------------------------------------------------------
  def _free(self, p, m: float) -> bool:
    """Is point p at least m away from every wall and fin?"""
    x, y = float(p[0]), float(p[1])
    x0, x1, y0, y1 = self.box
    gx, gw = self.c.goal_centre_x, self.c.goal_width / 2
    if y > y1 - m and abs(x - gx) < gw - m and y < y1 + self.c.goal_depth - m:
      return True                                # inside the goal mouth is open space
    in_box = x0 + m <= x <= x1 - m and y0 + m <= y <= y1 - m
    in_lane = any(lx0 + m <= x <= lx1 - m and ly0 + m <= y <= ly1 - m for lx0, lx1, ly0, ly1 in self.lanes)
    if not (in_box or in_lane):
      return False
    return not any(fx0 - m < x < fx1 + m and fy0 - m < y < fy1 + m for fx0, fx1, fy0, fy1 in self.fins)

  def _seg_free(self, p, q, m: float) -> bool:
    """Is the straight line p -> q clear of walls and fins (sampled)?"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    k = max(2, int(np.linalg.norm(q - p) / 0.05))
    return all(self._free(p + (q - p) * i / k, m) for i in range(k + 1))

  def _plan(self, ball):
    """Choose the push direction.
    1) Straight at the goal whenever we can stand behind the ball for that
       (normal spacing, or a tight fit if the ball is near a wall).
    2) Only if the ball is trapped (the spot behind it is blocked by a wall
       or fin): the nearest direction we can push it in that also leaves the
       ball room to roll, to free it first."""
    g = self.goal - ball
    g /= max(np.linalg.norm(g), 1e-6)
    if self.now >= self.block_until:
      for dims in (self.NORMAL, self.TIGHT, self.TIGHTER):
        sd, cd, m_stage, m_path, _ = dims
        stage, contact = ball - sd * g, ball - cd * g
        if self._free(stage, m_stage) and self._seg_free(stage, contact, m_path):
          return g, 0.0, dims, 0.0
    rb = self.c.ball_radius - 0.01                # the ball may slide along a wall
    angles = [sg * k * 0.35 for k in range(1, 10) for sg in (1, -1)]
    for min_dot, dims in ((0.0, self.NORMAL), (0.0, self.TIGHT), (0.3, self.TIGHTER)):
      sd, cd, m_stage, m_path, roll = dims
      for off in (0.0, 0.08, -0.08, 0.13, -0.13):  # may stand a bit beside the ball's centre
        for a in angles:
          if math.cos(a) < min_dot:                # prefer not to push away from the goal
            continue
          ca, sa = math.cos(a), math.sin(a)
          d = np.array([ca * g[0] - sa * g[1], sa * g[0] + ca * g[1]])
          n = np.array([-d[1], d[0]])
          stage, contact = ball - sd * d + off * n, ball - cd * d + off * n
          # Last resort (ball in a corner): a glancing push into a wall is OK,
          # the ball slides along it, so skip the roll-out check.
          rolls_ok = dims is self.TIGHTER or self._seg_free(ball + 0.12 * d, ball + roll * d, rb)
          if self._free(stage, m_stage) and self._seg_free(stage, contact, m_path) and rolls_ok:
            return d, a, dims, off
    return g, 0.0, self.TIGHT, 0.0  # nothing fits: try straight at the goal anyway

  def _nav(self, s: CourseState, tgt, v_max: float):
    """Walk to tgt; if a fin is in the way, go through the gap next to it first."""
    robot = np.array([s.x, s.y])
    tgt = np.asarray(tgt, float)
    if not self._seg_free(robot, tgt, 0.18):
      between = [(abs(gx - s.x), gx, gy) for gx, gy in self.gaps if min(s.x, tgt[0]) - 0.1 < gx < max(s.x, tgt[0]) + 0.1]
      if between:
        _, gx, gy = min(between)
        way = np.array([gx, gy])
        if np.linalg.norm(way - robot) > 0.25:
          return _goto(s, way[0], way[1], v_max)
    return _goto(s, tgt[0], tgt[1], v_max)

  # --- main ------------------------------------------------------------------
  def command(self, s: CourseState):
    if self.t0 is None:
      self.t0 = s.t
    if self.t_state is None:
      self.t_state = s.t
    if s.checkpoints >= 3 or self.c.ball_scored(s.ball_x, s.ball_y):
      self.scored = True
    if self.scored or s.t - self.t0 > self.max_time:
      return None  # done: hand over to the next route

    ball_now = np.array([s.ball_x, s.ball_y])
    robot = np.array([s.x, s.y])
    self.now = s.t
    # Rolling ball: it hardly slows down, so line up on where it will be.
    if self.prev_b is not None and s.t > self.prev_b[0]:
      v = (ball_now - self.prev_b[1]) / (s.t - self.prev_b[0])
      self.bvel = 0.8 * self.bvel + 0.2 * v
    self.prev_b = (s.t, ball_now.copy())
    self.moving = float(np.linalg.norm(self.bvel)) > 0.05
    ball = ball_now
    if self.moving and self.state in (self.STAGE, self.ALIGN):
      bp = ball_now + self.bvel * self.T_PRED
      if self._free(bp, self.c.ball_radius):
        ball = bp
    if LOG and s.t - self.t0 > 20.0 and s.t - self.t_log > 5.0:
      self.t_log = s.t
      print(f"[env {self.env_id:02d}] [soccer] {s.t - self.t0:5.1f}s state={self.state} alt={self.alt:+.2f} "
            f"robot=({s.x:.2f},{s.y:.2f}) ball=({s.ball_x:.2f},{s.ball_y:.2f})", flush=True)
    if self.first:                               # first shot: we already stand behind the ball
      self.first = False
      d, self.alt, self.dims, self.off = self._plan(ball)
      self.d_lock = d
      self._enter(self.ALIGN, s.t)
    if self.state == self.STAGE:
      d, self.alt, self.dims, self.off = self._plan(ball)  # re-plan while walking to the ball
      self.d_lock = d
    elif self.alt == 0.0:
      d = self.goal - ball                       # aiming at the goal: re-aim every step
      d /= max(np.linalg.norm(d), 1e-6)
    else:
      d = self.d_lock                            # freeing a trapped ball: keep the direction
    sd, cd = self.dims[0], self.dims[1]
    n = np.array([-d[1], d[0]])                  # left of d
    rel = robot - ball
    along = float(rel @ d)                       # < 0: robot is behind the ball
    side = float(rel @ n) - self.off             # robot left (+) / right (-) of the push line
    yaw_ref = math.atan2(d[1], d[0])
    dt_state = s.t - self.t_state

    if self.state == self.STAGE:
      stage = ball - sd * d + self.off * n
      if self._stalled(s, robot, 4.0, 0.10):
        # Walking into a wall/fin corner: go round the ball on the other side.
        self.sgn = -self.sgn if self.sgn is not None else (-1.0 if side >= 0 else 1.0)
      if along > -(sd - 0.25):
        # Not behind the ball yet: step out sideways, then go back past the
        # ball, so we never walk through it. Keep the chosen side unless it is
        # blocked by a wall or fin.
        def legs(sg):
          off = 0.6 if self.dims is self.NORMAL else 0.42
          out = ball + (sg * off + self.off) * n + max(along, -0.3) * d
          back = ball + (sg * off + self.off) * n - (sd + 0.05) * d
          ok = self._seg_free(out, back, 0.15) and self._free(out, 0.15)
          return out, back, ok
        if self.sgn is None:
          self.sgn = 1.0 if side >= 0 else -1.0
        out, back, ok = legs(self.sgn)
        if not ok:
          out2, back2, ok2 = legs(-self.sgn)
          if ok2:
            self.sgn, out, back = -self.sgn, out2, back2
        tgt = out if abs(side) < (0.5 if self.dims is self.NORMAL else 0.35) else back
        return self._nav(s, tgt, 0.45)
      # Start lining up only when we are close enough.
      if np.linalg.norm(stage - robot) < 0.2 or (abs(side) < 0.1 and np.linalg.norm(rel) < 1.1):
        self._enter(self.ALIGN, s.t)
      else:
        return self._nav(s, stage, 0.45)

    if self.state == self.ALIGN:
      tgt = ball - cd * d + self.off * n
      ex, ey = _to_body(tgt[0] - s.x, tgt[1] - s.y, s.yaw)
      eyaw = _wrap(yaw_ref - s.yaw)
      # Lost the ball. A robot a bit too close (ex down to -0.45) keeps lining up instead of
      # walking all the way round again: the ball rolls on meanwhile.
      if ex < -0.45 or abs(ey) > 0.5 or np.linalg.norm(rel) > 1.2:
        self._enter(self.STAGE, s.t)
        return 0.0, 0.0, 0.0
      precise = self.alt == 0.0 and dt_state < 4.0 and not self.moving
      tol_y = self.ALIGN_TOL if precise else 0.06
      if ex < 0.06 and abs(ey) < tol_y and abs(eyaw) < 0.12:
        self._enter(self.PUSH, s.t)
        self.ball0 = ball_now.copy()
        self._mark(s, ball_now)
      elif dt_state > 7.0:
        self._enter(self.PUSH if abs(ey) < 0.12 and abs(eyaw) < 0.2 else self.STAGE, s.t)
        self.ball0 = ball_now.copy()
        self._mark(s, ball_now)
        return 0.0, 0.0, 0.0
      else:
        wz = _clip(2.0 * eyaw, -WZ_MAX, WZ_MAX)
        if abs(eyaw) > 0.3:
          return 0.0, 0.0, wz
        vx = _clip(1.5 * ex, 0.12, 0.3) if ex > 0.06 else 0.0
        vy = _clip(1.5 * ey, -0.3, 0.3) if abs(ey) > tol_y else 0.0
        if vy:
          vy = math.copysign(max(abs(vy), 0.12), vy)  # the policy ignores tiny commands
        return vx, vy, wz

    if self.state == self.PUSH:
      bx_r, by_r = _to_body(ball[0] - s.x, ball[1] - s.y, s.yaw)
      ball_ahead = bx_r > 0.0 and abs(by_r) < 0.28
      rolling_ahead = bx_r > 0.6 and abs(by_r) < 0.35
      # Stop only when our next step would hit a wall or fin (the goal mouth counts as open space).
      heading = np.array([math.cos(s.yaw), math.sin(s.yaw)])
      if self.dims is self.TIGHTER:   # corner: glancing push, allow getting close to the wall
        blocked_ahead = not self._free(robot + 0.15 * heading, 0.04)
      else:
        blocked_ahead = not self._free(robot + 0.25 * heading, 0.12)
      freeing_done = self.alt != 0.0 and dt_state > self.FREE_TIME
      stalled = False
      self.tap = False
      if self.alt == 0.0 and self.ball0 is not None:
        if np.linalg.norm(ball - self.mouth) > self.FINAL_DIST and np.linalg.norm(ball - self.ball0) > self.TAP_DIST:
          self.tap = True                        # dribble: one short touch, then line up again
        if self._stalled(s, ball, 2.5, 0.05):    # pushing but the ball does not move (pinned at a fin/wall)
          self.block_until = s.t + 30.0
          stalled = True
      if stalled or blocked_ahead or freeing_done or self.tap or not (ball_ahead or rolling_ahead):
        self._enter(self.WAIT, s.t)
        return 0.0, 0.0, 0.0
      eyaw = _wrap(yaw_ref - s.yaw)
      vy = _clip(-0.8 * side, -0.15, 0.15)       # stay on the ball -> target line
      wz = _clip(1.5 * eyaw, -0.5, 0.5)          # turn gently: a fast turn flicks the ball away
      speed = self.PUSH_SPEED if self.alt == 0.0 else self.FREE_SPEED
      return speed, vy, wz

    if self.state == self.WAIT:
      if self.tap:
        if dt_state > 1.5:                       # the ball rolls on a bit after a tap
          behind = along < -0.2 and abs(side) < 0.3 and np.linalg.norm(rel) < 1.1
          self._enter(self.ALIGN if behind else self.STAGE, s.t)
          self.tap = False
          self._mark(s, robot)
        return 0.0, 0.0, 0.0
      if dt_state > 1.0:
        self._enter(self.STAGE, s.t)
        self._mark(s, robot)
      return 0.0, 0.0, 0.0   # stand still this step either way

    return 0.0, 0.0, 0.0


# --------------------------------------------------------------------------
# Rough section: keep to the low side of the cross-slope banks
# --------------------------------------------------------------------------
class RoughHelper:
  """Adds a sideways correction to the path command on the banks: follow a
  line 0.2 m towards the low side (the climb onto the bank is gentler there),
  looking 0.5 m ahead so we are there before the ramp starts."""

  BANK_Y = 0.2        # [m] offset towards the low side at full bank
  LOOK_AHEAD = 0.5    # [m]

  def __init__(self, c: CourseCfg):
    self.c = c
    self.banks = c.rough_zones()["banks"]

  def in_rough(self, s: CourseState) -> bool:
    return abs(s.y) <= self.c.half_w + 0.2 and self.c.rough_x0 - 0.2 <= s.x <= self.c.rough_x1

  def adjust(self, s: CourseState, cmd):
    vx, vy, wz = cmd
    if self.banks[0] - 0.6 <= s.x <= self.banks[1] + 0.3:
      vy = _clip(-1.0 * (s.y - self._y_ref(s.x)), -0.25, 0.25)
    return vx, vy, wz

  def _y_ref(self, x: float) -> float:
    # bank_factor +1: left (+y) side low, -1: right side low, 0: level.
    return self.BANK_Y * float(self.c.bank_factor(x + self.LOOK_AHEAD))


# --------------------------------------------------------------------------
# Stall escape on the paths
# --------------------------------------------------------------------------
class Escape:
  """Way out when the robot stops making progress on a path (rough banks,
  low hurdles approached at an angle). Sideways steps do not get it free there,
  so turn 90 deg, walk a few steps forward, turn back and carry on.
  Side: towards the middle of the lane, alternating on repeated stalls;
  on the banks always the low side."""

  def __init__(self, c: CourseCfg, window: float = 3.0, min_move: float = 0.15):
    self.c, self.window, self.min_move = c, window, min_move
    self.reset()

  def reset(self) -> None:
    self.hist: deque = deque()
    self.plan = None          # (t_start, heading, side_heading)
    self.n = 0

  def command(self, s: CourseState):
    if self.plan is not None:
      t0, h, hs = self.plan
      dt = s.t - t0
      if dt < 2.0:                                   # turn towards the side
        e = _wrap(hs - s.yaw)
        return (0.0 if abs(e) > 0.3 else 0.3), 0.0, _clip(2.0 * e, -WZ_MAX, WZ_MAX)
      if dt < 3.0:                                   # a few steps sideways (walking forward)
        return 0.3, 0.0, _clip(2.0 * _wrap(hs - s.yaw), -WZ_MAX, WZ_MAX)
      if dt < 5.0:                                   # turn back to the path heading
        e = _wrap(h - s.yaw)
        if abs(e) > 0.15:
          return 0.0, 0.0, _clip(2.0 * e, -WZ_MAX, WZ_MAX)
      self.plan = None
      self.hist.clear()
    self.hist.append((s.t, s.x, s.y))
    while self.hist and s.t - self.hist[0][0] > self.window:
      self.hist.popleft()
    t0, x0, y0 = self.hist[0]
    if s.t - t0 > self.window - 0.1 and math.hypot(s.x - x0, s.y - y0) < self.min_move:
      h = round(s.yaw / (math.pi / 2)) * (math.pi / 2)          # the course runs along the axes
      along_x = abs(math.cos(h)) > 0.5
      if along_x:   # lane centre line y = 0 or y = L
        yc = min((0.0, self.c.L), key=lambda v: abs(v - s.y)); off = yc - s.y
        left_is_centre = (off > 0) == (math.cos(h) > 0)
      else:         # lane centre line x = 0 or x = L
        xc = min((0.0, self.c.L), key=lambda v: abs(v - s.x)); off = xc - s.x
        left_is_centre = (off < 0) == (math.sin(h) > 0)
      sgn = 1.0 if left_is_centre else -1.0
      if abs(off) < 0.08 or self.n % 2 == 1:         # on the centre line already, or the last try failed
        sgn = sgn if self.n % 2 == 0 else -sgn
      a, e = self.c.rough_zones()["banks"]
      if along_x and abs(s.y) < self.c.half_w and a - 0.6 <= s.x <= e:
        b = float(self.c.bank_factor(min(max(s.x + 0.5, a + 0.3), e - 0.3)))
        if abs(b) > 0.2:                             # on/before a bank: always step out to its low side
          sgn = 1.0 if ((b > 0) == (math.cos(h) > 0)) else -1.0
      self.n += 1
      self.plan = (s.t, h, h + sgn * math.pi / 2)
      self.hist.clear()
      return 0.0, 0.0, 0.0
    return None


# --------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------
class MyDriver:
  def __init__(self, c: CourseCfg, env_id: int = 0):
    self.c = c
    L = c.L
    bx, by = c.ball_pos[0], c.ball_pos[1]
    zig = []
    for f in c.fins():
      zig += [Leg(f.x + 0.3, f.gap_y, 0.4, 0.25, 0.4), Leg(f.x - 0.3, f.gap_y, 0.4, 0.25, 0.4)]
    under_y = by - 0.55
    # Same route to the ball as the reference driver.
    self.route_a = PathTask(c, (0.0, 0.0), [
      Leg(L, 0.0), Leg(L, L), *zig,
      Leg(bx + 0.8, under_y, 0.3, 0.3, 0.4), Leg(bx, under_y, 0.25, 0.0, 0.3),
    ], SPEED)
    self.rough = RoughHelper(c)
    self.escape = Escape(c)
    # Line up below the ball like the reference driver, then the closed-loop soccer task.
    self.soccer_tasks = [
      PoseTask(bx, under_y, math.pi / 2, tol=0.25),
      PoseTask(bx, by - 0.38, math.pi / 2, tol=0.04, x_from_ball=True),
      SoccerTask(c, env_id=env_id),
    ]
    self.route_b: PathTask | None = None
    self.reset()

  def _make_route_b(self, s: CourseState) -> PathTask:
    """Route after the goal, built from wherever the robot ends up."""
    c, L = self.c, self.c.L
    start = (s.x, s.y)
    if math.hypot(s.x - 0.0, s.y - L) < 0.4:   # too close to the first corner
      start = (s.x + 0.4, s.y)
    legs = []
    if s.y > c.top_y0:
      # From inside the soccer corridor go back through the fin gaps
      # (the straight line to the corner runs into a fin).
      for f in sorted(c.fins(), key=lambda f: -f.x):
        if f.x < s.x - 0.1:
          legs += [Leg(f.x + 0.3, f.gap_y, 0.4, 0.25, 0.4), Leg(f.x - 0.3, f.gap_y, 0.4, 0.25, 0.4)]
    return PathTask(c, start, [*legs, Leg(0.0, L, 0.5), Leg(0.0, 0.0), Leg(0.0, -c.stem_length + 0.4)], SPEED)

  def reset(self) -> None:
    self.route_a.reset()
    for t in self.soccer_tasks:
      t.reset()
    self.escape.reset()
    self.route_b = None
    self.phase, self.k = "route_a", 0

  def on_respawn(self) -> None:
    if self.phase == "route_a":
      self.route_a.relocalize()
    elif self.phase == "soccer":
      self.soccer_tasks[self.k].relocalize()
    elif self.route_b is not None:
      self.route_b.relocalize()

  def command(self, s: CourseState) -> tuple[float, float, float]:
    if self.phase == "route_a":
      cmd = self.route_a.command(s)
      if cmd is not None:
        if self.rough.in_rough(s):
          cmd = self.rough.adjust(s, cmd)
        esc = self.escape.command(s)
        return self._limit(esc if esc is not None else cmd)
      self.phase, self.k = "soccer", 0
    if self.phase == "soccer":
      while self.k < len(self.soccer_tasks):
        cmd = self.soccer_tasks[self.k].command(s)
        if cmd is not None:
          return self._limit(cmd)
        self.k += 1
      self.phase = "route_b"
      self.route_b = self._make_route_b(s)
    if self.phase == "route_b":
      cmd = self.route_b.command(s)
      if cmd is not None:
        if s.lap_status == "running":
          esc = self.escape.command(s)
          if esc is not None:
            return self._limit(esc)
        return self._limit(cmd)
      self.phase = "done"
    return 0.0, 0.0, 0.0

  @staticmethod
  def _limit(cmd):
    vx, vy, wz = cmd
    return (float(_clip(vx, 0.0, VX_MAX)), float(_clip(vy, -VY_MAX, VY_MAX)),
            float(_clip(wz, -WZ_MAX, WZ_MAX)))


def make_driver(course: CourseCfg, env_id: int):
  return MyDriver(course, env_id)
