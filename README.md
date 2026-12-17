# K1 휴머노이드 미션 레이스

ROBOTIS K1 Rev.1 휴머노이드가 MuJoCo 시뮬레이션에서 험지와 계단을 지나 공을 골대에 넣고, 낮은 허들을 넘어 결승선까지 이동하는 강화학습 프로젝트입니다. 규칙 기반 드라이버가 이동 방향과 속도를 정하고, PPO로 학습한 보행 정책이 23개 관절을 제어합니다.

**[풀코스 완주 영상 보기 (MP4, 98초)](https://github.com/yyeonseoo/RL-Term-Project/raw/refs/heads/main/media/K1_full_course.mp4)**

발표 영상에서는 떨림을 줄인 기본 보행 정책(AR 0.5)에 계단·낮은 허들 전용 정책을 조합했습니다. 공을 골대에 넣고 본 코스를 **92.88초**에 완주했습니다. 자동 복귀는 0회, 벽 접촉은 1회였습니다. 보너스 구간은 포함하지 않았습니다.

**시연에 필요한 모델 3개가 저장소에 포함되어 있습니다.** 최초 설치 후 저장소 최상위 폴더에서 `./demo.sh`를 실행하면 자동 주행이 시작됩니다. 추가 학습, Kaggle 계정, 별도 모델 다운로드는 필요 없습니다.

[설치](#설치) · [설치 확인](#설치-확인) · [실시간 시연](#실시간-시연) · [문제 해결](#문제-해결) · [제어 구조](#제어-구조) · [실험 결과](#실험-결과)

## 설치

### 실행 환경

- Linux x86-64와 Bash를 기준으로 작성했습니다. 실시간 시연에는 그래픽 데스크톱 세션과 OpenGL을 사용할 수 있는 NVIDIA GPU가 필요합니다.
- Git, curl, [uv](https://docs.astral.sh/uv/)를 사용합니다. 첫 설치에는 인터넷 연결이 필요합니다. Python 3.11과 프로젝트별 가상환경은 [setup.sh](setup.sh)가 준비합니다.
- [requirements.lock.txt](requirements.lock.txt)는 PyTorch 2.15.0과 CUDA 런타임 13.2 계열을 지정합니다. NVIDIA 드라이버는 설치 스크립트에서 변경하지 않습니다.

먼저 터미널에서 GPU와 드라이버를 확인합니다.

```bash
nvidia-smi
```

GPU 이름과 `Driver Version`이 표시되어야 합니다. [NVIDIA 호환성 표](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)에 따르면 CUDA 13.x의 마이너 버전 호환에는 580 계열 이상의 드라이버가 필요합니다. 커널 컴파일에 사용하는 기능에 따라 더 최신 드라이버가 필요할 수 있으므로 실제 시연 장비에서 아래 실행 점검까지 진행합니다.

### 최초 설치

Ubuntu에서 Git 또는 curl이 없을 때만 다음 명령으로 설치합니다.

```bash
sudo apt update
sudo apt install -y git curl
```

`uv`가 설치되어 있지 않으면 공식 설치 스크립트를 실행합니다.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

다음 예시는 홈 디렉터리에 저장소를 복제합니다. 다른 위치에 복제한 경우 이후 명령의 경로도 해당 위치로 바꿉니다.

```bash
cd "$HOME"
git clone https://github.com/yyeonseoo/RL-Term-Project.git
cd RL-Term-Project
./setup.sh
```

설치가 끝나면 프로젝트 최상위에 `.venv/`가 생성됩니다. 같은 장비에서 시연할 때 매번 설치할 필요는 없습니다. 이미 복제한 저장소라면 변경사항을 확인한 뒤 해당 폴더에서 `git pull --ff-only`로 최신 버전을 받습니다.

## 설치 확인

**1. Python과 GPU 연결을 확인합니다.** 아래 명령은 설치한 가상환경에서 실행합니다.

```bash
cd "$HOME/RL-Term-Project"
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))'
```

PyTorch 버전, CUDA 버전, GPU 이름이 차례로 출력되면 다음 단계로 진행합니다.

**2. 화면 없이 한 판 실행합니다.** 실제 시연과 같은 세 모델을 사용합니다. 첫 실행에는 GPU 커널 컴파일 시간이 추가되므로 발표 전에 미리 실행하는 편이 좋습니다.

```bash
./demo.sh --no-viewer
```

- `[lap] START`가 나오면 주행이 시작된 상태입니다. `CP1`은 험지, `CP2`는 계단, `CP3`은 득점, `CP4`는 낮은 허들 통과를 뜻합니다.
- `LAP FINISHED`가 표시되면 본 코스를 완주한 것입니다. 보너스 구간 판정이 끝날 때까지 프로그램이 잠시 더 실행될 수 있습니다.
- 마지막 요약의 `lap completed: 1/1`과 `goal scored: 1/1`은 완주와 득점 성공을 뜻합니다. 높은 허들은 선택 구간이므로 `bonus: 0/1`이어도 본 코스 완주는 유효합니다.
- `DNF`는 해당 주행에서 완주 조건을 충족하지 못했다는 뜻입니다. 실행 오류와 구별하려면 로그의 실패 사유와 저장소 최상위에 생성되는 `demo_runs.csv`를 확인합니다.

**3. 실제 화면을 확인합니다.** 화면 없는 실행만으로는 창 표시와 키 입력을 확인할 수 없습니다. 발표에 사용할 데스크톱 세션에서 아래 시연 명령을 한 번 실행해 MuJoCo 창이 열리는지 확인합니다.

## 실시간 시연

```bash
cd "$HOME/RL-Term-Project"
./demo.sh
```

[demo.sh](demo.sh)가 가상환경을 활성화하고 모델과 드라이버를 불러옵니다. 창이 열리면 로봇이 자동으로 출발합니다. 이동, 방향 전환, 득점, 정책 전환에는 키 입력이 필요 없습니다. 넘어지면 1초 뒤에 자동 복귀합니다.

| MuJoCo 창에서 누르는 키 | 동작 |
|---|---|
| Space | 일시정지 또는 재개 |
| Enter | 현재 주행을 초기화하고 새 판 시작 |
| R | 수동 복귀 요청 |

실시간 시연은 창을 닫아 종료합니다. 두 실행 모드 모두 출발 위치 오차는 0으로 설정하지만, 발과 지면 또는 공의 접촉에 따라 주행 경로와 기록이 달라질 수 있습니다.

## 문제 해결

| 증상 | 확인할 사항 |
|---|---|
| `uv: command not found` | 새 터미널을 열고 `uv --version`을 확인합니다. 기본 설치 경로라면 위의 PATH 설정을 적용합니다. |
| `./demo.sh: No such file or directory` | `pwd`와 `ls`로 위치를 확인합니다. `demo.sh`와 `setup.sh`가 함께 있는 폴더에서 실행합니다. |
| `Permission denied` | ZIP으로 받아 실행 권한이 사라진 경우 `bash setup.sh`, `bash demo.sh`로 실행합니다. |
| `.venv not found` | 저장소 최상위에서 `./setup.sh`가 오류 없이 끝났는지 확인합니다. |
| GPU 이름이 출력되지 않거나 CUDA 드라이버 오류 발생 | `nvidia-smi` 출력과 설치 확인 1단계의 CUDA 버전을 대조합니다. 드라이버 변경이 필요한 경우 장비 관리자와 확인합니다. |
| 화면 없이 실행되지만 창이 열리지 않음 | 원격 터미널 대신 시연 장비의 그래픽 데스크톱에서 실행합니다. OpenGL, EGL 및 디스플레이 연결을 확인합니다. |
| 모델 파일 누락 | `git status`와 아래 모델 경로를 확인합니다. 시연 명령은 저장소의 세 체크포인트를 직접 읽습니다. |

**검증 범위** — 개발 서버에서는 A100 MIG와 드라이버 535 환경에 맞춰 PyTorch 2.14.1+cu126과 CUDA 호환 라이브러리를 사용해 화면 없는 주행을 검증했습니다. 기본 설치 파일의 패키지 의존성은 별도로 확인했습니다. 발표용 노트북의 드라이버와 화면 출력은 해당 장비에서 확인해야 합니다.

## 제어 구조

[주행 드라이버](course/driver.py)는 로봇과 공의 위치를 바탕으로 전진·횡이동·회전 속도를 결정합니다. [정책 전환 코드](course/demo_policy.py)는 0.02초마다 로봇 위치에 따라 보행 정책의 출력 비중을 조정합니다.

| 적용 구간 | 체크포인트 | 역할 |
|---|---|---|
| 험지, 평지, 공 넣기 | [final_ar0.5.pt](models/final_ar0.5.pt) | 연속 관절 명령의 급격한 변화를 줄인 기본 보행 |
| 계단 | [stairs_ar0.1_6298.pt](models/stairs_ar0.1_6298.pt) | 계단 오르기와 내려오기에 맞춘 추가 학습 |
| 낮은 허들 | [lane_ar0.1_6798.pt](models/lane_ar0.1_6798.pt) | 허들 간격과 발 높이를 반영한 추가 학습 |

계단에서는 첫 단 70cm 전부터 55cm에 걸쳐 전용 정책의 비중을 높입니다. 계단과 낮은 허들 통로를 벗어날 때는 기본 보행으로 점진적으로 복귀합니다.

![험지, 계단, 공 넣기, 허들 구간을 포함한 미션 코스](mission/docs/course_persp.png)

## 실험 결과

### 시연 조합 선택

낮은 허들 정책을 고정하고 계단 정책 전환 방식 네 가지를 각 16판씩 평가했습니다. 채택한 조합은 16판 모두 300초 내에 완주했습니다. 계단 구간 통과 시간 중앙값은 기본 보행 17.52초, 계단 전용 보행 23.66초였습니다. 시연에서는 계단에서 한 단씩 발을 디디는 동작과 몸통 안정성을 우선했습니다. 표본 수가 작아 개별 주행의 성공이나 랩타임을 보장하지 않습니다.

### 기본 보행 정책 실험

다음 수치는 **계단과 허들 전용 정책을 추가하기 전**의 실험입니다. 기본 정책은 48개 환경에서 9묶음으로 평가했습니다. 자동 복귀를 허용한 432판 중 425판을 완주했고, 419판은 5분 안에 완주했습니다. [기본 보행 코스 기록](results/course/)

보상에 연속 행동의 차이를 줄이는 항 `-w × ||a(t) - a(t-1)||²`을 적용했습니다. 조건별 16판의 보행 구간에서 다리 12개 관절을 분석했습니다. 평균 랩타임은 완주한 판만 포함합니다. [떨림 분석 결과](results/jitter/)

| 정책 (행동 변화 벌점) | 명령 변화량 | 관절속도 고주파(6 Hz 이상) | 관절 가속도 | 완주 | 평균 랩타임 |
|---|---|---|---|---|---|
| 원본 (-0.1) | 0.592 | 0.896 | 22.1 | 15/16 | 135.3초 |
| **기본 보행 (-0.5)** | **0.324** | **0.514** | **17.7** | **16/16** | **101.8초** |
| -1.0 | 0.170 | 0.283 | 13.7 | 11/16 | 205.8초 |
| -0.1에서 -1.0으로 점점 키움 | 0.225 | 0.384 | 16.0 | 16/16 | 166.9초 |
| 야코비안 벌점 0.002 | 0.577 | 0.795 | 21.3 | 16/16 | 171.1초 |
| 야코비안 벌점 0.01 | 0.353 | 0.537 | 18.0 | 7/16 | 202.3초 |

### 실험 재현

아래 명령은 기본 보행 연구를 재현할 때만 사용합니다. 결과 파일 이름이 기존 기록과 겹칠 수 있으므로 별도 복제본에서 실행합니다.

```bash
source activate.sh && cd ..                      # .venv 활성화 (저장소 루트에서 실행)
bash course/evaluate.sh 48 3                     # 코스 완주: 48판 x 3번, 결과 results/course/
bash jitter/evaluate.sh                          # 떨림: 정책마다 16판, 결과 results/jitter/

# 학습 (처음부터 5300번, GPU 1개에서 수 시간)
AR=-0.5 RUN=ar0.5 python jitter/train.py                     # 기본 보행 정책
AR=-1.0 RUN=ar1.0 python jitter/train.py
AR_START=-0.1 AR=-1.0 RUN=ar_ramp python jitter/train.py     # 벌점을 0.1에서 1.0으로 점점 키우기
JAC=0.002 RUN=jacobian0.002 python jitter/train.py           # 비교: 행동 야코비안 벌점
```

Kaggle(GPU T4 x2)에서 학습할 때는 `jitter/kaggle_train.ipynb`를 씁니다.

## 저장소 구성과 출처

- [course/](course/)에는 시연용 드라이버와 정책 전환 코드, 기본 보행 평가 스크립트가 있습니다.
- [models/](models/)에는 시연용 모델 세 개와 실험 비교용 모델이 있습니다.
- [jitter/](jitter/)에는 PPO 학습, 관절 데이터 기록 및 분석 코드가 있습니다. 야코비안 벌점은 [Xie 외의 연구](https://arxiv.org/abs/2602.18312)를 참고했습니다.
- [mission/](mission/)과 [tools/](tools/)는 수업에서 제공한 코스 및 도구입니다. 코스 규칙과 관측·행동 명세는 [과제 원본 문서](https://github.com/yyeonseoo/RL-Term-Project/blob/6ebcef6b1016a73b18d10a312cba8c515a702a4d/README.md)에 정리되어 있습니다.
- [third_party/](third_party/)에는 ROBOTIS의 [cyclo_mjlab](https://github.com/ROBOTIS-GIT/cyclo_mjlab)과 [cyclo_mjlab_locomotion](https://github.com/moon0108/cyclo_mjlab_locomotion)이 포함됩니다. 각 구성 요소의 라이선스와 고지는 해당 디렉터리의 LICENSE, NOTICE 및 THIRD_PARTY_LICENSES.md를 따릅니다.
