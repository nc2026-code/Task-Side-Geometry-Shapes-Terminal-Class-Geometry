# ONIGIRI-NC NeurIPS 2026 Experiments

이 저장소는 ONIGIRI-NC 논문의 실험을 재현하기 위한 코드 모음이다. 논문의 핵심 가설은 terminal class-mean geometry가 하나의 고정된 simplex-ETF 형태로만 정해지는 것이 아니라, task posterior geometry에 의해 선택된다는 것이다. 실험 코드는 synthetic Gaussian task, CIFAR-100 mixed-superclass task, WOS-46985 text task에서 이 예측을 검증한다.

## 논문 요약

논문은 클래스별 평균 표현의 centered Gram matrix를 상태 변수로 둔다.

```text
G_t = M_t^T M_t / tr(M_t^T M_t)
```

여기서 `M_t`는 클래스 평균을 global mean으로 center한 행렬이다. task 쪽의 핵심 대상은 Bayes posterior의 공분산이다.

```text
B* = Cov(eta(X)),  eta(x) = P(Y = . | X = x)
```

이론의 terminal 예측은 다음 projection law이다.

```text
G_infty ~= Proj_GK(rho B*)
```

`GK`는 centered spectrahedron, 즉 symmetric PSD, centered, trace-one Gram matrix들의 집합이다. 실데이터에서는 `B*`를 알 수 없으므로 scalar temperature calibration을 적용한 model probability로

```text
Bhat = Cov(softmax(logits / T))
G_infty ~= Proj_GK(rho Bhat)
```

를 평가한다. 코드는 각 epoch에서 penultimate representation의 `G_t`를 계산하고, `rho in [0, 10]`에 대해 401-point grid search로 `||G_t - Proj_GK(rho B)||_F`를 최소화한다.

## 파일 구성

| 파일 | 역할 |
| --- | --- |
| `synthetic.py` / `synthetic.ipynb` | 10-class synthetic Gaussian task 실험 |
| `synthetic_ver2.ipynb` | synthetic 실험의 확장/후속 notebook 버전 |
| `cifar100.py` / `cifar100.ipynb` | CIFAR-100 10-class mixed-superclass sweep |
| `cifar100_0426.py` | `cifar100.py`의 확장 버전. aggregate per-epoch error/projection JSON 및 plot 정리가 더 들어 있음 |
| `wos.py` / `wos.ipynb` | WOS-46985 50-class text classification sweep |

Python 파일들은 notebook에서 export된 실행용 스크립트다.

## 공통 의존성

권장 환경은 CUDA GPU가 있는 Python 3.10+ 환경이다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision transformers numpy pandas matplotlib tqdm
```

데이터/모델별 추가 사항:

- CIFAR-100은 `torchvision.datasets.CIFAR100(download=True)`로 자동 다운로드된다.
- WOS-46985는 raw text 파일을 직접 준비해야 한다.
- WOS tokenizer는 Hugging Face의 `distilbert-base-uncased`를 사용하므로 최초 실행 시 네트워크 또는 로컬 cache가 필요하다.
- mixed precision은 CUDA에서만 활성화된다. CPU/MPS에서는 자동으로 full precision으로 동작한다.

## 공통 출력물

모든 스크립트는 기본값으로 `./results/...` 아래에 결과를 저장하도록 되어 있다. 다른 위치에 저장하려면 `--outdir`를 명시한다.

주요 산출물:

- `config.json`: 실행 설정
- `run_config.json`: 각 run의 class/task 선택 정보
- `hard_ce_history.json`: epoch별 compact metric
- `hard_ce_final_metrics.json`: terminal checkpoint metric
- `summary.csv`: cross-run terminal summary
- `cross_run_stats.json`: metric aggregate
- `sampled_superclass_sets.json`: CIFAR/WOS class sampling 기록
- `*.png`: training curve, heatmap, spectrum, scatter, projection-gap plot
- `<outdir>.zip`: 전체 결과 압축본

스크립트 종료 시 root-level plot/stat 파일은 `plots/`, `stats/` 하위 폴더로 일부 정리된다.

## Synthetic 실험

`synthetic.py`는 balanced 10-class Gaussian classification task를 생성한다. 각 class는 16x16 flattened input space에서 isotropic Gaussian으로 샘플링된다. 세 가지 task family를 만든다.

- `isotropic`: class mean이 centered simplex-like subspace를 span
- `latent_factor`: 낮은 rank의 latent subspace에 class mean 배치
- `hierarchical`: coarse group mean과 fine perturbation을 합친 block/hierarchical 구조

Bayes posterior `eta(x)`는 Gaussian likelihood로 정확히 계산할 수 있으므로, synthetic 실험에서는 oracle `B* = Cov(eta(X))`와 empirical `Bhat`을 모두 평가한다.

기본 설정:

- `num_tasks=100`
- candidate pool `task_pool_size=10000`
- `train/val/test = 450/50/100` per class
- `bstar_mc_per_class=1000` in code
- optimizer AdamW, `lr=2e-3`, `weight_decay=2e-4`
- default script horizon `max_epochs=100`
- objective는 hard-label cross entropy
- backbone은 현재 `synthetic.py` 기준 pre-LN ResNet18-style CNN이다

실행 예:

```bash
python synthetic.py \
  --outdir results/synthetic_resnet18 \
  --num-tasks 100 \
  --seeds 0 \
  --max-epochs 100
```

빠른 동작 확인:

```bash
python synthetic.py \
  --outdir results/synthetic_smoke \
  --num-tasks 1 \
  --seeds 0 \
  --max-epochs 3 \
  --batch-size 128 \
  --no-amp
```

주의: `synthetic.py`에는 CLI `--smoke-test` flag가 없고, `CFG.smoke_test`를 코드에서 직접 바꾸는 방식이다. 위 예시는 작은 run을 CLI 옵션으로 직접 만드는 방식이다.

## CIFAR-100 실험

`cifar100.py`는 CIFAR-100의 20개 superclass에서 매 run마다 10개 fine class를 뽑아 balanced 10-way task를 만든다. superclass 수의 mixture 기본값은 다음과 같다.

```text
2:20%, 3:10%, 4:10%, ..., 10:10%
```

각 selected fine class에 대해 원래 train split 500장 중 450장을 train, 50장을 validation으로 나누고, 원래 test split 100장을 test로 사용한다. 이미지는 CIFAR-100 mean/std로 normalize된다.

모델:

- `resnet18`
- `resnet34`
- `resnet50`

모두 pre-LayerNorm residual block 변형이며, terminal geometry는 final LayerNorm과 average pooling 뒤의 penultimate feature에서 계산한다.

실행 예:

```bash
python cifar100.py \
  --model resnet18 \
  --data-root ./data \
  --outdir results/cifar100_resnet18 \
  --num-runs 100 \
  --max-epochs 100
```

모델 scale별 sweep:

```bash
python cifar100.py --model resnet18 --outdir results/cifar100_resnet18 --num-runs 100
python cifar100.py --model resnet34 --outdir results/cifar100_resnet34 --num-runs 100
python cifar100.py --model resnet50 --outdir results/cifar100_resnet50 --num-runs 100
```

빠른 동작 확인:

```bash
python cifar100.py \
  --model resnet18 \
  --data-root ./data \
  --outdir results/cifar100_smoke \
  --num-runs 1 \
  --max-epochs 3 \
  --smoke-test
```

`cifar100_0426.py`는 같은 실험 축을 대상으로 aggregate error term curve JSON/plot이 더 들어간 버전이다. figure를 다시 만들기 위한 per-epoch aggregate가 필요하면 이 파일을 우선 검토한다.

## WOS-46985 실험

`wos.py`는 WOS-46985 문서 분류 데이터를 text file 형태로 읽는다. 기본 경로는 다음 구조를 기대한다.

```text
<data-dir>/WOS46985/X.txt
<data-dir>/WOS46985/Y.txt
<data-dir>/WOS46985/YL1.txt
<data-dir>/WOS46985/YL2.txt
```

역할:

- `X.txt`: 문서 본문
- `Y.txt`: fine label, 예측 target
- `YL1.txt`: 상위 hierarchical label, task sampling/기록용
- `YL2.txt`: 추가 hierarchy label, reference용으로 로드

기본 설정:

- fine class 중 전체 count가 `min_total_per_class=150` 이상인 class만 eligible
- 각 run에서 `target_num_classes=50`개 fine class 선택
- per class split: train 100, validation 20, test 30
- geometry 계산용 train subset: class당 60개
- tokenizer: `distilbert-base-uncased`
- `max_seq_len=128`

모델은 pooled pre-LN Transformer classifier다.

| model-name | depth |
| --- | ---: |
| `small` | 3 |
| `medium` | 6 |
| `large` | 9 |

공통 hyperparameter는 `d_model=256`, `nhead=8`, `mlp_ratio=4`, `dropout=0.1`, AdamW `lr=2e-4`, `weight_decay=1e-2`, `max_epochs=50`이다.

실행 예:

```bash
python wos.py \
  --model-name small \
  --data-dir /path/to/wos_parent \
  --outdir results/wos_small
```

모델 scale별 sweep:

```bash
python wos.py --model-name small  --data-dir /path/to/wos_parent --outdir results/wos_small
python wos.py --model-name medium --data-dir /path/to/wos_parent --outdir results/wos_medium
python wos.py --model-name large  --data-dir /path/to/wos_parent --outdir results/wos_large
```

현재 `wos.py`는 CLI에서 `--num-runs`, `--max-epochs`, `--batch-size` 등을 받지 않는다. 바꾸려면 파일 상단의 `Config` 값을 수정하거나 `main(cli_args=...)` 호출부를 확장해야 한다.

## 계산되는 주요 지표

### 분류/보정 지표

- `train_acc`, `val_acc`, `test_acc`
- `train_nll`, `val_nll`, `test_nll`
- `ece_train`, `ece_val`, `ece_test`
- `temperature`: validation NLL을 최소화하도록 LBFGS로 fit한 scalar temperature

### class geometry 지표

각 layer 또는 checkpoint에서 class mean Gram `G`를 만들고 다음을 계산한다.

- `effective_rank`: normalized eigenvalue entropy의 exponent
- `stable_rank`
- `hard_rank`
- `top5_mass`
- `spectral_entropy`
- `etf_defect`: trace-normalized Gram과 `P_K / (K-1)` 사이 Frobenius distance
- `wc_raw`, `s_b`, `wc_ratio`: within-class spread와 between-class trace 기반 NC1 proxy

### readout/transport/terminal 지표

- `nc3_defect`: penultimate class mean과 classifier weight alignment defect
- `span_defect`: classifier/readout span과 class-mean span의 mismatch
- `transdef`: residual block depth-wise class-mean transport defect
- `readout_stationarity`, `bias_stationarity`: weight decay를 포함한 readout gradient stationarity proxy
- `selection_score`: `wc_ratio + span_defect + transdef + readout_stationarity`

### posterior geometry/projection 지표

- `Bhat = Cov(p(x))`, synthetic에서는 추가로 oracle `B* = Cov(eta(x))`
- `rho`: `rho in [0, 10]` grid에서 projection gap을 최소화하는 값
- `bayes_defect`: `||G - Proj_GK(rho B)||_F`
- `Bhat_effective_rank`, `Bhat_etf_defect`, `Bhat_top5_mass`, `Bhat_spectral_entropy`
- synthetic summary에는 `Bhat_fro_error`, `oracle_bayes_defect`, `proj_target_error`, `oracle_empirical_gap` 등 oracle-vs-empirical 비교 지표가 포함된다.

## 결과 해석

claim에 맞춰 다음 결과를 본다.

1. Synthetic oracle validation
   - `G_T`와 raw `B*`의 spectral correlation보다 `G_T`와 `Proj_GK(rho B*)`의 correlation이 커지는지 확인한다.
   - `oracle projection gap`이 epoch에 따라 감소하는지 확인한다.

2. Synthetic calibration diagnostics
   - calibrated `Bhat`이 uncalibrated `Bhat`보다 `B*`에 가까운지 확인한다.
   - 코드에서는 `hard_ce` run을 재사용하여 `hard_ce`와 `hard_ce_calibrated_bhat` report setting을 비교한다.

3. CIFAR-100 empirical validation
   - calibrated `Bhat_T`와 `G_T`, 그리고 `Proj_GK(rho Bhat_T)`와 `G_T`의 effective rank/ETF defect scatter를 확인한다.
   - CIFAR-100에서는 projection 후 terminal spectral agreement가 강해지는지 확인한다.

4. WOS-46985 empirical validation
   - projection gap은 훈련 중 감소하지만 terminal spectral correlation은 CIFAR-100보다 약할 수 있다.
   - 이는 text setting에서 posterior-estimation gap과 finite-defect가 더 크게 남는 것으로 해석된다.

## 재현 시 주의점

- 기본 `RESULTS_ROOT`는 `./results`다. 다른 출력 위치가 필요하면 `--outdir`를 지정한다.
- full sweep은 비용이 크다. RTX 4090 24GB 기준 전체 reported 실험은 약 50 GPU-hours 규모다.
- CIFAR-100과 WOS run은 매 run마다 class subset을 새로 구성하므로 `summary.csv`만 보지 말고 `sampled_superclass_sets.json`과 각 `run_config.json`도 같이 보관해야 한다.
- WOS는 raw data를 재배포하지 않는다. WOS-46985 v2를 별도로 받은 뒤 위 text file 구조로 맞춰야 한다.
- synthetic 실험은 architecture 설명과 현재 `synthetic.py`의 구현이 완전히 같지는 않다. 현재 실행 스크립트는 pre-LN ResNet-style CNN backbone을 사용한다. residual MLP 설정은 `synthetic_ver2.ipynb` 쪽과 함께 확인하는 것이 좋다.
- notebook과 Python export 사이에 default 값 차이가 일부 있다. 재현 설정을 고정하려면 실행 전에 각 파일 상단 `Config`와 생성된 `config.json`을 확인한다.
