# PRISM Lab 학부연구생 발표자료

동국대학교 **PRISM Lab**(지도교수: 임상수 교수님)에서 학부연구생으로 활동하며(2026.07 – 2026.12) 진행한 논문 세미나와 코드 구현 발표자료를 모아둔 저장소입니다.
주제는 **single-cell perturbation response prediction**, 즉 세포에 약물이나 유전자 조작을 가했을 때 유전자 발현이 어떻게 바뀌는지 예측하는 문제입니다.

<br>

## 📂 발표 목록

| 날짜 | 구분 | 주제 | 파일 |
| :--: | :--: | --- | --- |
| 2026.07.28 | 논문 세미나 | PRiMeFlow 논문 리뷰 | [`260728_고태현_논문세미나_PRiMeFlow_피드백반영_2.pptx`](./260728_고태현_논문세미나_PRiMeFlow_피드백반영_2.pptx) |
| 2026.08.31 | 코드 구현 (1) | PerturBench 위에 FlowMatching / PRiMeFlow 구현 | [`260831_고태현_코드구현_PRiMeFlow.pptx`](./260831_고태현_코드구현_PRiMeFlow.pptx) |
| 2026.10.01 | 코드 구현 (2) | Norman19 재현 · gene embedding · CFG sweep | [`261001_고태현_코드구현_PRiMeFlow.pptx`](./261001_고태현_코드구현_PRiMeFlow.pptx) |
| 2026.10.15 | 결과 분석 | 피드백 반영: 평가 방식 재설계 | [`261015_고태현_결과분석_피드백반영본_PRiMeFlow.pptx`](./261015_고태현_결과분석_피드백반영본_PRiMeFlow.pptx) |
| 2026.12.17 | 논문 세미나 | Chem-PerturBridge 논문 리뷰 | [`261217_고태현_논문세미나_Chem-PerturBridge_1.pptx`](./261217_고태현_논문세미나_Chem-PerturBridge_1.pptx) |

> 슬라이드마다 발표 대본이 **슬라이드 노트**에 들어 있습니다.

<br>

## 1. PRiMeFlow: 논문 리뷰부터 구현, 결과 분석까지

> **PRiMeFlow: Capturing complex expression heterogeneity in perturbation response modeling**
> Zichao Yan, …, Rory Stark (Altos Labs)

### 📖 논문 세미나 (07.28)

- **문제**: single-cell 발현은 이질성(heterogeneity)이 크고 유전자 간 의존성이 복잡합니다. 그래서 perturbation 이후의 counterfactual 반응을 예측하기가 어렵습니다.
- **배경**: PerturBench 벤치마크, Flow Matching, Conditional Flow Matching을 직관적인 그림 위주로 설명했습니다.
- **핵심 아이디어**: PCA나 foundation model의 latent space를 쓰지 않고 **gene expression space에서 바로 flow matching**을 합니다. velocity field는 **U-Net**으로 만들고, 전체를 end-to-end로 학습합니다.
- **결과**: 분포 기반 지표(MMD, DEG recall)에서 baseline보다 크게 앞섰고, ARC Virtual Cell Challenge(H1 hESC)에서 pretrain → finetune으로 확장했습니다.
- **열린 질문**: 유전자 순서에는 의미가 없는데 왜 U-Net이 잘 동작할까?

### 🛠️ 코드 구현 (08.31 → 10.01)

구현 코드: **[lamiro3/PRiMeFlow](https://github.com/lamiro3/PRiMeFlow)** · 기반 프레임워크: [altoslabs/perturbench](https://github.com/altoslabs/perturbench)

PerturBench(Hydra + PyTorch Lightning)에 새 모델을 추가하고, 기존 baseline 6종(Linear/Latent additive, Decoder-only, CPA, SAMS-VAE, Biolord)과 같은 파이프라인·같은 지표로 비교했습니다.

**구현 단계**

```
Stage 1  FlowMatching (MLP)       파이프라인 검증용 baseline
Stage 2  FlowMatching (U-Net)     velocity field를 1D U-Net(GeneUNet1D)으로 교체
Stage 3  PRiMeFlow (U-Net + CFG)  source를 noise로 고정 + condition dropout + CFG 추론
```

**주요 구현 포인트**
- `get_flow_loss`: 직선 보간 `x_t = (1−t)·x0 + t·x1`, 타깃 `x1 − x0`, `p_uncond = 0.1`로 condition dropout
- `integrate`: Euler 100 step, CFG `v = v_uncond + w·(v_cond − v_uncond)`
- `GeneUNet1D`: 이미지 U-Net을 유전자 축 기준으로 바꿈(Conv2d → Conv1d). time과 condition은 FiLM으로 주입

**겪은 문제와 해결**

| 문제 | 해결 |
| --- | --- |
| fp16 mixed precision에서 loss가 NaN으로 발산 | `precision=32` |
| 평가 때 조건당 최대 2만 개 셀을 한 번에 넣어서 mid-attention OOM 발생 | 512개씩 chunk로 나눠 적분한 뒤 concat |
| PRiMeFlow의 MMD_PCA가 baseline보다 6~17배 나쁨 | Conv1d는 모든 위치에 같은 필터를 쓰기 때문에 noise에서 출발하면 유전자를 구별하지 못함 → 논문 Eq. 3의 **learnable gene embedding**(16차원)을 입력 채널로 추가 |

**Norman19 결과 (U-Net + gene embedding)**

| 지표 | gene emb 없음 | gene emb 있음 |
| --- | :--: | :--: |
| RMSE ↓ | 0.548 | **0.066** |
| MMD PCA ↓ | 14.76 | **0.867** (baseline 1.67–3.22) |
| cos PCA ↑ | 0.135 | **0.618** |

CFG weight를 1 → 3 → 5로 올리면 top-k DEG recall은 좋아지지만(0.188 → 0.358) MMD PCA는 나빠졌습니다(0.867 → 6.08). DEG 복원과 분포 적합 사이의 trade-off를 수치로 확인했습니다.

### 📊 결과 분석: 평가 방식 재설계 (10.15)

"overall 점수가 적절하지 않다"는 피드백을 받고 평가 방식을 다시 설계했습니다.

- **기존 방식의 문제**: 지표마다 정규화가 달라 의도하지 않은 가중치가 생겼고, 비교하는 모델 집합이 바뀌면 점수와 순위도 바뀌었고, 성격이 다른 지표를 하나로 합쳐 trade-off가 가려졌습니다.
- **새 방식**: 지표마다 순위를 매긴 뒤 **4개 축**(Accuracy / Specificity / DEG recall / Distribution)으로 묶어 평균 순위를 냅니다. overall 점수는 만들지 않습니다.
- **비교 집합 분리**: baseline 6개 + PRiMeFlow 1개의 메인 비교, 그리고 PRiMeFlow 변형 4개끼리의 ablation을 따로 봅니다.
- **결론**: PRiMeFlow는 **DEG recall과 Distribution에서 1위**, Accuracy는 중간, **Specificity는 최하위**였습니다. 다음 개선 목표는 Specificity입니다.

<br>

## 2. Chem-PerturBridge (12.17)

> **Chem-PerturBridge (CPB): A harmonized compendium of small molecule perturbation transcriptomic effects**
> Artur Szalata\*, Olga Novitskaia\*, …, Fabian J. Theis† · arXiv:2605.31522v2 (2026)

- **문제**: 약물 perturbation 데이터는 이미 많지만 측정 방식(L1000, DRUG-seq, scRNA-seq, bulk 등)마다 측정 유전자, 용량 단위, 전처리가 달라 서로 비교할 수 없었습니다.
- **방법**: 8종 assay, 약 37k 화합물, 136개 cellular context, 125만 샘플을 ID·단위 통일과 **하나의 limma 파이프라인**으로 정리했습니다. 이후 데이터셋 간 같은 조건 76,717쌍을 매칭했습니다.
- **Q1. 같은 약·같은 세포면 데이터셋이 달라도 결과가 같은가?**
  → 변화의 **방향**은 약 90% 일치하지만 **크기 순서**는 잘 맞지 않습니다. 같은 데이터셋 안의 반복 실험끼리도 크기 순서는 맞지 않았습니다.
- **Q2. 모아서 학습하면 처음 보는 약의 예측이 좋아지는가?**
  → **조금** 좋아집니다(OP3 Spearman 0.253 → 0.275, 11개 데이터셋 중 4개에서 유의미한 개선).

<br>

## 🔗 참고

- PRiMeFlow 구현 코드: https://github.com/lamiro3/PRiMeFlow
- PerturBench: https://github.com/altoslabs/perturbench

<br>

## 👤 Author

**고태현 (Ko Taehyeon)**
동국대학교 AI융합학부 · PRISM Lab 학부연구생 (2026.07 – 2026.12)
📧 lamiro3@dgu.ac.kr · 🐙 [github.com/lamiro3](https://github.com/lamiro3)
