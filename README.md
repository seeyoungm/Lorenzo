# Lorenzo

Lorenzo는 **논리 회로로 컴파일되는 초소형 신경망**을 설계하는 연구 프로젝트입니다. Lorenzo가 모델을 학습하고 AIG로 내보내면, [MathDiscoveryAI](https://github.com/seeyoungm/MathDiscoveryAI)가 같은 답을 내는 더 작은 회로를 찾는 것이 목표입니다. 장기 목표는 FPGA와 영지식 증명(ZK)입니다.

## 현재: 변환기와 손글씨 회로 실험

이진 임계값 뉴런과 LUT 뉴런으로 이루어진 작은 정수 모델을 ASCII AIGER 회로로 내보낼 수 있습니다. 입력이 8비트 이하인 회로는 모든 입력을 재생해 변환을 검증할 수 있습니다. 8×8 손글씨 이진·LUT 모델을 CPU에서 학습하고 회로로 내보냈습니다. 검증셋에서 12개 변환 회로의 출력이 모델과 일치했습니다. 출력 점수를 병렬로 합하는 방식은 LUT 회로에서 AND 35,892개를 27,790개로 줄였습니다. 최종 테스트셋은 열지 않았으며 FPGA·ZK 성능은 아직 측정하지 않았습니다.

```sh
python -m lorenzo_circuit export examples/threshold-lut.json --output /tmp/lorenzo-demo
python -m unittest discover -s tests -v
```

- [연동 규격과 검증 방법](docs/circuit-v0.md)
- [손글씨 학습 실험](research/digits/README.md)
- [MathDiscoveryAI 및 ABC 회로 비교](research/circuit_opt/README.md)

## 검증 원칙

추천은 후보를 줄이는 데만 씁니다. 실제로 학습하고 변환한 뒤 정확도와 회로 비용을 함께 측정합니다. 회로 최적화는 원래 회로와 출력이 같다고 검증된 경우에만 채택합니다. AND 개수는 논리 회로 지표이며 FPGA나 ZK의 실측 비용과는 구분합니다.

## 이전 방향: Lorenzo Forge

범용 AutoML/NAS 기반 신규 릴리스는 종료했습니다. [Forge 코드와 기존 모델 카드](lorenzo_forge/)는 이동하거나 삭제하지 않았습니다. [이전 릴리스 카탈로그와 재현 방법](https://github.com/seeyoungm/Lorenzo/blob/acc5ee6666b420eaf65ffb07bc0067f915a30e23/README.md)은 보존한 Git 스냅샷에서 볼 수 있습니다.
