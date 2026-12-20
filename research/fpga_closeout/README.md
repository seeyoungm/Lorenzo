# Lorenzo FPGA closeout

**한 줄 결론:** 똑같이 숫자를 맞히는 두 회로를 같은 종류의 칩에 넣어 봤더니, Lorenzo의 균형판이 더 빠른 박자로 작동할 수 있다고 설계 도구가 추정했지만, 칩 안의 자리는 오히려 더 많이 썼습니다. 따라서 “같은 속도에서 더 작은 회로”라는 목표는 달성하지 못했습니다.

| 손글씨 판별 모델 | 논리 셀 (일반 Verilog → 균형+ABC) | 예상 최대 클록 중앙값 (일반 Verilog → 균형+ABC) |
|---|---:|---:|
| Threshold (기준값으로 판정) | 3,537 → 4,025 (+13.80%) | 22.84 → 31.52 MHz (+37.99%) |
| LUT (작은 표에서 답 찾기) | 3,878 → 4,204 (+8.41%) | 22.61 → 33.55 MHz (+48.37%) |

![ECP5 logic-cell counts and estimated maximum clock](Lorenzo-FPGA-Comparison.svg)

- **예전 게이트 비교와는 기준이 다릅니다.** AND 게이트 약 64–65% 감소는 [직렬+ABC와 균형+ABC](../circuit_opt/README.md)를 비교한 수치입니다. 이 페이지의 FPGA 비교는 **일반 부호 있는 Verilog와 균형+ABC**입니다. 직렬+ABC는 동일 조건에서 합성을 끝내지 못했으므로, 그 둘의 FPGA 결과나 게이트 수와 칩 크기의 인과관계를 주장하지 않습니다.
- ECP5는 회로를 다시 설정할 수 있는 칩입니다. 논리 셀은 칩 내부에서 쓰는 자원 단위이고, 클록은 계산을 진행시키는 박자입니다. 두 버전 모두 입출력 사이에 같은 1사이클을 사용합니다. 위 속도는 실물 보드 측정이 아니라 설계 도구의 내부 경로 추정입니다.
- 네 설계를 각각 8회 배치·배선했으며, 합성 후 회로 네 개에 입력을 6,276개씩 넣어 정수 기준 모델과 대조한 25,104회에서 출력 불일치가 없었습니다. 이 검사는 전수 증명이 아닙니다. 재학습과 최종 테스트셋 평가는 하지 않았습니다.

자세한 범위·제약은 [기존 측정 보고서](CORE-REPORT.md), [측정 규칙](protocol.txt), [CSV](core-results.csv)에 있습니다.

## Reproduce

From the repository root, enter `research/fpga_closeout`. Install Linux x86-64 Yosys 0.52 with yosys-abc, nextpnr-ecp5 0.7 and the ECP5 device database, Icarus Verilog 12.0, Python 3.10+, Bash, and flock. Exact archive checksums are in `tool-packages.sha256`. In the commands below, use a separate build directory so the checked-in evidence is not overwritten.

```bash
src="$PWD"
build="$(mktemp -d)"
cp "$src"/{prepare.py,bench.v,synth-fast.sh,route-fast.sh,replay-json.sh,verify_netlist.py,core-report.py} "$build"
cp -r "$src/inputs" "$build"
cd "$build"
mkdir -p results
ln -s "$src/../.." inputs/repo
find inputs -name '*.aag.gz' -exec gzip -dk {} +
export YOSYS_DATA=/usr/share/yosys
python3 prepare.py inputs
for model in threshold lut; do
  for variant in rtl balanced; do
    bash synth-fast.sh "$model" "$variant"
    bash replay-json.sh "$model" "$variant"
    for seed in {1..8}; do bash route-fast.sh "$model" "$variant" "$seed"; done
  done
done
python3 core-report.py
```

Only the two completed arms are rerun here. The checked-in `results-fast/` contains recorded per-seed timing and utilization fields, normal-completion lines extracted from the router logs, and the four independent replay receipts. To recompute the report without rerunning tools, copy `results-fast/` and `core-report.py` to a scratch directory and run `python3 core-report.py` there. `results/input-receipt.json` records the original provenance, including the never-completed serial FPGA arm's input hashes. The generator checks model and AAG bytes against the previously published ABC receipt. No dataset or training is required.
