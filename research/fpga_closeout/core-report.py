"""Document the pre-specified product comparison if the historical serial arm stalls."""
import json,math,statistics,csv
from pathlib import Path
R=Path('results-fast')
data=[]
for model in ('threshold','lut'):
    for kind in ('rtl','balanced'):
        d=R/model/kind
        assert (d/'json-replay.log').read_text().startswith('PASS 6276 vectors;')
        rows=[]
        for seed in range(1,9):
            assert 'Program finished normally' in (d/f'seed-{seed}.log').read_text()
            j=json.loads((d/f'seed-{seed}.json').read_text())
            assert len(j['fmax'])==1
            clk=next(iter(j['fmax'].values()))
            used=j['utilization']['TRELLIS_COMB']['used']
            assert int(clk['constraint'])==25 and math.isfinite(clk['achieved']) and clk['achieved']>0
            rows.append((used,clk['achieved']))
        assert len({r[0] for r in rows})==1
        f=[r[1] for r in rows]
        data.append((model,kind,rows[0][0],statistics.median(f),min(f),max(f),sum(x>=25 for x in f)))
labels={'rtl':'일반 Verilog','balanced':'균형 + ABC'}
with Path('core-results.csv').open('w') as p:
    w=csv.writer(p);w.writerow(['model','arm','logic_cells','median_MHz','min_MHz','max_MHz','meeting_25MHz'])
    w.writerows(data)
report=['# Lorenzo: FPGA 기초 비교 (직렬 대조군 미완료)',
 '일반 부호 있는 Verilog와 균형+ABC 두 버전의 동일 ECP5 배치·배선 결과. 비교 가능한 네 회로에 각 8개 시드, 총 32건.',
 '| 모델 | 회로 | 논리 셀 | 최대 클록 중앙값 (범위), MHz | 25 MHz 도달 |',
 '|---|---|---:|---:|---:|']
for m,k,a,f,lo,hi,n in data: report.append(f'| {m} | {labels[k]} | {a:,} | {f:.2f} ({lo:.2f}–{hi:.2f}) | {n}/8 |')
for i in (0,2):
    m,_,a,f,*_=data[i]; _,_,b,g,*_=data[i+1]
    report.append(f'{m}: Verilog 대비 균형+ABC 논리 셀 {(b/a-1)*100:+.2f}%, 최대 클록 중앙값 {(g/f-1)*100:+.2f}%.')
report.extend([
 '## 판정과 한계',
 '제품 검토 기준은 두 모델 모두 일반 Verilog보다 논리 셀이 15% 이상 줄면서, 같은 사이클 수에서 최대 클록 중앙값이 떨어지지 않는 것이었다. 완료된 두 비교에서 면적 조건을 충족하지 못했다.',
 '역사적 직렬+ABC는 동일 Yosys/ABC 합성을 기한 내 마치지 못했다. 따라서 이번 결과로 직렬 대비 절감이 타깃 칩에서도 유지되는지는 결론 내리지 않는다.',
 '합성 네트리스트 4개에 6,276개 입력씩 총 25,104번 독립 재생: 정수 기준 모델과 불일치 0. 전수 증명은 아니다.',
 'ECP5 LFE5U-25F CABGA381 speed 6, OOC, 25 MHz 목표. Yosys 0.52 conventional ABC (-noabc9), nextpnr 0.7, 시드 1–8. 그래프의 MHz는 실물 측정이 아닌 내부 경로 타이밍 추정. TRELLIS_COMB에는 전용 carry 셀도 포함. 재학습·최종 테스트셋·실물 측정 없음.'])
Path('CORE-REPORT.md').write_text('\n\n'.join(report[:2])+'\n\n'+'\n'.join(report[2:8])+'\n\n'+'\n\n'.join(report[8:])+'\n')
print(Path('CORE-REPORT.md').read_text())
