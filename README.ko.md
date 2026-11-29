<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <b>한국어</b> · <a href="README.ja.md">日本語</a> · <a href="README.zh.md">中文</a> · <a href="README.es.md">Español</a> · <a href="README.pt.md">Português</a></p>

# BAANDI

**재료 연구를 위한 평면파 DFT. 하나의 코드베이스에서 멀티스케일 시뮬레이션을 지향합니다.**

*BAANDI*는 **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces의 약자입니다.

BAANDI는 실험적인 오픈소스 Kohn–Sham DFT 엔진입니다. 현재 솔버는 평면파를 사용합니다. 멀티스케일 계획에는 평면파/원자궤도 결합 솔버(계획), 이미 main에 들어 있는 자기일관 implicit solvation과 고정 전위(grand-canonical) DFT, 연구 브랜치에서 개발 중인 정전기 QM/MM 및 MLIP 결합, 전문 도구와의 명시적 인터페이스가 포함됩니다. 사람, 스크립트, AI 에이전트가 타입이 지정된 인터페이스로 계산을 실행, 관찰, 제어, 검증할 수 있습니다.

## 왜 BAANDI인가?

기존 DFT 워크플로는 계산을 끝까지 돌려 하나의 원자 배치에 대한 수렴된 전자 구조를 돌려줍니다. 이 그림에는 세 가지가 빠져 있습니다.

**수렴이 전부는 아닙니다.** 수렴한 SCF가 반드시 가장 낮은 에너지의 전자 상태는 아닙니다. 초기 조건에 따라 서로 다른 자기일관 해로 갈 수 있습니다.

**계산은 단일 호출이 아니라 과정입니다.** SCF는 정체하거나 진동하거나 발산하며, 지금은 작업을 죽이고 손으로 다시 시작하는 것이 보통입니다. 실행 중인 계산은 거의 관찰할 수 없고 안전하게 바꿀 수도 없습니다.

**DFT는 점점 부품이 되어 갑니다.** 분자동역학, 기계학습 원자간 퍼텐셜, 전기화학 환경, 용매·연속체 모형에 입력을 공급하고 AI 에이전트도 이를 구동합니다. 물리적으로 일관되고 기계가 읽을 수 있는 인터페이스가 필요합니다.

개발은 네 가지 원칙을 따릅니다.

1. **현대적인 전자 구조 기반.** 물리 모형, 수치 알고리즘, 계산 백엔드를 분리한 모듈형 Rust 평면파 DFT 엔진. 정확성과 재현성이 성급한 최적화보다 우선하며, 테스트를 통과시키려고 허용오차를 완화하지 않습니다.
2. **전자 상태 지형 탐색.** 수렴한 SCF 하나로 충분하다는 가정을 넘어, 물리 모형이 허용하는 범위에서 준안정 해를 포함한 서로 다른 자기일관 상태를 찾고 비교하고 추적하는 것이 목표입니다. 전역 최소를 보장하지는 않습니다.
3. **멀티스케일 대응 인터페이스.** [결합 설계](docs/architecture/scientific-coupling.md)는 구조, 밀도, 퍼텐셜, 에너지, 도함수를 다른 방법과 주고받는 방식을 정의합니다. 연속체 용매와 고정 전위 DFT가 먼저 구현되었고(ADR 0061, 0062, main), 정전기 QM/MM과 MLIP 결합은 연구 브랜치에서 개발 중이며, 평면파-원자궤도 결합 솔버는 별도의 연구 방향입니다.
4. **관찰·제어 가능한 에이전트 친화 런타임.** 수치 핵심은 언어 모델, 네트워크, 도구 프로토콜을 모릅니다. 그 위에 타입이 지정된 과학 상태, 런타임 제어(단계 실행, 일시정지/재개, 체크포인트, 이벤트 스트림), 통합(Python/ASE, MLIP, 외부 솔버), 얇은 MCP 서버 계층을 쌓습니다. 단계 실행과 일괄 실행은 같은 수치 궤적을 유지하고, 수렴 판정은 엔진만 하며, 독립 참조 검증이 기본으로 켜져 있습니다.

## 현재 구현 범위

- 평면파 기저, 주기 경계 조건, Monkhorst–Pack k점, 시간 반전과 선택적 공간 대칭 축소
- norm-conserving 의사퍼텐셜(UPF v2 일부), LDA와 PBE
- Davidson 고유값 풀이, Broyden/단순 밀도 혼합, 기본 켜짐 고정점 검증과 에너지 감사
- 결정론적 멀티스레딩(스레드 수와 무관하게 같은 결과), Quantum ESPRESSO와의 비교 검증
- 힘, 응력, 이온/셀 완화(BFGS, FIRE, 선택적 전처리 L-BFGS), 공선 스핀과 Fermi–Dirac(검증 한계 있음), DFT-D3, RPA 구성 요소, implicit solvation과 고정 전위 DFT

## 개발 현황

BAANDI는 아직 실험 단계이며 과학적 결론에는 독립 검증이 필요합니다. 기능별 표, 한계, 검증 결과는 영어 [README](README.md#what-baandi-can-do-today)(자동 생성 표)와 [docs/INDEX.md](docs/INDEX.md)에 있으며 번역본에는 복제하지 않습니다.

## 사용법

빌드와 첫 실행(자세한 내용은 [getting-started](docs/getting-started.md)):

```sh
cargo build --release -p dft-cli   # target/release/baandi
export PSEUDO_DIR=/absolute/path/outside/repository/pseudo
python3 examples/prepare.py 01-si-gamma-lda
input=target/tmp/examples/01-si-gamma-lda/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/si
```

의사퍼텐셜은 배포하지 않습니다. [QE 라이브러리](https://www.quantum-espresso.org/pseudopotentials/)나 [PseudoDojo](https://www.pseudo-dojo.org/)에서 받으세요. 예제 01–14는 [examples/](examples/README.md)에 있습니다.

## 2026-11-30 기준 요약

- **지금 쓸 수 있는 것:** 절연체 주기계의 총에너지·고유값·전자밀도, 힘과 응력, 고정 셀 이온 완화와 셀 완화, implicit solvation과 고정 전위 DFT(지원되는 비편극 섹터), 밴드/DOS, RPA 구성 요소.
- **개발 중:** 정전기 QM/MM과 MLIP 결합(연구 브랜치, main에 없음), 평면파-원자궤도 결합 솔버, 전자 상태 탐색.
- **아직 없음:** 검증된 자성/금속 재료 정확도, DFT+U, 하이브리드 범함수, 분자동역학, 포논, GPU.
- **이온 완화:** 선택적 `precon_lbfgs`(ADR 0058, Proposed)는 dev08의 소수 사례에서 BFGS의 0.23–0.67배 평가 횟수로 0.02 eV/Å에 도달했습니다. 일반적인 가속 주장이 아닙니다.
