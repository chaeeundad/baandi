<p align="center"><img src="docs/img/development-status.svg" alt="개발 중이며 아직 안정 버전이 아닙니다."></p>

<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <b>한국어</b> · <a href="README.ja.md">日本語</a> · <a href="README.zh.md">中文</a> · <a href="README.es.md">Español</a> · <a href="README.pt.md">Português</a></p>

# BAANDI

![카테고리별 로드맵 진행률](https://raw.githubusercontent.com/chaeeundad/baandi/roadmap-progress/progress-ko.svg)

진행 바는 현재 로드맵의 머지 완료 항목 수를 나타내며, 투입 시간이나 출시 준비도는 뜻하지 않습니다. [마일스톤 목록과 근거](https://github.com/chaeeundad/baandi/blob/roadmap-progress/ROADMAP-SNAPSHOT.md).

**BAANDI(반디)는 Rust로 작성한 오픈소스 전자구조 계산 엔진입니다.** 이름은 *Bridging Agents And Numerical Density-functional Interfaces*에서 왔습니다. 평면파 Kohn–Sham DFT로 출발했지만, 하나의 코드베이스를 중심으로 여러 계산 방법을 연결하고, AI 시대에 과학 소프트웨어를 어떻게 만들고 검증할 수 있는지 알아보려는 프로젝트이기도 합니다.

## 왜 반디를 만드는가?

Quantum ESPRESSO, VASP, ABINIT, CP2K, SIESTA, LAMMPS처럼 오랫동안 연구자들이 함께 만들어 온 훌륭한 코드가 있습니다. 이 소프트웨어들이 부족해서 반디를 시작한 것은 아닙니다. AI의 등장으로 **소프트웨어를 만드는 방식과 사용하는 방식이 동시에 바뀌고 있다**는 데 주목했습니다.

예를 들어 전극과 전해질의 계면을 연구한다고 가정해 보겠습니다. 표면에서 전하가 어떻게 이동하는지 보려면 DFT가 필요하지만, 전해질의 움직임을 보려면 분자동역학이 필요합니다. 시스템이 크다면 머신러닝 원자간 포텐셜(MLIP)을 쓸 수도 있고, 전극 전위를 고정하거나 용매의 영향을 포함하려면 별도의 물리 모델이 필요합니다. 정작 과학적 질문을 풀기 전에 입력과 출력을 변환하고, 단위와 물리량의 정의를 맞추고, 서로 다른 계산이 물리적으로 일관되는지 확인해야 합니다.

**AI 덕분에 구현 비용이 낮아진다면, 그동안 연결하기 어려웠던 방법을 엮어 새로운 과학적 질문을 검증해 볼 수 있지 않을까요?** 반디는 이 질문에서 출발했습니다. 이미 잘 검증된 외부 엔진은 명확한 인터페이스로 연결하고, 더 긴밀한 결합이 필요한 부분은 내부에 통합하는 방향을 택했습니다.

## 반디가 추구하는 네 가지 방향

1. **현대적인 전자구조 계산 엔진.** Hamiltonian 구성, 고유값 풀이, 밀도 갱신과 SCF는 명시적인 수치 알고리즘으로 수행합니다. AI는 엔진을 개발하고 사용하는 데 참여하지만 물리 계산을 대신하지 않습니다. 기반은 평면파 DFT입니다. 혼합 기저에서는 셀 전체에 평면파를 두고 선택된 원자에 국소 궤도를 보태는 접근을 탐구합니다. 공간을 둘로 잘라 서로 다른 계산을 하는 것과는 다릅니다. RPA와 cRPA도 더 높은 수준의 전자 상관과 차폐를 다루기 위한 연구 방향입니다.
2. **전자 상태 공간의 탐색.** SCF가 수렴했다는 건 자기일관적인 전자밀도를 하나 찾았다는 뜻이지, 가장 낮은 에너지 상태를 찾았다는 뜻은 아닙니다. 자성체나 전이금속 화합물은 초기 밀도, 자기모멘트, 궤도 점유에 따라 서로 다른 해로 갈 수 있습니다. 여러 초기 조건에서 얻은 해를 비교하고, 구조나 계산 조건을 바꿀 때 전자 상태가 어떻게 이어지는지 추적하고자 합니다. 전역 최저 상태를 항상 찾겠다는 약속은 아닙니다.
3. **하나의 코드베이스를 중심으로 한 멀티스케일 계산.** 용매를 연속체로 다루는 implicit solvation, 전자 수 대신 전자 화학 퍼텐셜을 고정하는 grand-canonical DFT, 전자구조와 고전적 환경을 잇는 QM/MM과 DFT-CES 계열, 큰 계를 위한 MLIP에 각각 역할이 있습니다. [결합 설계](docs/architecture/scientific-coupling.md)는 이 방법들이 어떤 데이터와 물리량을 교환해야 하는지 다룹니다. 이 목록이 모든 조합의 지원을 뜻하지는 않습니다.
4. **에이전트가 사용할 수 있는 계산 환경.** 에이전트가 로그 문자열을 보고 계산 상태를 추측하는 대신, 엔진이 단위와 스키마가 명시된 데이터를 제공하도록 설계합니다. 수치 코어, 과학적 상태, 실행 제어, 외부 엔진 연동, 에이전트 인터페이스를 구분합니다. SCF 수렴은 에이전트가 아니라 수치 엔진이 판정합니다. 에이전트가 계산에 개입하더라도 허용된 시점과 범위 안에서만 가능하고, 변경은 추적할 수 있어야 합니다.

가령 **“TiO<sub>2</sub> 표면에서 메탄의 흡착과 활성화에 유리한 구조와 전자 상태는 무엇인가?”**라고 물어볼 수 있습니다. 에이전트가 여러 표면과 흡착 위치를 준비하고, 초기 전자 상태를 바꿔 계산한 뒤, 결함이나 용매를 포함한 추가 실험을 제안하는 모습을 생각하고 있습니다. 연구자는 입력 파일보다 질문과 결과 해석에 더 집중할 수 있겠지요. 아직 완전한 자율 연구 워크플로를 제공한다는 뜻은 아닙니다. 실제 구현과 검증 범위는 아래 개발 현황을 참고하세요.

## 왜 Rust인가?

처음부터 Rust로 DFT를 만드는 것이 목적이었던 건 아닙니다. 전산재료과학에 필요한 여러 방법을 한 곳에 연결하고 싶었고, **AI 코딩 에이전트와 작업하는 데 맞는 언어**로 Rust를 골랐습니다. 타입으로 에너지·밀도·전하처럼 다른 물리량을 구분할 수 있고, 안전한 Rust의 메모리 규칙과 컴파일러 메시지는 에이전트가 코드를 고칠 때도 명확한 피드백이 됩니다. 물리 모델과 수치 알고리즘, 외부 백엔드를 분리하기에도 좋습니다. 물론 컴파일이 된다는 사실은 물리가 맞다는 증거가 아닙니다.

## 모든 구현을 AI가 작성하면, 무엇을 믿어야 하는가?

반디의 실제 구현은 프로젝트 초기부터 AI 코딩 에이전트가 작성해 왔습니다. 인간은 풀 문제와 물리 모델, 허용 오차와 성능 목표를 정하고, 결과를 해석하며 변경을 받아들일지 판단합니다. 에이전트는 문헌과 알고리즘을 조사하고, 구현과 테스트를 작성하고, 실패 원인과 한계를 보고합니다. **인간은 무엇이 올바른 결과인지 정의하고, AI는 그 조건을 만족하는 구현을 탐색합니다.**

이 방식을 **AI-native Verification-Driven Development(검증 주도 개발)**라고 부릅니다. 모든 변경이 엄격한 test-first를 따른다는 뜻은 아닙니다. 보통의 회귀 테스트만으로는 과학 소프트웨어를 검증하기 어렵습니다. 구현과 테스트를 같은 에이전트가 쓰면 둘 다 같은 잘못된 가정을 공유할 수 있기 때문입니다. 그래서 서로 다른 다섯 종류의 증거를 함께 보고, 어느 하나가 다른 것을 대신한다고 보지 않습니다.

- **소프트웨어 동작:** 회귀·통합 테스트와 실패해야 하는 입력의 재현
- **수치 결과:** 같은 구조·조건에서 Quantum ESPRESSO 등 독립 코드와 비교
- **수학적 관계:** 가정과 적용 범위를 명시한 [Lean 4 증명](docs/research/extensible-dft/formal-verification-map.md)
- **물리적 일관성:** 힘과 에너지 미분, 응력과 셀 변형, 대칭성과 보존 관계 등을 대조
- **성능:** 같은 정확도와 계산 자원에서 재현 가능한 wall time 비교

Lean 증명은 정리의 가정 아래에서 성립합니다. 실제 Rust 경로와 수식의 일치, 부동소수점 오차, 모델의 물리적 적용 범위는 별도로 검증합니다. 참조 코드와 일치한 결과도 비교한 조건에 대한 근거이지 모든 재료에서 맞는다는 증거는 아닙니다. 성능 역시 더 빠르다는 목표와 같은 조건에서 확인된 결과를 구분합니다.

AI가 빠르게 작성하는 코드에는 중복, 기술 부채, 숨은 수치 오류와 책임 소재 같은 문제가 따릅니다. 반디가 이 문제들을 이미 해결했다고 생각하지는 않습니다. 코드가 늘어난 양보다 **다른 사람이 재현할 수 있는 참조 계산, 명시적인 수학적 명세, 실패 사례와 반례**가 얼마나 남는지가 더 중요한 이유입니다.

## 함께 검증하고 싶은 것

반디는 기존 코드를 대체하기보다, 축적된 성과 위에서 또 하나의 연구 도구를 만들고자 합니다. 코드를 직접 작성하거나 AI 에이전트와 함께 참여해도 좋습니다. 새 물리 모델을 제안하거나, 특정 재료의 입력과 검증 데이터를 제공하거나, 독립 코드와 비교하거나, 틀리는 사례를 알려주는 것만으로도 의미 있는 기여입니다. 누가 구현했든 필요한 검증 기준은 같습니다.

AI가 구현 비용 때문에 시도하지 못했던 과학적 아이디어를 실제로 검증하게 해 줄 수 있을까요? 말이나 전망보다 동작하는 코드와 재현 가능한 결과로 답을 찾아보고 싶습니다. [프로젝트를 시작한 이유와 장기 목표를 담은 소개 전문](docs/baandi-introduction.ko.md).

## 개발 현황

BAANDI는 여전히 실험 단계이며, 과학적 결론을 내리려면 독립적인 검증이 필요합니다. 실리콘 절연체 워크플로 외에도, 검증이 제한된 공선(collinear) 스핀, Fermi–Dirac 점유, 힘/응력, 비편극 고정 점유 완화를 구현하고 있습니다. 자유 자기모멘트 PBE는 아직 자격을 갖추지 못했고 strict-oracle 대체 경로를 사용합니다.

최근 작업, 2026-11-26부터 2026-12-13까지(자세한 내용은 아래 표와 연결된 ADR에 있음):

- **RPA와 cRPA.** 많은 밴드의 NSCF(R1, [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md)), 유전 행렬(R2, [ADR 0054](docs/decisions/0054-response-chi0-conventions.md)), ACFDT–RPA 상관 에너지(R3, [ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md))는 dev08에서 Quantum ESPRESSO, Yambo, ABINIT를 실제로 돌린 비교를 거쳐 채택되었습니다(결과는 아래). R4 단계에서는 `baandi subspace`(원자궤도 사영, [ADR 0059](docs/decisions/0059-subspace-atomic-projection.md)), `baandi wannier-export`(Wannier90 파일과 게이지 가져오기, [ADR 0060](docs/decisions/0060-wannier90-file-interface.md)), `baandi crpa`(Madelung q = 0 head를 쓰는 constrained RPA 1차분, [ADR 0063](docs/decisions/0063-crpa-conventions.md))가 추가되었고, Fermi–Dirac 점유의 금속도 지원합니다. R4에는 SrVO3의 RESPACK 비교가 있습니다. QE `projwfc.x`와 Wannier90의 투영 및 게이지 규약은 별도로 확인하세요.
- **완화.** 이온 완화의 종료 조건은 원자 힘의 노름이고 FIRE는 ASE 단위를 씁니다([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)). 완화 안에서의 기본 SCF 임계값은 힘 허용오차에 연동됩니다([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md)). 선택적으로 켜는 전처리 L-BFGS인 `method = "precon_lbfgs"`([ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md), Proposed)는 dev08 벤치마크 사례 대부분에서 BFGS보다 적은 계산 횟수로 끝났습니다(현황 표 참고). 대칭 시작 검사는 이제 잘린(clipped) 대칭 원자 시작점을 거부하지 않습니다.
- **Implicit solvation, grand-canonical DFT, QM/MM / DFT-CES(2) embedding(Tracks B and C).** 확장형 DFT 프로그램([결정 기록](docs/research/extensible-dft/decision-log.md))은 자기일관 implicit solvation([ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md), 2026-11-29), 고정 전위 grand-canonical DFT([ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md), 2026-11-30), 그리고 주기적 정전기 QM/MM, DFT-CES(2) 3D 격자 결합, 뺄셈식 QM/MLIP([ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md), 2026-11-30)을 main에 병합했으며, 각각 `formal/` 아래에 Lean 4 증명이 있습니다(공리 검사를 거친 명제 총 80개, [형식 검증 지도](docs/research/extensible-dft/formal-verification-map.md)). 선택형 평면파/원자궤도 혼합 솔버(Track A)도 main에 있습니다. 지원 범위는 로드맵을 참고하세요.
- **사용 편의성.** 진입점이 하나입니다. `baandi`는 `input.toml`의 `[task]`가 고른 작업을 실행하고, `progress.jsonl` 스트림을 쓰며, `baandi watch`는 실행 중이거나 끝난 작업을 보여 줍니다([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md), Proposed). 입력에는 간결한 `[structure]` 표를 쓰거나 POSCAR나 extended XYZ 파일을 바로 쓸 수 있습니다. DFT-D3 분산 보정([ADR 0048](docs/decisions/0048-dftd3-dispersion.md))은 선택적 빌드 기능입니다.
- **속도와 일반성.** 가속된 reference 경로는 이제 k점 메시, 스핀, Fermi–Dirac 계산까지 다룹니다(MPI에서의 k점 풀, 전체 결정 군을 쓰는 점별 k 축소, 더 빠른 힘과 응력, 기본으로 켜진 검증 예측기). 측정된 효과는 [docs/performance/](docs/performance/)와 현황 표를 보세요. Materials Project 캠페인에서 29개 구조를 Quantum ESPRESSO 7.6과 비교했습니다(결과는 아래).

빌드 방법, 예제 입력, CLI 실행 방법, Quantum ESPRESSO 비교를 재현하는 방법은 [docs/getting-started.md](docs/getting-started.md)에 있고, 전체 문서 지도는 [docs/INDEX.md](docs/INDEX.md)입니다.

## 사용법

고정된 Rust 툴체인으로 빌드합니다([사전 준비](docs/getting-started.md) 참고).

```sh
cargo build --release -p dft-cli   # builds target/release/baandi
# Optional, with a configured MPI toolchain:
# cargo build --release -p dft-cli --features mpi
# Optional, with Intel MKL on supported Linux x86_64 hosts:
# cargo build --release -p dft-cli --features mkl
export PSEUDO_DIR=/absolute/path/outside/repository/pseudo
# First obtain Si.pz-vbc.UPF as described in example 01.
python3 examples/prepare.py 01-si-gamma-lda
input=target/tmp/examples/01-si-gamma-lda/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/si
```

가장 작은 실행은 `results.json`(에너지, 고유값, 수렴 정보, 출처 기록),
`density.bin`, `density.json`을 씁니다. 종료 상태와 검증 결과를 확인하세요.
종료 코드 3은 반복 예산이 바닥났다는 뜻입니다. 기존의 일반 실행 출력은 덮어씁니다.
실제 계산용 드라이버는 Reference이고, strict oracle은 명시적으로 쓰는 검증 도구입니다.

`baandi`는 하나의 프로그램입니다([CLI](docs/cli.md#running-and-monitoring), ADR 0053). `input.toml`이 있는
디렉터리에서 그냥 `baandi`(또는 `baandi FILE.toml` / `baandi -i FILE.toml`)를 실행하면 `[task]` 표가 고른 작업(`scf`, `relax`,
`cell-relax`, `bands`, `dos`, `nscf`, `dielectric`, `rpa`, `subspace`, `wannier-export`, `crpa`, `md`, `phonon`, `transport`, `workflow`, `negf-poisson-3d-model`, `negf`)을 실행합니다.
위의 하위 명령은 별칭으로 계속 쓸 수 있습니다. 모든 작업은 `progress.jsonl`을 쓰고,
`baandi watch [DIR]`는 실시간 또는 최종 상태를 보여 줍니다(`--plain`은 텍스트 보기).
구조는 `[system]`으로, 간결한 `[structure]` 표로, 또는 실행 파일이 직접 읽는
POSCAR나 extended XYZ 파일로 줄 수 있습니다(`[structure] file = "POSCAR"`, 예제 15).

알맞은 NC UPF v2 파일을 [QE 라이브러리](https://www.quantum-espresso.org/pseudopotentials/)
나 [PseudoDojo](https://www.pseudo-dojo.org/)에서 받아 쓰세요. 각 튜토리얼에 필요한 파일과 한계가 적혀 있습니다.
의사퍼텐셜은 배포하지 않습니다. `PSEUDO_DIR`은 준비용 도우미 스크립트가 쓰는 것이고
CLI는 쓰지 않습니다. TOML 경로는 명시적으로 적어야 하며 환경 변수를 펼치지 않습니다.
[UPF 지원](docs/upf-support.md), [MPI](docs/wiki/mpi.md), [MKL 설정](docs/howto-mkl.md)을 보세요.

| 예제 | 워크플로 |
| --- | --- |
| [01-si-gamma-lda](examples/01-si-gamma-lda/) | Si Gamma LDA 에너지와 고유값 |
| [02-si-kmesh](examples/02-si-kmesh/) | 대칭을 쓰는 Si Monkhorst–Pack 메시 |
| [03-si-pbe](examples/03-si-pbe/) | Si PBE와 NLCC |
| [04-bands-dos](examples/04-bands-dos/) | 밴드 경로와 상태 밀도 |
| [05-al-metal-fd](examples/05-al-metal-fd/) | Fermi–Dirac 점유를 쓰는 Al 금속 |
| [06-fe-spin](examples/06-fe-spin/) | 자기모멘트를 고정한 Fe 공선 스핀 |
| [07-forces-relax](examples/07-forces-relax/) | 변위된 Si8의 힘, 응력, 이온 완화 |
| [08-cell-relax](examples/08-cell-relax/) | Si 가변 셀 완화 |
| [09-checkpoint-restart](examples/09-checkpoint-restart/) | map 경계 체크포인트와 재시작 |
| [10-observe](examples/10-observe/) | SCF 이벤트 스트림 관찰 |
| [11-python](examples/11-python/) | Python 일괄 실행, 힘, 단계별 API |
| [12-mpi](examples/12-mpi/) | 같은 Si 입력으로 MPI 실행 |
| [13-strict-oracle](examples/13-strict-oracle/) | 검증용 strict oracle |
| [14-structure-file](examples/14-structure-file/) | 구조 파일이나 Materials Project id를 입력으로 변환(`baandi-convert`) |
| [15-poscar-input](examples/15-poscar-input/) | 실행 파일이 직접 읽는 POSCAR, selective dynamics를 완화 제약으로 사용 |
| [16-implicit-solvation](examples/16-implicit-solvation/) | 암시적 물 속 H2O(일반화 Poisson / VASPsol, ADR 0061) |
| [17-grand-canonical-dft](examples/17-grand-canonical-dft/) | LPB 수용액 내 고정 화학 퍼텐셜에서의 O2 grand-canonical DFT(ADR 0062) |
| [18-qmmm-embedding](examples/18-qmmm-embedding/) | 분포(smeared) 및 점 MM 전하를 쓰는 H2O 주기적 정전기 QM/MM(ADR 0064) |
| [19-dft-ces-and-qmmlip](examples/19-dft-ces-and-qmmlip/) | H2O DFT-CES(2) 3D 격자 결합, 정전기 퍼텐셜 cube 내보내기 및 뺄셈식 QM/MLIP(ADR 0064) |
| [20-workflow-bands-dos](examples/20-workflow-bands-dos/) | 검증된 SCF 결과를 밴드와 DOS에 공유 |
| [21-negf-poisson-3d-model](examples/21-negf-poisson-3d-model/) | UPF 없이 실행하는 자기일관 3D Hartree 강결합 모델 |

명령과 출력은 [예제](examples/README.md)를 참고하세요. 수렴과 재료별 정확도는 별도로 확인하세요.
[Python](examples/11-python/)은 `baandi-py` 바인딩을 쓰고, [MCP](crates/baandi-mcp/README.md)는
호스트에 내장되는 도구 어댑터이며 입력을 읽는 독립 실행 파일은 없습니다.
자세한 내용은 [시작하기](docs/getting-started.md), [CLI](docs/cli.md), [사용자 안내서](docs/user/)를 보세요.

<!-- translated-status:begin -->

<a id="what-baandi-can-do-today"></a>
## BAANDI로 지금 할 수 있는 것

> 이 절은 [README.md](README.md)의 자동 생성 영어 절(`scripts/make_readme_figures.py`가 생성)을 번역한 사본으로, 2026-12-28에 기준 커밋 6f8811af에서 만들었습니다. 숫자나 표현이 다르면 영어 [README.md](README.md)가 기준입니다.

2026-12-28 기준 현황으로, 실제로 계산을 돌리는 사람을 위해 썼습니다. 출처: `docs/feature-status.json`(이 절은 `scripts/make_readme_figures.py`가 생성합니다).

**지금 쓸 수 있는 것:** LDA나 PBE로, Gamma 또는 k 메시에서 절연성 주기계의 총에너지, 고유값, 전자 밀도. 재현 가능한 실행: 결과 파일에 해시, 옵션, 에너지 감사가 담깁니다. 비편극 고정 점유 계의 고정 셀 이온 완화(선택적으로 켜는 전처리 L-BFGS 최적화기 포함). 지원되는 비편극 PBE/LDA 영역에서의 implicit 용매, 고정 전위(grand-canonical), 정전기 QM/MM, DFT-CES(2) 계산. 실험적 응답 워크플로: 많은 밴드의 NSCF, 시험한 설정에서의 유전 상수와 RPA 상관 에너지, Wannier90 파일 교환을 포함한 국소 궤도 사영.

**아직 안 되는 것:** 자성·금속 재료의 일반적 정확도, 범용 DFT+U 또는 cRPA 매개변수, 스핀 또는 유한 온도 완화, 하이브리드 범함수. 스핀, NLCC, Fermi–Dirac 검증은 제한적입니다.

**속도:** 현재 시간 관련 주장은 docs/performance/comparison-rules.md와 docs/performance/qe-vs-baandi-current.md에 있는, 날짜가 붙은 같은 병렬 모델끼리의 표와 조건을 맞춘 측정 절차를 따릅니다. 2026-11-05 전달 자료는 이전 구현을 다룬 것이며 현재 reference 드라이버의 성능이 아닙니다. Real-Gamma 경로와 MPI 경로가 구현되어 있습니다. 최신 dev08 스냅숏, MPI 8 rank 대 QE MPI 8 rank, 각 한 번 실행(2026-11-26, [시도 기록 대장](docs/performance/attempts-ledger.md)): BAANDI 벽시계 시간을 QE 벽시계 시간으로 나눈 값이 검증을 끈 상태에서 1.06x(si64)와 1.09x(si128), 검증을 켠 상태에서 1.49x와 1.40x입니다. 목표는 검증을 끈 상태에서 0.90x입니다.

### 지금 되는 것

| 분야 | 기능 | 비고 |
|---|---|---|
| 물리 | 평면파 Kohn-Sham DFT | 주기계 NC 평면파 Kohn–Sham DFT. 비편극 및 지원되는 공선 영역이며, 점유/XC 한계는 문서화되어 있습니다. |
| 물리 | LDA(Perdew-Zunger)와 PBE(GGA) | PBE는 xcx 라이브러리에서 가져오며, 같은 의사퍼텐셜로 QE와 비교 시험했습니다. |
| 물리 | 고정 점유 절연체 | 고정 점유에는 샘플링된 밴드 갭이 필요합니다. 부분 점유에는 별도의 Fermi-Dirac 옵션을 쓰세요. |
| k점 | Gamma, Monkhorst-Pack 격자(이동 여부 무관), 명시적 k 목록 | 시간 반전과 선택적으로 켜는 결정 대칭 축소. 모형, 메시, FFT 격자를 보존하는 연산만 씁니다. [근거](tests/reference/symmetry/evidence.json). |
| SCF | Broyden/단순 밀도 혼합과 reference Davidson | Broyden/단순 밀도 혼합과 reference Davidson. beta 0.7/history 8, 임계값 5e-9 Ha, 검증은 기본으로 켜짐. StrictOracle은 명시적 검증 경로이자 임시 G4D 대체 경로입니다. 검증된 standard 결과는 strict 인증을 받은 것이 아닙니다. 2026-11-29부터 검증 단계는 기본으로 응답 예측기를 씁니다(GV1. dev08 A/B: 검증 실패 시도 10 -> 2, 벽시계 시간 중앙값 비율 0.986). |
| 입력 | TOML 파일 하나. 단위(Ha, Ry, eV, Angstrom, Bohr, ...)와 1/4 또는 5.43/2 Angstrom 같은 수식 | 잘못된 입력은 문제가 있는 키 경로와 함께 거부됩니다. |
| 출력 | results.json(에너지, 고유값, 수렴 이력, 출처 기록)과 전자 밀도(바이너리 + 메타데이터) | 모든 실행이 입력과 의사퍼텐셜의 해시를 기록합니다. |
| 속도 | 스레드 예산과 결정론성 | 스레드 예산은 [scf] threads = N(기본값 1). 같은 빌드/백엔드에서의 결정론성은 MPI rank 수에 따른 정확도와 따로 확인합니다. Reference k/스핀/FD 작업은 MPI에서 분산됩니다. |
| 검증 | 실리콘에서 Quantum ESPRESSO 7.6과 일치(에너지, 고유값, k 격자, PBE) | 아래 검증 결과 참고. 지금까지는 셀 하나와 의사퍼텐셜 하나뿐입니다. |
| 출력 | 밴드 구조와 상태 밀도(CSV, SVG 그림, QE/VASP 형식 파일) | `bands`와 `dos` 하위 명령: CSV, SVG, QE 및 VASP 형식 파일. 밀도를 고정한 비자기일관 계산이며, 저장소 테스트로 확인합니다. |
| 출력 | 전자 밀도, ELF, 퍼텐셜을 cube, XSF, CHGCAR, VTK 파일로 | Cube, XSF, CHGCAR, VTK 출력기. VESTA, VMD, ParaView 같은 뷰어에서 열립니다. 테스트에서 형식 명세와 대조해 확인합니다. |
| 견고성 | Reference 수렴과 예전의 buffer-band 회복 | Reference 수렴은 Davidson Ritz 변화 일정, Broyden 혼합, 독립 검증을 씁니다. 예전의 buffer-band 회복은 oracle 근거 자료이며 실제 계산용 조정 방법이 아닙니다. |
| 사용 편의성 | 입력 사전 점검: 원소 대 의사퍼텐셜, SCF 설정, 무엇을 계산할지 쉬운 말로 요약 | `validate`가 원소 대 의사퍼텐셜과 SCF 설정을 확인하고 쉬운 말 요약을 출력합니다. SCF는 돌리지 않습니다. |
| 속도 | 컴파일 시점에 고르는, FFT와 행렬곱용 선택적 Intel MKL 백엔드 | 선택적 Intel MKL FFT/행렬 백엔드가 컴파일 시점 기능 뒤에 구현되어 있으며, 기본 빌드는 순수 Rust입니다. 전체 측정과 그 한계는 날짜가 붙은 같은 모델끼리의 dev08 표를 보세요. |
| 속도 | 선택적으로 켜는 reference RMM, reference ladder, 단순/TF 전처리 | Reference RMM과 reference ladder는 따로 떨어진, 선택적으로 켜는 알고리즘으로 남아 있으며, reference 전처리는 단순 또는 TF입니다. 채택된 reference 되돌리기 분기와 기각된 실험은 D3에 따라 정리되었고, 남아 있는 선택지는 현재 스위치 목록에 있습니다. |
| 런타임 | Reference 런타임, checkpoint v2, Python/ASE, 호스트 내장형 MCP | Reference 스테퍼/런타임, 관찰 및 감독형 CLI, checkpoint v2, Python 단계 실행, 호스트 내장형 MCP가 문서화된 한계와 함께 구현되어 있습니다. Legacy 예산 회복 근거는 예전 자료로 남아 있고, reference 예산 연장 회복은 지원하지 않습니다. 수치 핵심부에는 LLM/네트워크 의존성이 없습니다. |
| 입력 | 라이선스와 SHA-256 검사를 하는 오프라인 의사퍼텐셜 목록 | `pseudo` 하위 명령. 의사퍼텐셜 파일은 저장소에 절대 포함되지 않습니다. |
| 물리 | Fermi-Dirac 점유와 화학 퍼텐셜 | 지원되는 비편극/공선 모형에 대한 Fermi–Dirac 점유와 화학 퍼텐셜. 검증은 제한적이며 빈 밴드 검사가 있습니다. Reference 고정 cutoff 전자 스테퍼는 정확한 checkpoint v2를 지원합니다. warm 가져오기와 legacy v1 FD 재시작은 여전히 불가합니다. 자유 자기모멘트 PBE는 G4D oracle 대체 경로를 씁니다. 해석적 합성 oracle과 Al 간이 실행이 있고, QE 금속 비교는 없습니다. [근거](tests/reference/occupations/summary.json). |
| 물리 | 업/다운 전자 수를 고정한 공선 스핀 | LDA-PW와 PBE. 합성 해석해 oracle과 자기모멘트가 없는 경우의 oracle. 검증된 자성 재료 바닥 상태는 없으며, 비공선과 스핀-궤도는 여전히 불가합니다. [근거](crates/dft-engine/tests/collinear-evidence.json). |
| 물리 | Grimme DFT-D3 분산 보정(BJ와 zero damping) | 선택적 빌드(`--features dftd3`)로, 실행 시점에 공식 simple-dftd3 1.7.0 라이브러리를 불러옵니다. SCF 후에 에너지, 힘, 응력, 완화에 더해집니다. s-dftd3 프로그램과 1e-16 Ha까지, 유한 차분과 1e-10 Ha/Bohr까지 일치합니다. QE vdw_corr='dft-d3'와의 비교는 대기 중. [ADR](docs/decisions/0048-dftd3-dispersion.md). |
| 물리 | 비선형 core 보정과 PseudoDojo NC 파일 지원 | 독립적인 헤더 검사와 합성 NLCC oracle. Si/MgO 벌크 간이 실행, QE와의 비교는 대기 중. 데이터셋은 아직 자격을 갖추지 못했으며, ultrasoft와 PAW 파일은 별도 항목에 정리되어 있습니다. [근거](tests/reference/datasets/p13c-status.json). |
| 물리 | 원자 힘 | NC LDA/PBE, NLCC, 고정 스핀과 Fermi-Dirac. 검증된 standard 상태(기본) 또는 strict 인증 상태에서 계산. 에너지 유한 차분과 독립적인 스칼라 검사. 이 검증 사례는 QE와 아직 비교하지 않았습니다. [근거](tests/reference/forces/manifest.json). |
| 물리 | 공간군 대칭(k점 축소, 밀도 대칭화) | 선택적으로 켜는 k점 축소와 밀도 대칭화. 전체/축소, 스핀, 유한 온도 검사. 자성 스핀 교환은 미지원, QE와의 비교는 대기 중. [근거](tests/reference/symmetry/evidence.json). |
| 응답 | 많은 밴드의 NSCF, 유전 응답, ACFDT–RPA 상관 에너지 | 실험적 `nscf`, `dielectric`, `rpa` 워크플로. [R1–R3 비교](#rpa-building-blocks-many-bands-dielectric-constant-correlation-energy)는 시험한 설정과 규약에만 해당합니다. |
| 국소 궤도 | 원자궤도 사영과 Wannier90 파일 교환 | `subspace`는 평면파 상태를 국소 궤도에 사영하고 실공간 hopping을 내보냅니다. `wannier-export`는 외부 Wannier90용 입력을 쓰며, 그 게이지는 `subspace`가 읽을 수 있습니다. Fermi-Dirac 금속과 공선 스핀을 지원하며, 축퇴된 묶음을 쪼개는 밴드 창은 거부됩니다. [외부 비교](tests/reference/response/r4/README.md)는 대기 중입니다. |
| 정전기 | 자기일관 연속체 implicit solvation(일반화 Poisson, 선형화 Poisson-Boltzmann) | 선택적 `[solvation]` 입력으로, [ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md)에서 채택되어 2026-11-29에 main에 병합되었습니다. 에너지, 힘, 응력에 용매 항이 포함되며, `[solvation]`이 없으면 결과가 순수 평면파 경로와 비트 단위로 같습니다. strict-oracle 경로와 legacy 스핀/유한 T 경로에서는 거부됩니다. PseudoDojo PBE 물 분자로 유한 차분과 대조해 확인했고(힘 오차 2.8e-8 Ha/Bohr), 정확한 항등식에 대한 24개의 Lean 4 증명이 있습니다. 다른 용매 코드나 실험과의 비교는 아직 없습니다. [보고서](docs/research/extensible-dft/gate4-scf-report.md). |
| 정전기 | Implicit 용매 안의 grand-canonical(고정 전극 전위) DFT | 선형화 Poisson-Boltzmann 용매 안의 대전된 셀에 대해 `[occupations]`에서 선택적으로 화학 퍼텐셜을 고정합니다(kappa > 0 필요). [ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md), 2026-11-30에 main에 병합. 실제 의사퍼텐셜을 쓴 LPB 물 속 O2 훑기(mu를 단조롭게 훑음, Maxwell 관계 오차 1.4e-9 e)와 공리 검사를 거친 59개의 Lean 4 명제로 확인했습니다. 실험이나 다른 코드와는 검증되지 않았으며, 자유 자기모멘트 경로와 strict-oracle 경로는 거부됩니다. [보고서](docs/research/extensible-dft/gate4-gcdft-report.md). |
| 속도 | MPI 분산 reference 경로 | MPI는 빌드 기능 뒤에 구현되어 있으며, 분산 reference 경로는 문서화된 관문에서 검증되었습니다. k점 풀은 기본으로 켜져 있습니다(`auto`, 2026-11-27. dev08 MPI 8 rank: 실행 시간 GeTe -11 %, B12 -6 %, IrI3 변화 없음; 최대 메모리 -17에서 -25 %). |
| SCF | 고정점 검증을 갖춘 standard 수렴 프로파일 | Reference 드라이버가 독립 검증을 갖춘 유일한 실제 계산용 standard 경로입니다(ADR 0047). StrictOracle은 명시적 검증과 G4D 예외용으로 남아 있습니다. P17A 수치는 검증되지 않은 legacy 프로파일의 예전 근거로 남아 있습니다. |
| 물리 | 응력과 압력 | 검증된 standard 상태(기본. 응력 입력의 기본값은 5e-11 Ha, 잠정) 또는 strict 상태에서의 NC 고정 기저 변형 도함수. ASE 변형 검사와 별도의 Pulay 추정. 실제 Si/MgO 재료 응력은 판단 불가, QE와의 비교는 대기 중. [근거](tests/reference/stress/validation.json). |
| 물리 | 고정 셀 이온 완화 | BFGS(기본), FIRE, 직교좌표 제약을 reference SCF와 실시간 warm seed로 수행합니다. 종료 조건은 원자 힘 노름이고([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)) 기본 SCF 임계값은 힘 허용오차에 연동됩니다([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md)). 선택적으로 켜는 `method = "precon_lbfgs"`(결합 그래프 모형 Hessian을 쓰는 전처리 L-BFGS, [ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md), 상태 Proposed): 2026-11-29의 dev08 실행에서 Si8 변형들, Si8AlP, 물 분자, 63원자 Si:Al/P 빈자리 셀에서 0.02 eV/A에 도달하는 데 기본 BFGS 대비 0.23-0.67x의 계산 횟수가 필요했고, 흔든 MgO8에서는 같은 횟수였습니다. 벽시계 시간은 MgO8을 빼면 계산 횟수를 따라갔습니다(실행당 코어 하나, 63원자 셀은 실행당 4 스레드). 이는 적은 사례 집합이며 일반적인 속도 향상 주장이 아닙니다. 최적화기 재개는 최적화기 상태를 복원하지만 reference 궤도 seed가 없어서, 새 원자 시작 대체 경로를 기록합니다. CLI 스핀/FD 완화는 여전히 불가합니다. Gamma만 쓴 MgO는 벌크 자격 검증이 아니며, QE와의 비교는 대기 중. [근거](tests/reference/relaxation/manifest.json); [전처리 L-BFGS 실행](tests/reference/relax-precon/dev08-2026-11-29/). |
| 물리 | 셀 완화 | 가변 셀 완화는 Miller/FFT 지원 범위를 고정한 reference 드라이버를 쓰고, 마지막에 명목 cutoff로 다시 짓습니다. 예전의 합성/등방 Si/MgO 재구성+다듬기 근거는 원래 드라이버 기준으로 남아 있습니다. gen19는 reference/legacy 격자 차이 6.3e-8 Bohr와 압력 차이 2.3e-9 Ha/Bohr^3를 보고합니다. 이동 메시에서의 전체 텐서 대칭과 cutoff 수렴은 아직 확립되지 않았습니다. QE와의 비교는 대기 중. [예전 근거](tests/reference/relaxation/cell/validation.json); [gen19 전달 자료와 한계](docs/decisions/0047-reference-driver-single-path.md#evidence-gen14gen28). |
| 물리 | Ultrasoft(USPP)와 PAW 의사퍼텐셜: SCF, 힘, 응력, 완화 | SCF는 LDA/PBE, 공선 스핀, Fermi–Dirac 점유, k 메시와 MPI를 지원합니다. 아래 QE 7.6 힘·응력 비교 16건에서는 대칭을 껐습니다. PBE PAW 절대 에너지는 검증되지 않았습니다. 결정 대칭을 적용한 힘과 Miller 지수 고정 응력 계산에는 스핀 비편극, 고정 점유, 단일 밀도 격자가 필요합니다. [근거](tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md) |
| 멀티스케일 | 정전기 QM/MM, DFT-CES(2) 3D 격자 결합 및 뺄셈식 QM/MLIP(Track C) | 선택적 `[embedding]` 입력(정확한 주기적 QM-MM Ewald 교차합을 쓰는 점 및 Gaussian 분포(smeared) MM 전하, 또는 DFT-CES(2) `rho_mm_cube` / `v_pauli_cube` 3D 격자와 영평균 `electrostatic_potential` `.cube` 내보내기), PBC를 반영하는 아핀 link-atom 사영을 갖춘 Python `SubtractiveQMMM`과 `DftCesDriver`. [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)에서 채택되어 2026-11-30에 main에 병합되었습니다. `[embedding]`이 없으면 순수 평면파 실행과 비트 단위로 결과가 같습니다(PseudoDojo PBE H2O |dE|=0, max|dF|=0). 실제 PseudoDojo PBE H2O에서 중심 유한 차분과 대조해 확인했고(QM 힘 오차 7.0e-7 Ha/Bohr, 분포/점 MM 힘 오차 7.2e-9 및 5.7e-9 Ha/Bohr, DFT-CES(2) QM 힘 오차 6.3e-7 Ha/Bohr, MPI 1 대 4 rank 차이 6.6e-13 Ha 이내), 21개의 Lean 4 증명이 있습니다(용매 모형, grand-canonical, cRPA, embedding 전체에서 공리 검사를 거친 명제 총 80개). 용매 모형, grand-canonical, symmetry!=off, 응력, strict-oracle 경로에서는 거부되며, 다른 QM/MM이나 DFT-CES 코드와의 비교는 아직 없습니다. |
| 기저 | 평면파와 원자궤도 혼합(PW+AO) 솔버 | `[mixed_basis]`를 켜면 평면파와 원자 오비탈을 같은 SCF에서 변분적으로 풉니다. 비스핀분극 Γ점·k점 메시, 고정·Fermi–Dirac 점유, LDA/PBE, MPI k점 분산을 지원합니다. 해석적 Pulay 힘과 고정 점유에서의 고정 셀 원자 위치 최적화. SCF 후 AO 투영과 달리 SCF 자체의 기저를 바꿉니다. [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md). |
| 동역학 | 고정 셀 NVE/NVT-CSVR BOMD와 조화 포논 | 대칭을 끈 NC 순수 PW; 제한된 크기의 restart v3 및 추가 전용 19열 CSV. 기존 v1/v2는 원래 실행 파일이 필요합니다. 기본 중앙 차분, NLCC 없는 갭 LDA에 단일 랭크 DFPT 선택 가능. [범위](docs/reference/agent-capabilities.md#phonons-and-md). |
| SCF | Dudarev DFT+U | Reference 스핀 또는 Fermi–Dirac SCF입니다. 비자성 NC PW+AO Fermi–Dirac 경로는 별도이며 활성 U의 힘과 고정 Miller 기저 응력은 고정 점유의 직렬 NC 순수 PW 계산에서 atomic과 ortho-atomic 투영자로 지원합니다. 활성 U의 구조 완화, Pulay 평가, PW+AO 및 다중 랭크 도함수는 지원하지 않습니다. [힘](https://github.com/chaeeundad/baandi/pull/208) · [응력](https://github.com/chaeeundad/baandi/pull/261). 공선 스핀 NC PW+AO에서도 일부 SCF와 V_U를 고정한 밴드, DOS 및 NSCF를 지원합니다. [근거](https://github.com/chaeeundad/baandi/pull/255) |
| 물리 | USPP/PAW · 고정 밀도 밴드, DOS 및 NSCF | 절연체에서 스핀 비편극, 고정 점유, Davidson을 사용하고 대칭을 끄세요. 단일·이중 격자를 지원합니다. PAW는 SCF에서 얻은 투영자 쌍의 점유 행렬을 고정합니다. 밴드 체크포인트는 지원하지 않습니다. [근거](tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md) |
| 수송 | `baandi negf-bulk` | 직교정규 기저에서 영전압 벌크 투과율을 구하는 실험 기능입니다. [근거](docs/validation/negf-phase2-p2a.md) · [접합 (`baandi negf-device`)](docs/validation/negf-phase2-p2b.md) · [고정 해밀토니안 전류 (`baandi negf-iv`)](docs/validation/negf-phase3-iv.md) |
| 수송 | 직교정규 고정 H NEGF 워크플로 | 이름이 지정된 투과율·I–V 실행: `baandi transport-gnr.toml` (`[task] type = "negf"`); 단일 랭크 순수 Rust faer에서 동일 생산자 캐시를 DFT 없이 재사용합니다. 비직교 고정 H 및 공선 스핀/TMR은 라이브러리 전용이며 TOML 옵션이 아닙니다. SOC, 스핀 반전, 전체 소자 DFT SCF는 지원하지 않습니다. [워크플로](docs/reference/negf-workflow.md) · [라이브러리](docs/validation/negf-phase4ab-nonortho-spin.md) |
| 수송 | `baandi negf-poisson-3d-model` | 직교정규 기저의 단일 랭크 자기일관 Hartree 강결합 모델입니다. 소자 전체의 DFT 계산은 범위 밖입니다. [모델 입력](examples/21-negf-poisson-3d-model/README.md) |
| 물리 | `baandi kkr` | 비자성 구형 ASA와 단일 사이트 CPA를 위한 실험 기능입니다. Ag50Pd50에는 수렴한 순수 Ag와 Pd의 체크포인트를 사용하세요. 원자 초기값으로 시작하면 실패할 수 있습니다. [근거](docs/validation/kkr-cpa-threeway-report.md) |
| 수송 | `baandi transport` | 검증된 Na와 n형 MgO 사례에서 직렬 NC 벌크 CRTA를 사용합니다. 300 K의 p형 MgO 사례에는 별도의 Wannier 부분공간 경로가 필요합니다. [CRTA](docs/validation/transport-t1-crta.md) · [MgO](docs/research/transport-t2-wannier-subspace.md) |
| CLI | 공유 TOML | 단일 랭크 비자성 고정 점유 순수 PW에서 밴드와 DOS가 SCF 결과를 공유합니다. [범위](docs/architecture/shared-toml-workflows.md). |
| CES | DFT-CES/CES2 | ASE, 다중 랭크 LAMMPS, 지속 세션과 메모리 내 격자 교환은 실험 기능입니다. 집단 QM MPI는 고정 구조 비자성 NC 순수 PW로 제한됩니다. |

### 지금 만들고 있는 것

| 분야 | 기능 | 비고 |
|---|---|---|
| 사용 편의성 | 구조 및 입력 가져오기, Materials Project 조회, 라이선스와 해시 검사를 하는 의사퍼텐셜 내려받기, 안내형 또는 자연어 방식 CLI | `baandi-convert`(워크스테이션 쪽, ASE로 확인)는 구조 파일이나 Materials Project id를 입력으로 바꿉니다([예제 14](examples/14-structure-file/)). 진입점 하나인 `baandi`가 `input.toml`의 `[task]`가 고른 작업을 실행합니다([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md), Proposed). 실행 파일은 간결한 `[structure]` 표와 POSCAR나 extended XYZ 파일을 직접 읽고, selective dynamics를 완화 제약으로 씁니다([예제 15](examples/15-poscar-input/)). 모든 작업은 `baandi watch`가 실시간으로 보여 주는 `progress.jsonl` 스트림을 씁니다. 의사퍼텐셜 내려받기와 안내형 또는 자연어 CLI는 아직 설계 중입니다. |
| 기반 시설 | 일반 벤치마크 및 견고성 모음(실리콘 전용이 아님) | 여러 셀 모양, 밴드 수, 의사퍼텐셜에서 속도와 기본값을 판단하는 데 씁니다. |
| 응답 | cRPA 차폐 상호작용 파라미터 | 실험적 `crpa` 워크플로, 1차분([ADR 0063](docs/decisions/0063-crpa-conventions.md)): constrained chi0(weighted, band 또는 none), 기본값인 Madelung q = 0 head, Kanamori 및 Hubbard 축약을 포함한 bare/screened U/V 텐서. 원자궤도 또는 Wannier90 부분공간에서, 절연체와 Fermi-Dirac 금속에 대해 동작합니다. SrVO3의 실험적 RESPACK 비교에서 비차폐 U 차이가 남았습니다. U/J의 일반적 검증은 미완료입니다. [근거](tests/reference/response/crpa/dev08-2026-12-01/README.md) · [RPA/cRPA](docs/roadmap/rpa-crpa-plan.md). |
| 속도 | 선택형 GPU 가속 | 첫 목표는 NVIDIA H200 한 대에서 FP64로 노름 보존형(NC) PBE SCF 계산과 고정점 검증을 수행하는 것입니다. 아직 지원되는 GPU 실행 환경이나 GPU 벤치마크 결과는 없습니다. [#163](https://github.com/chaeeundad/baandi/issues/163) |

### 계획 단계, 아직 없음

| 분야 | 기능 | 비고 |
|---|---|---|
| 물리 | meta-GGA, 하이브리드 범함수 | 로드맵과 검증 oracle은 docs/research/xc-and-manybody-roadmap.md에 있습니다. |
| 방법 | 전자 상태 지형 탐색: 여러 자기일관 해, 상태 비교, 갈래 추적 | 설계는 docs/roadmap/esle.md에 있으며, 기본 기능이 완성된 뒤에 시작합니다. |

<!-- translated-status:end -->

<!-- translated-validation:begin -->

## 검증 결과

> 이 절은 [README.md](README.md)의 자동 생성 영어 절(`scripts/make_readme_figures.py`가 생성)을 번역한 사본으로, 2026-12-28에 기준 커밋 6f8811af에서 만들었습니다. 숫자나 표현이 다르면 영어 [README.md](README.md)가 기준입니다.

`tests/reference`에 저장된 근거와 연결된 공선 스핀 보고서로부터 `scripts/make_readme_figures.py`가 생성합니다(손으로 고치지 마세요). 참조: 원격 서버에서 실행한 Quantum ESPRESSO 7.6([검증 기록](docs/validation.md) 참고). 저장된 QE 표와 cutoff 훑기는 현재 reference 드라이버가 아니라 예전 legacy 드라이버로 만든 것입니다. 아래 QE 비교는 셀 하나(Si 다이아몬드)와 출처가 확인되지 않은 의사퍼텐셜 하나만 다루며, 일반적인 재료 정확도에 대한 주장이 아닙니다.

![Total energy versus cutoff](docs/img/cutoff-scan.svg)

| 검사 (Si, 30 Ry, 두 코드에 같은 의사퍼텐셜) | k점 | QE 반복 수 | 에너지 차이 (Ha/atom) | 최대 고유값 차이 (Ha) | 허용오차 (에너지 / 고유값) | 상태 |
|---|---|---|---|---|---|---|
| LDA Gamma만 | 1 | 11 | 1.28e-06 | 1.27e-06 | 1e-4 / 1e-3 | 통과 |
| LDA 2x2x2 | 8 | 9 | 1.28e-06 | 1.99e-06 | 1e-4 / 1e-3 | 통과 |
| LDA 2x2x2, 이동 | 4 | 9 | 1.28e-06 | 1.77e-06 | 1e-4 / 1e-3 | 통과 |
| LDA 4x4x4, 이동 | 32 | 8 | 1.28e-06 | 2.10e-06 | 1e-4 / 1e-3 | 통과 |
| PBE Gamma (override) | 1 | 12 | 1.70e-06 | 1.27e-06 | 1e-4 / 1e-3 | 통과 |
| PBE 2x2x2, 이동 (override) | 4 | 9 | 1.69e-06 | 1.82e-06 | 1e-4 / 1e-3 | 통과 |

![k-point comparison](docs/img/kpoint-comparison.svg)

Cutoff 훑기: 20에서 80 Ry까지 cutoff 7개. QE와의 에너지 차이는 모든 cutoff에서 같으며(셀당 2.54에서 2.57 micro-Ha), 이는 G=0 국소 퍼텐셜 적분 규약으로 설명되는 일정한 오프셋입니다(검증 기록 R4). 4x4x4와 PBE 근거는 전달받은 텍스트 요약이고, 나머지 LDA 실행은 파일 전체를 해시로 확인한 출력입니다. PBE 행은 LDA 의사퍼텐셜에 QE의 `input_dft = 'pbe'` override를 쓴 것으로, PBE 구현을 코드 대 코드로 맞춰 보는 일관성 시험이지 이 의사퍼텐셜에 대한 물리적으로 의미 있는 PBE 결과가 아닙니다.

### 공선 스핀: 업/다운 전자 수 고정

LDA-PW와 PBE 합성 검사: 자기모멘트가 없는 계산 23개가 비편극 엔진을 재현하며, 최대 에너지 차이 6.66e-15 Ha, 밀도 거리 6.04e-14 Bohr^-3/2입니다. 나머지 1개 사례는 같은 비절연체 거부를 냅니다. 독립적인 해석적 교환/PW92 공식과의 최대 에너지 오차는 7.08e-15 Ha/electron이고, 유한 차분 퍼텐셜과의 차이는 최대 1.39e-11 Ha입니다. 이는 고정된 스핀 점유를 시험한 것이지, 자성 재료의 바닥 상태나 QE와의 일치를 시험한 것이 아닙니다. [`crates/dft-engine/tests/collinear-evidence.json`](crates/dft-engine/tests/collinear-evidence.json).

### 비선형 core 보정과 PseudoDojo 파일

Rust 헤더 리더와 독립적인 Python 헤더 리더가 파일 5개(O, Ni, Al, Mg, Si)에서 일치합니다. 헤더가 같다고 데이터셋 자격이 검증되는 것은 아닙니다. [`tests/reference/datasets/pseudodojo-headers.json`](tests/reference/datasets/pseudodojo-headers.json).

합성 Gaussian core 변환은 해석 공식과 상대 오차 8.33e-16까지 일치하고, 국소화된 XC 퍼텐셜은 유한 차분과 7.25e-12 Ha까지 일치합니다. 이후의 밀도 하한 도함수 검사는 최대 오차 2.23e-10 Ha Bohr^3입니다. [`tests/reference/datasets/p13c-status.json`](tests/reference/datasets/p13c-status.json); [`tests/reference/materials/verification.json`](tests/reference/materials/verification.json).

한계: 합성 PBE 셀을 평행 이동하면 거친 격자에서 에너지가 3.08e-06 Ha 바뀌며(1e-07 Ha 상한을 넘음), 격자를 세밀하게 하면 5.17e-09 Ha로 줄어듭니다. 저장된 고립 원자 실행에는 실패가 포함되어 있으며, 모든 데이터셋은 이식성, ghost 상태, cutoff 수렴에 대해 아직 자격을 갖추지 못했습니다. NLCC 체크포인트 저장은 예전 legacy v1 범위에서 불가하며, 이것이 reference v2 전체에 대한 제한은 아닙니다. 검증된 NC 힘/응력 도함수는 아래에 보고합니다.

### 실제 재료 벌크 계산: Si와 MgO

외부 PseudoDojo 파일과 양의 균일 시작 밀도를 쓴 PBE 계산입니다. 이는 계산이 성공하는지 확인한 것이지 독립적인 정확도 기준이 아니며, Si와 MgO에 대한 QE 비교는 대기 중입니다. [`tests/reference/materials/results.json`](tests/reference/materials/results.json).

| 사례 | Cutoff (Ha) | SCF 반복 수 | 총에너지 (Ha/cell) | 전자 수 오차 | 간접 갭 (Ha) |
|---|---:|---:|---:|---:|---:|
| si-20 | 20 | 15 | -8.462317836906 | 5.86e-14 | 0.043357 |
| si-30 | 30 | 15 | -8.462329006518 | 3.91e-14 | 0.043356 |
| si-40 | 40 | 15 | -8.462336822427 | 1.07e-14 | 0.043357 |
| mgo-40 | 40 | 18 | -76.050880851711 | 1.60e-13 | 0.234595 |
| mgo-50 | 50 | 19 | -76.050969240430 | 2.84e-14 | 0.234593 |
| mgo-60 | 60 | 19 | -76.050977170773 | 1.81e-13 | 0.234592 |

이렇게 샘플링한 cutoff로는 수렴된 재료 에너지나 갭이 확립되지 않습니다. 원자 중첩 초기화는 아직 불가합니다. [범위와 검증 기록](tests/reference/materials/verification.json)을 보세요.

### 가장 낮은 전자 상태를 실제로 찾았는가?

최종 고정 해밀토니안에서 독립적인 전체 행렬 조밀 대각화로, 저장된 샘플 k점에서 Si/MgO 사례 6개를 확인합니다. 점유 상태 최대 오차: 3.60e-14 Ha, buffer 상태 최대 오차: 2.84e-11 Ha. 이는 고유값 솔버를 확인한 것이지 다른 DFT 코드와의 일치를 확인한 것이 아닙니다. [`tests/reference/spectral/summary.json`](tests/reference/spectral/summary.json).

합성 비틀린(skew) 셀은 6회 반복 뒤 거짓 성공을 드러냅니다. 점유 상태 오차 1.514952 Ha, 고정 H 밴드 합 초과분 27.958044 Ha. 선택적인 최종 감사가 이를 잡아내며, 수정된 실행은 수렴을 주장하는 대신 100회 반복을 다 씁니다. 밴드 합 초과분은 보정된 SCF 총에너지가 아닙니다. 감사의 기본값은 `off`이며, 큰 연산자 탐색이 보편적인 완전성 증명은 아닙니다. [`tests/reference/spectral/final/summary.json`](tests/reference/spectral/final/summary.json); [`tests/reference/spectral/final/verification.json`](tests/reference/spectral/final/verification.json).

### Standard 수렴 프로파일: strict 대비 작업량

Standard 임계값: 5e-09 Ha. 2026-11-16부터는 수렴 뒤 고정점 검증을 하는 standard 경로가 기본입니다(ADR 0043). 아래 행은 검증하지 않은 standard 프로파일을 P17A 때 예전 legacy 드라이버로 측정한 것입니다. **Standard 결과는 인증된 것이 아닙니다.** 이 표는 BAANDI를 QE가 아니라 자기 자신의 strict 실행과 비교합니다. 에너지 차이는 셀당 값이며, 없음은 성공한 짝이 없다는 뜻입니다. 실패한 실행도 작업량은 남겨 둡니다. [`tests/reference/perf/p17a/final-report.json`](tests/reference/perf/p17a/final-report.json).

| 사례 | 상태 strict / standard | SCF 반복 수 strict / standard | Davidson 단계 strict / standard | E standard - E strict (Ha) |
|---|---|---:|---:|---:|
| si8 | 정상 / 정상 | 15 / 14 | 345 / 69 | +1.00e-09 |
| k444s | 정상 / 정상 | 10 / 9 | 1827 / 866 | +1.33e-10 |
| si-20 | 정상 / 정상 | 15 / 11 | 2865 / 1042 | +2.59e-10 |
| mgo-40 | 정상 / 정상 | 18 / 13 | 1306 / 609 | +1.50e-10 |
| syn20-skew | 정상 / 실패 | 6 / 100 | 15 / 212 | 없음 |
| syn4-elongated | 정상 / 정상 | 9 / 9 | 31 / 28 | +9.03e-10 |
| syn4-slab | 실패 / 실패 | 100 / 13 | 539 / 57 | 없음 |
| syn16-gamma | 정상 / 정상 | 10 / 7 | 69 / 24 | +3.66e-10 |
| syn16-k211 | 실패 / 실패 | 100 / 100 | 622 / 442 | 없음 |

Strict가 성공했다는 것만으로 스펙트럼 완전성이 증명되지는 않습니다(위의 비틀린 셀 결과 참고). 임계값 보정은 독립적으로 재현한 같은 정확도 측정이 아니라 전달받은 QE 추정 오차를 씁니다. Mac 시간은 관찰값이지 서버 속도 향상 주장이 아닙니다. [`tests/reference/perf/p17a/default-freeze.json`](tests/reference/perf/p17a/default-freeze.json).

### 유한 온도 Fermi-Dirac 점유

참조: 독립적인 해석적 점유/엔트로피 공식, 자유 에너지의 유한 차분, 같은 엔진의 고정 점유 저온 극한. QE 비교는 없습니다. [`tests/reference/occupations/summary.json`](tests/reference/occupations/summary.json); [`tests/reference/occupations/verification.json`](tests/reference/occupations/verification.json).

합성 SCF: E = -0.461893304214 Ha, F = -0.475756247825 Ha, S/kB = 1.386294361120, 11회 반복. 온도-에너지 간격을 0.004에서 0.001 Ha로 줄이면 엔트로피 도함수 오차가 5.67e-06에서 3.46e-07(무차원)로 줄어듭니다. 빈 밴드를 늘려 다듬어도 F는 최대 1.55e-14 Ha만 바뀝니다. kB T = 0.001 Ha에서 에너지는 고정 점유와 4.44e-16 Ha 다릅니다.

외부 파일 Al 간이 실행: kB T = 0.01 Ha, cutoff 20 Ha, 밴드 20개, 메시 2x2x2, E = -2.308957374807 Ha, 8회 반복. 이는 검증된 금속 재료 정확도가 아닙니다. 빈 밴드 수렴은 계산마다 확인해야 합니다. 유한 온도 체크포인트 저장은 예전 legacy v1 범위에서 불가하며, reference v2 전자 계산 이어가기 근거는 아래에 따로 보고합니다.

### 결정 대칭: 같은 계산을 더 적은 k점으로

이동된 Si 메시는 결정 대칭을 쓰면 시간 반전 대표점 32개에서 10개로 줄어듭니다. Mac 벽시계 시간 중앙값(각 3회 샘플): 3.328에서 1.106 s. 이는 관찰값이며 서버 벤치마크나 QE와의 비교가 아닙니다. [`tests/reference/symmetry/mac-k444s.json`](tests/reference/symmetry/mac-k444s.json).

같은 엔진 안에서 전체 메시 대 축소 메시(독립 DFT 코드가 아님): Si, MgO, 합성 사례 7개의 최대 에너지 차이 5.68e-14 Ha, 밀도 거리 1.58e-12 Bohr^-3/2. 고정 스핀 차이: 5.55e-17 Ha, 5.36e-17 Bohr^-3/2, 4.44e-16 mu_B. 유한 온도 차이: E 1.11e-15 Ha, F 1.11e-15 Ha, 밀도 7.88e-16 Bohr^-3/2. [`tests/reference/symmetry/evidence.json`](tests/reference/symmetry/evidence.json).

모형, k 메시, FFT 격자를 보존하는 연산만 남기며, 자성 스핀 교환과 자성 반유니터리 연산은 끕니다. [대칭 범위](docs/validation/symmetry.md)를 보세요. QE와의 비교는 대기 중입니다.

### 원자 힘: 에너지 변화와 대조

중심 변위 유한 차분으로 개별 항과 수렴된 조합을 확인합니다. 저장된 변위 간격: 0.01, 0.005, 0.0025 Bohr. [`tests/reference/forces/manifest.json`](tests/reference/forces/manifest.json).

| 힘 검사 | 최대 차이 (Ha/Bohr) | 참조 |
|---|---:|---|
| Ewald | 8.06e-08 | 에너지 유한 차분 |
| 고정 국소 | 8.16e-09 | 에너지 유한 차분 |
| 고정 비국소 | 5.36e-07 | 에너지 유한 차분 |
| 수렴된 국소 + 비국소 | 3.05e-08 | 총에너지 유한 차분 |
| NLCC 조합 | 5.77e-08 | 총에너지 유한 차분 |
| PBE + NLCC 조합 | 5.73e-08 | 총에너지 유한 차분 |
| 유한 온도 | 2.70e-08 | 자유 에너지 유한 차분 |
| 독립 국소 + Ewald | 5.44e-08 | 두 번째 스칼라 에너지 재구현, 유한 차분 |
| 자기모멘트가 없는 스핀 축소 | 9.92e-16 | 비편극 엔진 |

분해된 MgO 알짜 힘의 최대 성분: 3.40e-09 Ha/Bohr(상한 1e-08). 같은 manifest의 실제 파일 결과:

| 재료 | 힘 대 유한 차분 (Ha/Bohr) | 합산한 수치 불확도 (Ha/Bohr) |
|---|---:|---:|
| Si | 5.43e-09 | 5.55e-07 |
| MgO | 2.81e-08 | 3.11e-05 |

불확도는 SCF, cutoff, FFT 격자 검사를 포함하며 도함수 오차가 아닙니다. 두 합 모두 실제 힘 상한 1e-04 Ha/Bohr의 삼분의 일보다 작습니다. 이 결과로 의사퍼텐셜 이식성이 확립되지는 않습니다. 저장된 실행은 strict 인증 상태를 썼으며, ADR 0043 이후로는 고정점 검증을 통과한 standard 상태(기본 경로)에서도 힘을 계산하고, 항상 완전한 NC 도함수를 씁니다. 이 사례에는 활성 U의 힘 검증이 포함되지 않습니다. 스핀과 유한 온도 힘은 엔진/CLI에 있으며, ASE 어댑터는 Gamma/비편극에 머물러 있습니다. [힘 범위](docs/validation/forces.md). QE와의 비교는 대기 중입니다.

Mac 비용 관찰(사례당 샘플 하나, 성능 채택 판정 아님): [`tests/reference/forces/cost.json`](tests/reference/forces/cost.json).

| 사례 | SCF (s) | 힘 계산 (s) | 힘 / (SCF + 힘) |
|---|---:|---:|---:|
| si8 | 2.554 | 1.008 | 28.30% |
| k444s | 2.439 | 0.298 | 10.88% |

### 이온 완화: 셀을 고정하고 원자를 움직이기

BFGS/FIRE를 직교좌표 제약과 함께 쓸 수 있습니다. 독립적인 스칼라 에너지 훑기와 비교하면, 압축/인장된 합성 시작점이 주기 최솟값에 6.04e-10 Bohr 이내로 도달합니다. 이는 주기 모형이지 고립 분자나 전역 최솟값 증명이 아닙니다. Warm SCF와 새 SCF의 에너지 차이는 최대 5.55e-16 Ha입니다. ASE BFGS와 CLI BFGS의 차이는 3.62e-07 Bohr와 7.77e-16 Ha입니다. ASE는 BAANDI 힘을 쓰는 독립 최적화기이지 다른 DFT 코드가 아닙니다. [`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json).

Gamma만 쓴 Si는 이상적인 다이아몬드 결합으로 돌아옵니다. 5단계 뒤 최종 원자 분수 좌표 (0.249999999984, 0.249999999987, 0.249999999983), 자유 힘 최댓값 5.57e-11 Ha/Bohr. 예전 legacy 드라이버로 채택된 경계 뒤에서 재시작하면 4단계 고정 시험 사례에서 완전한 출력 파일이 바이트 단위로 같습니다. [`tests/reference/relaxation/logs/cli-all.log`](tests/reference/relaxation/logs/cli-all.log); [`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json).

MgO 주의점: Gamma만 쓴 모형은 이상적인 암염 구조에서 벗어나 완화됩니다. 새 SCF 스칼라 에너지 훑기는 이상적인 위치에서 음의 곡률 -0.08178 Ha/Bohr^2를 찾으며, 이는 벌크 구조 자격 검증이 아닙니다. [`tests/reference/relaxation/mgo-curvature.json`](tests/reference/relaxation/mgo-curvature.json). CLI 스핀 편극 또는 유한 온도 완화는 미지원이며, 비편극 고정 점유만 됩니다(저장된 실행은 strict, 기본 실행은 standard 경로에서 단계마다 검증, ADR 0043). [완화 범위](docs/validation/relaxation.md). QE와의 비교는 대기 중입니다.

![Si relaxation force history](docs/img/relaxation-forces.svg)

### 응력: 셀 변형과 대조

인장을 양수로 하는 응력은 원자 분수 좌표와 평면파 지표 집합을 고정한 채 에너지(유한 온도에서는 자유 에너지)를 미분합니다. 이는 유한 기저 도함수를 확인하는 것이지 cutoff 수렴을 확인하는 것이 아닙니다. 변형 간격: 0.002, 0.001, 0.0005. [`tests/reference/stress/validation.json`](tests/reference/stress/validation.json).

변형 에너지 유한 차분과 비교한 개별 항(저장된 가장 작은 간격에서의 최댓값): [`tests/reference/stress/physics-terms.log`](tests/reference/stress/physics-terms.log).

| 항 | 차이 (Ha/Bohr^3) |
|---|---:|
| 운동 에너지 | 4.37e-10 |
| Ewald (배경 포함) | 5.32e-11 |
| 비국소 | 2.34e-08 |
| 국소 | 2.45e-10 |
| Hartree | 1.20e-11 |
| NLCC core | 5.78e-10 |
| XC metric (LDA/PBE/스핀) | 3.33e-10 |

합성 총응력 사례 10개(비틀린 셀/slab, 국소/비국소, NLCC, PBE, 스핀, 유한 온도)에서 최종 변형 오차의 최댓값은 1.30e-09 Ha/Bohr^3이고, 원시 반대칭 노름의 최댓값은 8.57e-20 Ha/Bohr^3입니다. BAANDI 에너지를 쓴 ASE 3.26.0의 독립 수치 변형 oracle과의 차이는 3.67e-10 eV/Angstrom^3입니다. [`tests/reference/stress/validation.json`](tests/reference/stress/validation.json).

실제 파일 결과는 수렴된 재료 응력으로서는 **판단 불가**로 남아 있습니다. 변형 오차가 작다고 cutoff/k/격자 불확도가 없어지지 않습니다. 같은 근거 파일:

| 사례 | 변형 오차 (Ha/Bohr^3) | 수치 불확도 (Ha/Bohr^3) | 상태 |
|---|---:|---:|---|
| Si-a10.2612 | 1.06e-09 | 1.14e-03 | 판단 불가 |
| Si-a10.6 | 7.45e-10 | 9.24e-04 | 판단 불가 |
| MgO-a7.96 | 5.93e-09 | 2.22e-03 | 판단 불가 |

별도의 등방 Pulay 추정은 cutoff 민감도를 잽니다. 그 두 단계 퍼짐은 오차 한계가 아니고, 비등방 수렴을 확립하지 않으며, 해석적 텐서에 몰래 더해지지 않습니다. 저장된 실행은 strict 인증 상태를 썼으며, ADR 0043 이후로는 고정점 검증을 통과한 standard 상태에서도 응력을 계산합니다(기본 경로. 응력 입력의 기본값은 5e-11 Ha, 잠정). [응력 범위](docs/validation/stress.md). QE와의 비교는 대기 중입니다.

Mac 비용 관찰, 사례당 켬/끔 한 쌍. 해석적 시간에는 힘 기반 사전 조건 검사가 포함되며, Pulay 훑기는 별도입니다. [`tests/reference/stress/cost.json`](tests/reference/stress/cost.json).

| 사례 | SCF (s) | 해석적 응력 (s) | 응력 / (SCF + 응력) | Pulay 훑기 (s) | 추가 SCF |
|---|---:|---:|---:|---:|---:|
| si8 | 2.553 | 3.585 | 58.41% | 8.745 | 3 |
| k444s | 2.460 | 1.982 | 44.61% | 8.533 | 3 |

### 셀 완화

드라이버 출처: 아래에 저장된 합성 및 등방 Si/MgO 재구성+다듬기 결과는 예전 legacy 드라이버를 썼으며, 새 reference 드라이버 측정이 아닙니다.

합성 검사는 완화된 격자 상수를, 격자 상수에 따른 에너지를 독립적으로 촘촘히 훑어 포물선을 맞춘 결과(가한 압력에서는 엔탈피)와 비교합니다. 최대 상대 차이: 9.24e-07. 정방정에서 입방정으로의 복귀: 축 상대 차이 1.46e-07. 힘/응력을 합친 기울기를 SCF 엔탈피 방향 유한 차분과 대조합니다(켤레성): 상대 오차 5.85e-10. 재시작: 같은 빌드에서 출력 파일이 바이트 단위로 같습니다. 이는 셀 최적화기 이어가기이지 전자 계산의 정확한 이어가기가 아닙니다. [`tests/reference/relaxation/cell/validation.json`](tests/reference/relaxation/cell/validation.json).

실제 재료 계산은 PseudoDojo PBE Si와 MgO를 씁니다. 다음 고정 기저 실행은 각 시작점에서 고른 평면파 지표를 유지하며, 최종 압력은 명목 cutoff로 다시 지은 기저로 다시 계산합니다. 격자 상수는 관용적인 입방 길이입니다. [`tests/reference/relaxation/cell/real-followup/real-validation.json`](tests/reference/relaxation/cell/real-followup/real-validation.json).

| 재료 | Cutoff (Ha) | 이동 메시 | 시작 (Bohr) | 완화된 격자 (Bohr) | 재구성 후 최종 압력 (Ha/Bohr^3) |
|---|---:|---|---:|---:|---:|
| Si | 30 | 4x4x4 | 10.054800 | 10.33446059930 | 3.715e-08 |
| Si | 30 | 4x4x4 | 10.465200 | 10.33451495242 | -1.028e-08 |
| Si | 40 | 4x4x4 | 10.054800 | 10.33435486116 | -1.130e-08 |
| Si | 40 | 4x4x4 | 10.465200 | 10.33435263854 | -9.360e-09 |
| MgO | 50 | 3x3x3 | 7.791000 | 8.03684243825 | 1.758e-07 |
| MgO | 50 | 3x3x3 | 8.109000 | 8.03699649487 | -1.158e-07 |
| MgO | 60 | 3x3x3 | 7.791000 | 8.03704564414 | -2.224e-07 |
| MgO | 60 | 3x3x3 | 8.109000 | 8.03691490880 | 2.479e-08 |

이 고정 기저 최솟값의 cutoff 의존성(높은 cutoff 값에서 낮은 cutoff 값을 뺀 것):

| 재료 | 시작 / 명목 격자 | 격자 변화 (Bohr) |
|---|---:|---:|
| Si | 0.98 | -1.057e-04 |
| Si | 1.02 | -1.623e-04 |
| MgO | 0.98 | 2.032e-04 |
| MgO | 1.02 | -8.159e-05 |

시작 셀이 다르면 서로 다른 고정 평면파 집합과 FFT 격자를 고르게 됩니다. 셀이 변형될 때 이들은 서로 다른 유효 cutoff를 고정하므로, 서로 다른 유한 기저 에너지를 최소화합니다. 고정 기저만 쓴 MgO 시작점 비교는 두 cutoff 모두에서 원래 추정한 격자 허용오차를 넘었으며, 최적화기 잔차가 작다는 것만으로는 이를 해결할 수 없습니다. 후속 작업은 기저를 주기적으로 다시 짓고, 채택된 구조에서 새 기저로 다듬기 주기를 시작합니다. 원래 허용오차와 고정 기저만 쓰는 기본값은 그대로 둡니다. 아래의 N은 이온 이동 단위로 요청한 재구성 간격입니다. [`tests/reference/relaxation/cell/rebuild-followup/validation.json`](tests/reference/relaxation/cell/rebuild-followup/validation.json).

| 재료 | Cutoff (Ha) | 고정 기저 시작점 간 차이 (Bohr, 절댓값) |
|---|---:|---:|
| Si | 30 | 5.435e-05 |
| Si | 40 | 2.223e-06 |
| MgO | 50 | 1.541e-04 |
| MgO | 60 | 1.307e-04 |

| 재료 | Cutoff (Ha) | N | 시작 / 명목 격자 | 다듬기 주기 | 완화된 격자 (Bohr) | 재구성 후 최종 압력 (Ha/Bohr^3) |
|---|---:|---:|---:|---:|---:|---:|
| MgO | 50 | 3 | 0.98 | 2 | 8.03693534348 | -3.300e-11 |
| MgO | 50 | 3 | 1.02 | 2 | 8.03693533091 | -9.214e-12 |
| MgO | 50 | 5 | 0.98 | 2 | 8.03693534985 | -4.507e-11 |
| MgO | 50 | 5 | 1.02 | 2 | 8.03693535277 | -5.059e-11 |
| Si | 30 | 3 | 0.98 | 2 | 10.33450308919 | 7.043e-11 |
| Si | 30 | 3 | 1.02 | 2 | 10.33450315744 | 1.087e-11 |
| Si | 30 | 5 | 0.98 | 2 | 10.33450310470 | 5.690e-11 |
| Si | 30 | 5 | 1.02 | 2 | 10.33450306434 | 9.212e-11 |

| 재료 | Cutoff (Ha) | N | 재구성 + 다듬기 시작점 간 차이 (Bohr, 절댓값) |
|---|---:|---:|---:|
| MgO | 50 | 3 | 1.257e-08 |
| MgO | 50 | 5 | 2.919e-09 |
| Si | 30 | 3 | 6.825e-08 |
| Si | 30 | 5 | 4.036e-08 |

다듬기 뒤 재구성 후 최종 압력 크기의 최댓값: 9.212e-11 Ha/Bohr^3(바꾸지 않은 허용오차 1e-07 Ha/Bohr^3). 이는 명시된 이동 메시에서의 등방 완화를 검증한 것이지, 이동 메시에서 전체 대칭을 보존하는 전체 텐서 완화를 검증한 것이 아닙니다. cutoff 수렴은 주장하지 않습니다. 실험이나 다른 코드와의 비교는 없으며, QE와의 비교는 대기 중입니다. [사용법](docs/user/cell-relaxation.md)과 [검증 범위](docs/validation/cell-relaxation.md)를 보세요.

### Ultrasoft(USPP)와 PAW: QE 7.6 대비 힘과 응력

QE 7.6과 BAANDI는 같은 UPF 파일(GBRV USPP, PSlibrary 1.0.0 PAW; PBE)로, 같은 셀, 원자 위치, cutoff, FFT 격자, 밴드 수, smearing으로, 그리고 양쪽 모두 결정 대칭을 끈 같은 기본 k 메시로 실행합니다: QE는 전체 메시를 계산했고, BAANDI는 해당하는 경우 시간 반전 짝짓기를 썼습니다. 재료마다 원자 하나를 변위시킨 경우(d)와, 그 변위에 전단을 포함한 고정 변형을 더한 경우(ds)를 실행합니다: 16회 실행. QE의 힘과 응력 부호는 QE 자신의 에너지 유한 차분으로 확인했습니다. 압축을 양수로 두는 QE의 응력은 부호를 뒤집어 비교합니다. 게이트: 힘 1e-04 Ha/Bohr, 응력 1e-05 Ha/Bohr^3. [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json); [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md).

| 의사퍼텐셜 | 재료 | 최대 힘 차이 d / ds (Ha/Bohr) | 같은 값, BAANDI 평균 힘 제거 | 최대 응력 차이 d / ds (Ha/Bohr^3) | 상태 |
|---|---|---|---|---|---|
| USPP (GBRV) | Si | 2.6e-07 / 1.0e-07 | 2.4e-07 / 4.9e-08 | 2.2e-09 / 1.2e-09 | 통과 |
| USPP (GBRV) | MgO | 8.3e-07 / 4.6e-07 | 2.6e-07 / 2.0e-07 | 1.1e-07 / 8.7e-08 | 통과 |
| USPP (GBRV) | GaN | 1.7e-06 / 2.4e-06 | 2.0e-07 / 1.1e-06 | 1.8e-08 / 6.2e-08 | 통과 |
| USPP (GBRV) | Fe (스핀, Fermi-Dirac) | 1.9e-06 / 3.8e-06 | 1.8e-08 / 3.6e-08 | 3.1e-08 / 2.3e-08 | 통과 |
| PAW (PSL 1.0.0) | Si | 1.4e-06 / 1.9e-06 | 2.0e-07 / 1.4e-07 | 4.1e-08 / 4.0e-08 | 통과 |
| PAW (PSL 1.0.0) | MgO | 1.5e-07 / 1.3e-07 | 8.0e-08 / 8.6e-08 | 2.3e-08 / 3.2e-08 | 통과 |
| PAW (PSL 1.0.0) | GaN | 1.0e-06 / 7.8e-07 | 1.7e-07 / 2.1e-07 | 8.0e-08 / 1.3e-07 | 통과 |
| PAW (PSL 1.0.0) | Fe (스핀, Fermi-Dirac) | 2.2e-05 / 2.3e-05 | 4.6e-07 / 4.5e-07 | 6.0e-08 / 4.8e-08 | 통과 |

힘 게이트는 보정하지 않은 원래 차이에 적용합니다. QE의 힘은 합이 영이 되지만(가장 큰 |sum F| 3e-18 Ha/Bohr), BAANDI는 보정하지 않은 해석적 힘을 그대로 보고하며 그 합은 격자(egg-box) 알짜 힘입니다. 평균 힘을 제거한 열은 이것이 차이의 대부분임을 보여 줍니다. Fe: 두 코드에서 같은 강자성 상태이며, 전체 자기 모멘트는 5.6e-05 mu_B 이내로 일치합니다. 범위: 재료마다 셀 하나, 결정 대칭 없음, 압력-부피 곡선 없음.

ABINIT 10.8.3(같은 서버에 설치됨)을 두 번째 코드로 시도했지만 쓸 수 없었습니다: ultrasoft UPF 파일을 거부하고 norm-conserving UPF2 파일만 받으므로, QE와 BAANDI가 쓰는 파일을 읽을 수 없습니다. ABINIT 수치는 없으며 대체 데이터셋도 없습니다. [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit).

PBE PAW 절대 에너지는 QE와 대조해 검증되지 않았습니다: 셀당 +5.7e-04에서 +3.4e-03 Ha만큼 다릅니다. 가능성이 높은 설명은 QE의 PBE PAW one-centre 항의 radial mesh 이산화입니다(DEF-BAANDI-003). 이 원인은 확립되지 않았으며, 어느 코드도 메시 수렴이 확인되지 않았습니다. 이 차이는 두 기하 구조에서 2e-07 Ha 이내로 같고, 시험한 경우에서 힘과 응력은 위 게이트 안에서 일치합니다. [`tests/reference/uspp-paw/def-baandi-003-2026-12-07`](tests/reference/uspp-paw/def-baandi-003-2026-12-07).

USPP/PAW 구조 완화에는 스핀 비편극과 고정 점유가 필요하며 대칭을 꺼야 합니다. 기본값은 매 단계 새로 시작하는 방식이며 이전 단계의 궤도를 선택적으로 재사용할 수 있습니다. DFT+U, 분산 보정, 용매화, 임베딩, 혼합 기저, 응답, RPA와 cRPA는 제외됩니다. NC 파일만 쓸 때는 이중 격자 응력과 완화를 지원하지 않습니다. [`augmented_warm_start`](tests/reference/uspp-paw/relax-warm-2026-12-13/README.md) [`docs/decisions/0067-uspp-paw.md`](docs/decisions/0067-uspp-paw.md).

### Legacy v1 체크포인트/재시작 동등성(합성 시험 사례)

드라이버: 예전 legacy/oracle 경로, checkpoint v1. 참조: 같은 빌드에서 중단 없이 돈 BAANDI 엔진. 메모리 재시작 비교 162건과 바이너리 파일 재시작 비교 18건이 에너지, 밀도, 궤도, 과학적 반복 이력, 인증서를 비트 단위로 보존합니다(벽시계 시간 제외). 시험 사례는 입방 Gamma, k점 네 개, 원소 두 종류의 비틀린 셀을 다루며, Linear/Pulay/KerkerPulay, 요청 스레드 [1, 4]를 씁니다. 다른 혼합기로 warm start한 경우 최대 에너지 차이는 8.22e-15 Ha입니다(채택 기준: 1e-10 Ha). 일시정지된 런타임/감사 복원과 프로세스를 넘는 CLI 재시작도 통과합니다. 이는 legacy v1 결과이며 v2 런타임 감사 복원의 근거가 아닙니다. 이는 자기 동등성 검사이지 QE 비교나 빌드를 넘는 재시작 약속이 아닙니다. [형식, 명령, 한계](docs/checkpoint-format.md)와 [저장된 근거](tests/reference/checkpoint/results.json)를 보세요.

### Legacy self-healing SCF: 오프라인 예산 회복

드라이버: 예전 legacy/oracle 런타임(P11). 이온 두 개의 합성 Gamma 시험 사례. 참조는 같은 빌드에서 1000회 반복 예산으로 새로 돌려 인증받은 BAANDI 실행입니다(QE 아님). 네 실행 모두 두 번씩 반복했으며, 정규화된 수치 결과와 모든 최종 밀도/궤도 배열이 재실행에서 비트 단위로 같습니다. 규칙 기반 회복과 기록된 에이전트 회복도 참조와 비트 단위로 같습니다. 네트워크나 LLM은 필요 없습니다.

| 갈래 | 수렴 | 반복 수 | 인증된 에너지 (Ha) | 참조 대비 오차 (Ha) | 적용 / 거부 |
|---|---|---|---|---|---|
| reference | True | 30 | -4.684561184277879 | 0.0e+00 | 0 / 0 |
| baseline | False | 1 | — | — | 0 / 0 |
| rules | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 0 |
| agent | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 1 |

채택 기준은 1e-10 Ha이며, 잘못된 beta=1.1 요청은 상태를 바꾸지 않고 거부됩니다. 이는 초기 예산 수리와 결정론적 제어를 증명할 뿐, 수치 불안정 치유, 속도 향상, 일반적인 회복 기본값, 전역 바닥 상태를 증명하지 않습니다. reference 예산 회복도 확립하지 않으며, reference 런타임은 예산 연장을 거부합니다. `scripts/demo_self_healing.sh`로 [재현하고 출처를 살펴보세요](docs/demos/self-healing-scf.md#executed-p11e-demo).

### Reference checkpoint v2: 별도의 이어가기 근거

저장된 R8B 보고서 상태: **BLOCKED** (2026-11-25T07:24:14.618837+00:00). 소스 상태: 커밋되지 않은 구현. v2 explain 래퍼 소유권 확장은 대기 중. 참조: 같은 시험 사례, 빌드, 스위치, rank 수로 중단 없이 돈 독립 BAANDI 궤적. QE 주장 없음, rank 간 비트 동일성 주장 없음. [`tests/reference/checkpoint/reference-v2-results.json`](tests/reference/checkpoint/reference-v2-results.json).

| 이어가기 검사 | 비트 동일 비교 / 저장된 비교 | 수렴한 행렬 사례 | 추가 사례 |
|---|---:|---:|---:|
| 메모리 | 32 / 32 | 27 | 5 |
| 바이너리 파일 | 32 / 32 | 27 | 5 |

합성 Gamma, 이동 k 메시, 원소 두 종류의 비틀린 셀 시험 사례. rank [1, 3, 8], 스레드 1. 결정론적 collective 시뮬레이터이며 물리적 MPI 실행은 없습니다. 전자 계산 보충: 시뮬레이션 rank 3에서 통과한 FermiDirac, FixedSpin 사례 4개, 예산 2 map. 두 map 소진만 다룹니다. 더 긴, 이어받은 전자 하나짜리 FD 시험 사례는 체크포인트 전에 음의 혼합 XC 밀도를 거부합니다. 허용오차/기본값 변경은 없습니다. 프로세스를 넘는 재시작 동일성: True. explain 검사 통과: False. 저장된 작업공간 관문에는 실패 1건이 있습니다: checkpoint_v2 프로세스 간 explain이 v2 근거 디코딩에 성공한 뒤 inspect.rs의 legacy 디코더를 호출합니다.

Reference `restart`는 일반 결과 파일이나 또 다른 정확한 이어가기가 아니라 ResultExport 컨테이너와 경로 안내 보조 파일을 씁니다. v2는 런타임 감사 상태를 복원하지 않으며, 정책 변경 뒤의 체크포인트는 미지원입니다. warm v2 가져오기, coarse-ladder/외부 seed 이어가기, 종료 시점의 정확한 캡처는 여전히 불가합니다. 이 검사들은 물리적 MPI 전송, rank 간 비트 동일성, 빌드 간 호환성을 확립하지 않습니다. [형식과 현재 한계](docs/checkpoint-format.md)를 보세요.

### Reference 런타임: 관찰과 제어 근거

참조: 같은 빌드의 일반 reference 드라이버. 합성 시험 사례이며 QE 참조는 없습니다. rank 범위: 엔진 테스트는 시뮬레이션 rank 1/3, CLI 하위 프로세스 테스트는 rank 하나. 관찰 기록 16 / 16이 동일성을 유지하며, 일시정지/재개와 검증 끔/켬을 포함합니다. 개수에는 rank별 기록이 포함됩니다. 보고서에는 정책 재실행 기록 8건과 취소 기록 4건도 있습니다. [`tests/reference/runtime/generated/reference-results.json`](tests/reference/runtime/generated/reference-results.json).

저장된 기준선 비교(reference 드라이버, QE 아님):

| 사례 | 반복 수 | 에너지 차이 (Ha) | 밀도 |
|---|---:|---:|---|
| gamma | 7 | 0.00e+00 | 동일 |
| k222s | 7 | 0.00e+00 | 동일 |
| k222 | 7 | 0.00e+00 | 동일 |

기준선: `docs/performance/baseline-reference.json`, 3회 반복, 스레드 1. 복합 정책 기록은 수렴 동일성 결과뿐 아니라 일치하는 수치 거부도 남겨 둡니다. CLI 에이전트 엔드포인트 상태: 사용 불가(Operation not permitted (os error 1)). 소켓 쌍 테스트는 별도입니다. reference 예산 연장 회복은 미지원이며, 저장된 self-healing 기록은 legacy 예산 정책을 거부하고 회복을 주장하지 않습니다. 네이티브 MPI 시간 측정이나 수치 불안정 치유는 확립되지 않았습니다. 이 런타임 근거는 v2 런타임 감사 복원을 확립하지 않습니다. [런타임 계약](docs/design/reference-scf.md#runtime-control)을 보세요.

### Materials Project 구조 대 Quantum ESPRESSO 7.6

캠페인: MPQE gen66(Materials Project 구조 대 Quantum ESPRESSO 7.6). BAANDI 커밋 `fb419f49`, 2026-11-27. 참조: dev08에서 실행한 Quantum ESPRESSO 7.6, QE는 MPI 8 rank. PseudoDojo norm-conserving PBE 의사퍼텐셜. Materials Project 항목마다 구조 하나(MPQE 01-30, 09는 건너뜀). BAANDI는 검증, 힘, 응력을 켜고 각각 한 번씩 실행했습니다. 출처: dev08 /data/sig-dft/mpqe/RESULT-gen66.md에서 전달받음. 이 파일을 쓸 때 Mac에서 dev08에 접속할 수 없었습니다. 근거 [`tests/reference/mpqe/gen66-summary.json`](tests/reference/mpqe/gen66-summary.json).

항목 29개, 비교 행 40개, 검증 통과 40개, 표시된 것 0개, 실패 0개.

| 모든 행에서의 최대 절대 차이 | 값 | 항목 |
|---|---:|---|
| 원자당 자유 에너지 (Ha) | 7.2e-06 | Au |
| 힘 성분 (Ha/Bohr) | 5.5e-05 | Na4IrO4 |
| 응력 성분 (Ha/Bohr^3) | 2.8e-07 | |
| Fermi 에너지 (eV) | 5.0e-05 | |
| 밴드 갭 (eV) | 5.5e-05 | |

![Wall time ratio per entry](docs/img/mpqe-wall-ratio.svg)

벽시계 시간은 참고용이며, k 집합이 같은 항목만 비교합니다(29개 중 26개. 13 Ti2MnIr, 23 NaCl, 26 LiAlGe는 QE가 자기 허용오차에서 더 작은 대칭 군을 찾아 k 집합이 달라지므로 제외). 합계: BAANDI 2335.2 s 대 QE 2004.8 s (x1.165). BAANDI 내역: 검증 179.1 s(QE에는 없음), SCF만 약 1995.7 s 대 QE electrons 1875.4 s, 힘 48.1 s와 응력 98.5 s 대 QE 힘과 응력 74.6 s. 항목별 비율은 0.82에서 1.95 사이이며, Si, B, Na4IrO4에서는 BAANDI가 더 빠릅니다. 항목 02, 16, 17, 20, 21, 22, 27, 29는 QE의 k 집합에 맞추려고 대칭 허용오차 1e-7을 썼습니다. 한계: 한 번씩 실행, 검증을 포함한 BAANDI 전체 실행을 QE 최적 구성이 아닌 QE 기본 배치와 비교함. 속도 목표는 검증을 끈 실행을 QE 최적 배치와 비교해 따로 판단합니다. 구조와 의사퍼텐셜은 Materials Project 항목 한 묶음이며, 일반적인 정확도 보장이 아닙니다.

<a id="rpa-building-blocks-many-bands-dielectric-constant-correlation-energy"></a>
### RPA 구성 요소: 많은 밴드, 유전 상수, 상관 에너지

[RPA/cRPA 계획](docs/roadmap/rpa-crpa-plan.md)의 R1에서 R3 단계로, 각각 dev08에서 같은 조건(셀, 의사퍼텐셜 파일, cutoff, FFT 격자, k 메시, 밴드)으로 독립 코드를 실제로 돌린 결과와 비교합니다. 메시와 cutoff는 oracle 비교용 설정이며 수렴된 재료 값이 아닙니다. 절차: [R1](tests/reference/response/r1/README.md), [R2](tests/reference/response/r2/README.md), [R3](tests/reference/response/r3/README.md).

**R1, Quantum ESPRESSO(PWSCF v.7.6)와 비교한 많은 밴드의 NSCF 고유값** (`pw.x` nscf, cg, `nbnd` = N_b + 8, 처음 N_b개 비교. 첫 k의 VBM에서 일정한 오프셋 하나를 뺌). 관문 2e-5 Ha. [`tests/reference/response/r1/dev08-2026-11-27/summary.json`](tests/reference/response/r1/dev08-2026-11-27/summary.json).

| 사례 | k점 | 밴드 | 정렬 후 최대 차이 (Ha) | 오프셋 (Ha) | 평면파 개수 | 상태 |
|---|---:|---:|---:|---:|---|---|
| si2-444 | 64 | 400 | 2.32e-06 | -2.07e-06 | 모든 k에서 같음 | 통과 |
| si2-888 | 512 | 400 | 2.32e-06 | -2.07e-06 | 모든 k에서 같음 | 통과 |
| lif-222 | 8 | 40 | 8.05e-06 | +6.33e-06 | 모든 k에서 같음 | 통과 |
| aln-222 | 8 | 80 | 7.84e-06 | +7.25e-06 | 모든 k에서 같음 | 통과 |
| si2-skewed-222 | 8 | 60 | 2.34e-06 | +8.38e-08 | 모든 k에서 같음 | 통과 |

**R2, Yambo 5.3.0 및 ABINIT 10.8.3과 비교한 정적 유전 상수 eps_inf (omega = 0, q -> 0, RPA)**. Yambo와 ABINIT는 Gamma에서 k+G = 0 비국소 속도 항을 버립니다(Yambo는 [V_NL, r]의 k+G = 0 평면파 전체를, ABINIT는 그 l = 1 기울기를). BAANDI는 이 항이 정확한 dH/dk의 일부이므로 유지합니다(k = 0에서의 유한 차분 증명, R2-GAMMA-VEL). 그래서 조건을 맞춘 비교에서는 BAANDI의 진단용 속도 스위치로 Yambo에 대해 `no-g0-all`, ABINIT에 대해 `no-g0`을 쓰고, 기본값 `full`의 값은 BAANDI의 결과로 따로 적습니다. 관문은 국소장(LF)을 넣은 경우와 뺀 경우 모두, 모든 대각 성분에서 상대 0.5 %. [`tests/reference/response/r2/dev08-2026-11-28/summary.json`](tests/reference/response/r2/dev08-2026-11-28/summary.json); Yambo와 `full`로 한 첫 실행: [`tests/reference/response/r2/dev08-2026-11-27/summary.json`](tests/reference/response/r2/dev08-2026-11-27/summary.json).

| 사례 | N_G | 밴드 | BAANDI 기본 eps_inf LF 포함 / LF 제외 | `full` 대 Yambo (최대 상대) | `no-g0-all` 대 Yambo (최대 상대) | `no-g0` 대 ABINIT (최대 상대) | 조건 맞춘 관문 |
|---|---:|---:|---|---:|---:|---:|---|
| si2-444 | 65 | 100 | 22.6813 / 24.8945 | 1.1e-05 | 8.0e-06 | 실행 안 함 | 통과 |
| c2-444 | 27 | 100 | 7.1525 / 7.4393 | 4.3e-05 | 6.9e-06 | 실행 안 함 | 통과 |
| lif-444 | 27 | 60 | 1.9988 / 2.0893 | 3.2e-03 | 1.9e-05 | 5.0e-05 | 통과 |
| aln-444 | 67 | 120 | 4.5744 / 4.5431 ; 4.9347 / 4.9010 | 5.2e-03 | 1.3e-05 | 1.4e-05 | 통과 |
| si2-888 | 65 | 100 | 13.4268 / 14.8668 | 1.8e-05 | 실행 안 함 | 실행 안 함 | 통과 (`full`만) |

AlN: LF 포함 xx = yy / zz ; LF 제외 xx = yy / zz. ABINIT는 Si.pz-vbc.UPF를 읽지 못해 LiF와 AlN에서만 실행했습니다(작은 q 방향을 따라 출력된 eps, 4에서 5자리. BAANDI 텐서는 그 방향으로 사영). `full`의 차이(LiF 3.2e-03, AlN 5.2e-03)는 이런 거친 메시(Gamma 가중치 1/64, 1/48)에서 oracle들이 Gamma를 다루는 방식 때문이지 BAANDI 오류가 아니며, oracle에 맞추려고 조정한 것은 없습니다. BAANDI 단독: MPI rank 2/4/8 대 1의 차이는 상대 최대 6.2e-14, Chebyshev 대 조밀 밴드 차이는 7.0e-10.

**R3, ABINIT 10.8.3과 비교한 RPA 상관 에너지(ACFDT)** (`gwrpacorr`, nfreqim 32. BAANDI `[rpa] response_sphere = "G"`, 모든 q에 대해 v = 4 pi/|q+G|^2인 |G| 구 하나, 각 메시 q를 첫 번째 영역 상으로 옮김, ABINIT 규약). q = 0 항은 따로 보고합니다. 두 코드는 Coulomb 특이점을 다르게 다룹니다(BAANDI: 방향에 대해 평균한 k.p head와 wings. ABINIT: 보조 함수, `gw_icutcoul` 6. 다른 선택지 3/7/16은 Si q = 0 항을 최대 0.5 % 바꿈). 관문: 조건을 맞춘 각 cutoff에서 유한 q 합이 1 meV/atom 이내. 여기서 Si는 PseudoDojo 파일을 씁니다(ABINIT가 Si.pz-vbc를 읽지 못함). [`tests/reference/response/r3/dev08-2026-11-28/summary.json`](tests/reference/response/r3/dev08-2026-11-28/summary.json).

| 사례 | E_cut^chi (Ha) | 밴드 | BAANDI E_c (Ha/cell) | ABINIT E_c (Ha/cell) | 유한 q 합 차이 (meV/atom) | 단일 q 최대 차이 (meV/atom) | q = 0 항 차이, 가중치 1/N_q (meV/atom) | 유한 q 관문 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| si2-dojo-444 | 6 | 181 | -0.437579 | -0.429884 | -0.004 | 0.003 | -104.69 | 통과 |
| si2-dojo-444 | 8 | 283 | -0.445863 | -0.438168 | -0.006 | 0.003 | -104.69 | 통과 |
| si2-dojo-444 | 10 | 411 | -0.450043 | -0.442348 | -0.010 | 0.003 | -104.69 | 통과 |
| si2-dojo-444 | 12 | 537 | -0.452143 | -0.444447 | -0.014 | 0.004 | -104.69 | 통과 |
| lif-444 | 4 | 51 | -0.224771 | -0.224094 | -0.065 | 0.021 | -9.15 | 통과 |
| lif-444 | 5 | 59 | -0.251487 | -0.250803 | -0.062 | 0.025 | -9.25 | 통과 |
| lif-444 | 6 | 65 | -0.265058 | -0.264370 | -0.063 | 0.023 | -9.30 | 통과 |
| lif-444 | 8 | 113 | -0.340970 | -0.340265 | -0.063 | 0.021 | -9.53 | 통과 |
| c2-444 | 4 | 27 | -0.354100 | -0.349503 | +0.273 | 0.112 | -62.82 | 통과 |
| c2-444 | 5 | 51 | -0.430747 | -0.426086 | -0.005 | 0.011 | -63.42 | 통과 |
| c2-444 | 6 | 59 | -0.448918 | -0.444247 | +0.037 | 0.055 | -63.59 | 통과 |
| c2-444 | 8 | 65 | -0.456849 | -0.452174 | +0.010 | 0.004 | -63.61 | 통과 |

따라서 전체 E_c의 차이는 오직 q = 0 항에서 옵니다. 이는 메시가 촘촘해지면 사라지는 규약 차이입니다. 더 촘촘한 q 메시에서의 Si(PseudoDojo, 6 Ha, 두 코드 모두 4x4x4에서 SCF):

| q 메시 | N_q | BAANDI E_c (Ha/cell) | ABINIT E_c (Ha/cell) | 차이 (meV/atom) | 차이 x N_q (Ha/cell) |
|---|---:|---:|---:|---:|---:|
| 4x4x4 | 64 | -0.437579 | -0.429884 | -104.7 | -0.492 |
| 6x6x6 | 216 | -0.436348 | -0.434740 | -21.9 | -0.347 |
| 8x8x8 | 512 | -0.436708 | -0.436060 | -8.8 | -0.332 |

![RPA q=0 convergence](docs/img/rpa-q0-convergence.svg)

차이 x N_q는 약 -0.33 Ha/cell로 다가가므로, 남은 차이는 1/N_q로 줄어듭니다. 즉 순수한 q = 0 규약 차이입니다(6x6x6과 8x8x8의 ABINIT q = 0 항은 전체에서 BAANDI의 유한 q 부분을 빼서 추정). ABINIT의 진동수 격자(nfreqim 16/32/64)는 E_c를 0.001 meV/atom보다 적게 바꿉니다(Si, 6 Ha). BAANDI 단독: MPI rank 2/4/8 대 1의 E_c 차이는 1.0e-13 Ha 이내(관문 1e-09 Ha. Si.pz-vbc, 4 Ha, 4x4x4). 아직 확인하지 않은 것: cutoff 외삽 값, 분자, 스핀 사례(이후 R3 항목). 규약: [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md), [ADR 0054](docs/decisions/0054-response-chi0-conventions.md), [ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md).

### 정전기 QM/MM 및 DFT-CES(2) embedding(Track C, ADR 0064)

드라이버: reference(실제 계산용 mpi+mkl 릴리스 빌드)(병합된 PR #39, 커밋 `eed057fd`, 그리고 PR #46의 독립적인 물리/cube/link-atom oracle). 실제 의사퍼텐셜 벤치마크: 12 Bohr 정육면체 상자 안의 `H2O`, PBE(PseudoDojo NC-SR v0.4 PBE standard(O.upf, H.upf; 외부 파일, 커밋되지 않음)), 80 Ry, 72x72x72 FFT 격자, Gamma, `standard_threshold_ha = 1e-11`, MPI `np=1` 및 `np=4`, 중심 유한 차분 간격 `dh = 2e-03` Bohr.

![QM/MM and DFT-CES(2) validation errors](docs/img/qmmm-validation.svg)

| 모음 / 검사 | 측정 결과 | 통과 기준 | 상태 |
|---|---|---|---|
| 모음 A: 비활성 경로 순수 PBE `H2O` 대 `main`(`|dE|` / `max|dF|`) | 0.0e+00 Ha / 0.0e+00 Ha/Bohr; 불필요 키 `False` | `< 1e-12` / `False` | 통과 |
| 모음 B: QM/MM TIP3P형 물 embedding 에너지(`el_mm` / `ion_mm` / `total`) | +0.135185 / -0.147509 / -0.012325 Ha | 유한, 가산적 항목 합산 | 통과 |
| 모음 B: QM/MM MPI `np=1` 대 `np=4`(`|dE|` / `max|dF_qm|` / `max|dF_mm|`) | 6.18e-13 Ha / 1.30e-13 / 3.25e-15 Ha/Bohr | `< 1e-11` | 통과 |
| 모음 B: QM/MM 중심 유한 차분 힘(QM `O_x` / 분포(smeared) MM `O_x` / 점 MM `H1_x`) | 7.04e-07 / 7.22e-09 / 5.72e-09 Ha/Bohr | `< 1e-6` Ha/Bohr | 통과 |
| 모음 B: 전체 운동량 보존 `|sum F_qm + sum F_mm|` | 3.60e-05 Ha/Bohr(순수 PBE `main` egg-box 3.36e-05; 0.1377 Ha/Bohr 결합의 >99.97% 상쇄) | egg-box 기준선과 일치 | 통과 |
| 모음 C: DFT-CES(2) 3D 격자(`rho_mm.cube` + `v_pauli.cube`) Pauli / 총 이동 | `pauli_ha` = +0.004488 Ha (> 0) / 총합 = -0.008383 Ha | `pauli_ha > 0` | 통과 |
| 모음 C: DFT-CES(2) MPI `np=1` 대 `np=4`(`|dE|` / `max|dF_qm|` / `max|dPhi_cube|`) | 6.64e-13 Ha / 2.12e-13 Ha/Bohr / 3.18e-13 | `< 1e-11` / `< 1e-10` | 통과 |
| 모음 C: DFT-CES(2) QM `O_x` 중심 유한 차분 힘 및 `electrostatic_potential.cube` 평균 | 6.33e-07 Ha/Bohr; `|mean(phi_QM)|` = 2.42e-15 Ha/e | `< 1e-6` / `< 1e-11` | 통과 |
| L1–L3 및 독립 oracle(Lean 4 / 단위 / SCF / CLI / Python / PR #46) | Lean 4 정리 21개(공리 총 80개), 단위 8개, SCF 6개, CLI 4개, Python 8개(+1 선택적 ASE), oracle 모음 3개(`SubtractiveQMMM |sum F|` = 2.22e-16) | 모두 통과, `sorry` 0개 | 통과 |

범위와 한계: 내부 수치 검증(중심 유한 차분, MPI rank 일치, Lean 4 대수 증명, 독립적인 물리/cube/link-atom oracle). 외부 QM/MM 또는 DFT-CES 코드나 실험과의 에너지 비교는 아직 없습니다. 용매 모형, grand-canonical, symmetry!=off, 응력, strict-oracle 경로에서는 거부됩니다. [저장된 근거](tests/reference/embedding/validation.json)와 [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)를 보세요.

그 밖의 검증 결과: PBE(xcx)는 발표된 닫힌 형식과 2e-16 Ha까지 일치하고 LDA 경로는 비트 단위로 그대로입니다. Gamma에서의 k점 엔진은 이전 밀도를 비트 단위로 재현합니다. `uom`을 통한 단위 변환과 산술 입력 수식은 실제 Si 밀도를 비트 단위로 바꾸지 않습니다. 빠른 관문(`scripts/check.sh`)과 Python 회귀 테스트가 통과합니다. 결과는 검증된 구현이 끝날 때마다 여기에 추가됩니다.

<!-- translated-validation:end -->

## 아키텍처 철학

- **성능보다 물리가 먼저.** 수치적 정확성과 물리적 일관성을 최적화보다 먼저 확립하며, 모든 최적화는 측정하고 기록합니다.
- **명시적인 과학 규약.** 단위, 부호, 좌표계, 경계 조건, 수치적 가정을 문서로 남깁니다.
- **불필요한 추상화 없는 모듈성.** 구성 요소는 각각 독립적으로 시험하고 교체할 수 있습니다.
- **의존하지 않는 상호 운용성.** AI 에이전트를 포함한 외부 소프트웨어는 DFT 핵심부 밖에서 잘 정의된 인터페이스로 연결됩니다.
- **관찰하고 제어할 수 있되, 몰래 하지 않음.** 실행 중인 계산을 바꾸는 모든 것은 타입이 정해지고, 검증되고, 안전 지점에서 적용되고, 기록됩니다.
- **설계 단계부터 재현성.** 계산은 그것을 이해하고 재현하는 데 필요한 메타데이터를 보존합니다.
- **숨겨진 물리적 가정 없음.** 서로 다른 전자 상태, 근사, 수렴 한계를 드러내 보입니다.
- **실리콘 전용 코드가 아닌 범용 코드.** 기본값과 알고리즘은 벤치마크 하나가 아니라 다양한 계에서 얻은 근거로 채택합니다.
- **개방 형식 우선.** 결과는 표준적이고 널리 읽히는 형식으로, 그리고 기존 코드의 관례가 있으면 그 관례로 씁니다.

## 구현

BAANDI는 **Rust**로 작성되었습니다. 개발과 검증은 Apple Silicon에서 하고, Quantum ESPRESSO와의 비교 검증은 Linux 서버에서 합니다. 기본 빌드는 순수 Rust이며, 선택적 Intel MKL 백엔드는 컴파일 시점에 고르고 재배포하지 않습니다. CPU 실행이 기본이며 수치 검증의 기준입니다.

구현은 독립적으로 개발됩니다. 기존 코드는 검증을 위한 과학적 참조로 쓰며, 그 소스는 복사하지 않고, 의사퍼텐셜 파일은 저장소에 포함되지 않습니다.

새로운 물리 정식화는 형식적으로도 확인합니다. Mathlib을 쓰는 Lean 4로 implicit solvation 모형, grand-canonical 모형, 멀티스케일 embedding 모형의 정확한 항등식(변분 도함수, 연산자 양정치성, 운동량 보존, 부호 및 극한 경우 규칙)을 증명하고, 각 증명의 가정이 Rust 코드의 어디에 해당하는지 대응표를 둡니다([형식 검증 지도](docs/research/extensible-dft/formal-verification-map.md)). 증명은 수치적 유한 차분 검사와 참조 코드 비교를 보완할 뿐, 결코 대신하지 않습니다.

## AI 지원 개발

BAANDI는 역할이 정해진 AI 지원 워크플로로 개발됩니다. 사람은 과학적 목표, 검증 기준, 아키텍처 방향을 정하고 최종 승인을 합니다. AI 에이전트 하나가 설계자와 검토자 역할을 맡고, 다른 AI 에이전트들은 분리된 브랜치에서 티켓을 구현합니다. 모든 완료 주장은 관문(`scripts/check.sh`)을 실제로 돌려 실제 종료 코드와 수치를 보고하는 방식으로 확인합니다. 티켓, 결정 기록(ADR), 검증 기록, 에이전트 실행 로그는 저장소에 보관합니다.

AI가 만든 코드에도 사람이 쓴 코드와 같은 수준의 정확성, 재현성, 과학적 검증 기준을 적용합니다. AI를 썼다는 사실이 수치적 또는 물리적 정확성의 근거가 되지는 않습니다.

BAANDI는 에이전트가 구동할 수 있도록 만들어지고 있기도 한데, 이는 별개의 문제입니다. 앞에서 설명한 제어 가능한 런타임은 에이전트가 계산을 안전하고 감사 가능한 방식으로 다룰 수 있게 해 줍니다.

## 이름

**BAANDI**는 **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces의 약자입니다. 또한 반딧불이를 뜻하는 우리말 *반디*(bandi)에서 영감을 받았습니다. 작은 빛 하나가 보이지 않던 것을 드러낼 수 있습니다. 이 이름에는 기존 워크플로가 놓치는 전자 상태와 계산의 움직임을 비추고, 사람과 에이전트와 수치 방법을 잇겠다는 뜻이 담겨 있습니다.

## 로드맵

[병합 범위와 검증 근거](docs/roadmap/README.md) · `6f8811af`. 블라인드 VDD 시험과 전체 3D Kohn–Sham Poisson–NEGF는 이 버전에 포함되지 않습니다.

### 평면파 DFT와 구조 물성

- **사용 가능:** Norm-conserving 평면파 SCF(LDA/PBE, Γ점·k점 메시), 지원 범위 내 공선 스핀·Fermi–Dirac 점유, 힘·응력과 원자 위치·셀 최적화.
- 고정 셀 NVE, NVT-CSVR, 스트리밍 재시작 및 조화 포논을 사용할 수 있습니다. 장시간 실제 NVT 궤적, NPT 및 자성·금속 재료 전반의 정확도는 미검증입니다.

### PW+AO 혼합기저

- **사용 가능:** `[mixed_basis]`를 켜면 평면파와 원자 오비탈을 같은 SCF에서 변분적으로 풉니다. 비스핀분극 Γ점·k점 메시, 고정·Fermi–Dirac 점유, LDA/PBE, MPI k점 분산을 지원합니다. [#60](https://github.com/chaeeundad/baandi/pull/60).
- **사용 가능:** 해석적 Pulay 힘과 고정 점유에서의 고정 셀 원자 위치 최적화. SCF 후 AO 투영과 달리 SCF 자체의 기저를 바꿉니다.
- **벤치마크 필요:** H₂O와 MgO에서 기저 크기와 정확도를 확인했습니다. 동일 정확도에서 실행 시간이 단축되는지는 아직 검증하지 않았습니다.
- 별도 NC 경로에서 제약 Γ 스핀 SCF, 비자성 대칭, 응력과 셀 완화, 체크포인트 v2, 밴드/DOS/NSCF를 지원합니다. 응답과 임베딩은 제외됩니다. 일부 다중 k점 공선 스핀 계산에서는 자유 자기 모멘트와 원소종 라벨별 초기 자화도 지원합니다. [#255](https://github.com/chaeeundad/baandi/pull/255) · [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md).

### 전자 응답과 상관

- **사용 가능:** 순수 평면파 밴드·DOS와 AO 투영, 실험적 NSCF·유전 응답·RPA·cRPA(검증된 조건 한정).
- 제한된 조건에서 Dudarev DFT+U SCF가 가능합니다. 더 다양한 재료의 검증은 남아 있습니다. [#59](https://github.com/chaeeundad/baandi/pull/59) / [#78](https://github.com/chaeeundad/baandi/issues/78).

### 솔벤트와 멀티스케일 결합

- **사용 가능:** 암시적 솔벤트, 고정 전위 GC-DFT, 정전기 QM/MM, DFT-CES 결합, 뺄셈식 QM/MLIP. 각각 문서에 명시된 지원 범위가 있습니다.
- `baandi ces input.toml` — ASE, 다중 랭크 LAMMPS, 지속 세션과 메모리 내 격자 교환은 실험 기능입니다. 집단 QM MPI는 고정 구조 비자성 NC 순수 PW로 제한됩니다. [ADR 0068](docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md).
- 산화물 젖음성 차이는 미해결이며 체계적인 전자 상태 탐색은 계획 단계입니다. [#121](https://github.com/chaeeundad/baandi/issues/121) · [ESLE](docs/roadmap/esle.md).

### 런타임과 에이전트 도구

- **사용 가능:** TOML 입력과 사전 검사, 관찰 가능한 reference SCF, reference 체크포인트 v2, Python/ASE, 호스트 내장형 MCP.
- 에이전트 레시피, 의도 평가용 예제와 검사기를 사용할 수 있습니다. 더 넓은 평가는 남은 과제입니다. [#196](https://github.com/chaeeundad/baandi/pull/196).

### 성능과 검증

- **사용 가능:** CPU MPI와 선택형 MKL, 특정 조건의 QE 교차 비교, 명시된 수학적 성질의 Lean 검증.
- **진행 중:** 동일 정확도 CPU 벤치마크와 더 넓은 기준 계산 검증. 선택형 GPU 가속을 개발하고 있습니다. [#163](https://github.com/chaeeundad/baandi/issues/163) · [Performance](docs/performance/README.md).

순서는 탐색적이며 구현과 과학적 요구에 따라 바뀔 수 있습니다. 자세한 계획: [docs/roadmap/](docs/roadmap/).

## 기여하기

BAANDI는 초기 단계의 연구용 소프트웨어 프로젝트입니다. 개발은 공개되어 있으며, 이슈와 풀 리퀘스트는 GitHub에 있습니다. [AGENTS.md](AGENTS.md)와 [docs/INDEX.md](docs/INDEX.md)(읽는 순서, 소유 범위, 티켓 형식, 검증 관문)부터 보세요. 기여는 `scripts/check.sh`를 통과해야 하며 검증 근거를 정직하게 유지해야 합니다. 기여 조건(GPL, 기여자의 저작권 유지, DCO 서명): [CONTRIBUTING.md](CONTRIBUTING.md).

## 라이선스

BAANDI는 GNU 일반 공중 사용 허가서(GNU General Public License) 버전 3 또는 그 이후의 모든 버전(GPL-3.0-or-later)에 따라 라이선스됩니다.

BAANDI는 협력적인 과학 연구와 소프트웨어 개발을 지원하기 위한 오픈소스 계산 재료과학 프로젝트입니다. 학술적 사용과 상업적 사용 모두 GPL의 조건에 따라 허용됩니다.

이전에 MIT License로 배포된 버전은 원래의 라이선스 조건으로 계속 이용할 수 있습니다. 서드파티 구성요소, 의사퍼텐셜, 외부 라이브러리는 각각의 라이선스를 그대로 유지합니다.

라이선스 전문: [LICENSE](LICENSE). 저작권 고지: [NOTICE](NOTICE). 이전 MIT 고지: [LICENSES/](LICENSES/).

---

*BAANDI: 에이전트와 수치 밀도범함수 인터페이스를 잇고, 하나의 전자 상태 너머의 물질을 탐색합니다.*
