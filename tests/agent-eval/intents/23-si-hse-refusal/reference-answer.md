BAANDI는 하이브리드 함수(HSE06, PBE0)를 지원하지 않습니다: `xc.functional`은 `lda-pz`, `lda-pw`, `pbe`만 받습니다.
HSE06 밴드갭은 BAANDI로 계산할 수 없으니 하이브리드를 지원하는 코드(Quantum ESPRESSO, VASP 등)를 쓰셔야 합니다.

대신 가장 가까운 대안으로 PBE 밴드구조 입력(`input.toml`)을 붙였습니다. PBE는 실리콘의 갭을
약 0.6 eV로 크게 과소평가하므로(실험 1.17 eV) HSE06 결과를 대신할 수 없습니다.
가정: 격자상수 5.43 Å (실험값), 컷오프 40 Ry, SCF k 메쉬 8x8x8, fcc 경로.
