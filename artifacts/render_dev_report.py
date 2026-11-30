#!/usr/bin/env python3
"""Render the owner-facing development report from recorded test evidence."""
import datetime
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
escape = html.escape
tests = json.loads((ROOT / "tests.json").read_text())
sessions = json.loads((ROOT / "sessions.json").read_text())
stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).strftime("%Y-%m-%d %H:%M KST")
tasks = [
    ("C1", "비등방 유전율의 Madelung 계산 제한", "구현·검증 완료", 56,
     "격자 탐색량에 상한을 두고 과도한 비등방 입력은 명확한 오류로 종료합니다. 고비등방 수치 해를 계산했다는 주장은 아닙니다.",
     "dev08 전체 게이트 종료 코드 0 · 1,217 통과 / 249 제외. 기존 75개 비교는 비트 동일, 최대 차이 0 Ha."),
    ("C2", "작은 밴드갭 경고와 SCF 중단 원인", "구현·검증 완료", 66,
     "고정 점유에서 고유값 정확도에 비해 작은 갭을 진단하고, 실제 조기 종료 원인을 로그와 결과에 보존합니다. 수치 경로와 허용 오차는 변경하지 않았습니다.",
     "dev08 전체 게이트 종료 코드 0 · 1,230 통과 / 249 제외. 별도 4종 비교에서 에너지·밀도 비트 동일."),
    ("C3", "cRPA의 NSCF 밴드·고유벡터 재사용", "구현·검증 완료 / PR 제출", 69,
     "같은 crpa 실행 안에서 subspace NSCF 결과를 재사용하고, 각 k점 고유벡터를 q 루프 밖에서 한 번 모읍니다. 실제 MPI 속도 향상은 아직 주장하지 않습니다.",
     "main 통합본 dev08 게이트 종료 코드 0 · 1,231 통과 / 249 제외. Si·축소 SrVO₃의 11개 출력 파일이 기존 결과와 바이트 동일."),
    ("C4", "Gamma map-1 재계산의 H·X 재사용", "실험 기각 · 운영 코드 원복", 71,
     "직접 재사용 실험은 부동소수점 연산 순서가 바뀌어 비트 동일성 조건을 통과하지 못했습니다. 허용 오차를 완화하지 않았고 최적화를 채택하지 않았습니다. PR은 실험 기록입니다.",
     "동일성 비교 종료 코드 1. Si32 H 적용 2,202→2,135, Si64 4,237→4,105. ΔE는 −3.1264×10⁻¹³ / +2.8422×10⁻¹³ Ha. 원복 코드 전체 게이트는 종료 코드 0 · 1,230 통과 / 249 제외."),
    ("C5", "같은 정확도에서 NC·PAW·USPP 비용 비교", "준비·검증 진행 / 초안 PR", 79,
     "8종 구조와 입력 생성기, UPF 출처·해시, cutoff·힘·압력·5점 EOS 분석 및 실행 기록 도구를 준비했습니다. 실제 SCF·성능 측정은 아직 시작하지 않았습니다.",
     "초기 Mac·dev08 unittest 17개 통과; 리뷰 수정 후 Mac 19개 통과, 종료 코드 0. NC 입력 6종 validate 각각 종료 코드 0. pytest는 미설치로 종료 코드 1. 수정 후 Mac fast 종료 코드 0: 684 통과 / 178 제외. 수정 전 dev08 full 종료 코드 0: 1,230 통과 / 249 제외."),
]
cards = []
for task, title, status, pr, description, evidence in tasks:
    tone = "bad" if task == "C4" else "pending" if task == "C5" else "good"
    cards.append(f'''<article id="{task}"><div class="card-top"><span class="id">{task}</span>
    <span class="badge {tone}">{escape(status)}</span></div><h2>{escape(title)}</h2>
    <p>{escape(description)}</p><p class="evidence">{escape(evidence)}</p>
    <a href="https://github.com/chaeeundad/baandi/pull/{pr}">PR #{pr} ↗</a></article>''')
rows = []
for test in tests:
    if test.get("phase") not in {task[0] for task in tasks}:
        continue
    rows.append(f'''<tr><th scope="row">{escape(test['id'])}</th><td>{escape(test['result'])}</td>
    <td>{escape(test['date'])}</td><td>{escape(test['detail'])}</td></tr>''')
c5 = [row for row in sessions if row.get("task_id") == "C5"]
registry = c5[-1]["status"] if c5 else "not registered"
page = '''<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>BAANDI · 주요 개발 및 테스트 보고</title>
<style>
:root{color-scheme:light;--ink:#15283b;--muted:#526678;--line:#d8e2eb;--blue:#1756a9}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:16px/1.7 system-ui,-apple-system,sans-serif}
main{max-width:1180px;margin:auto;padding:40px 24px 64px}header{border-top:5px solid var(--blue);padding-top:22px}
.eyebrow{font-size:13px;letter-spacing:.12em;color:var(--blue);font-weight:750}h1{font-size:clamp(28px,4vw,43px);letter-spacing:-.04em;line-height:1.25;margin:12px 0}
h2{font-size:21px;line-height:1.4;margin:18px 0 10px}h3{font-size:17px;margin:0 0 8px}p{margin:10px 0}
.muted,footer{color:var(--muted);font-size:14px}a{color:var(--blue);text-underline-offset:3px}nav{display:flex;gap:12px;flex-wrap:wrap;margin:22px 0}
nav a{padding:5px 14px;background:white;border:1px solid var(--line);border-radius:7px;text-decoration:none}
.notice{background:#e9f1fe;border-left:4px solid var(--blue);padding:18px 22px;margin:24px 0}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}article,.panel{background:white;border:1px solid var(--line);border-radius:12px;padding:24px}
article:last-child{grid-column:1/-1}.card-top{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}.id{font-size:22px;font-weight:800}
.badge{font-size:12px;font-weight:750;padding:4px 10px;border-radius:20px}.good{background:#e6f4ec;color:#246341}.pending{background:#fff2d6;color:#80520c}.bad{background:#fbe8e7;color:#982f29}
.evidence{background:#f5f8fb;padding:14px;border-radius:8px;font-size:14px;font-variant-numeric:tabular-nums}.panel{margin-top:22px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;min-width:760px}th,td{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}thead{background:#edf3f9}td:last-child{min-width:430px}
code{overflow-wrap:anywhere;font-size:.9em}li{margin:8px 0}footer{margin-top:30px}summary{cursor:pointer;font-weight:700}details{margin:20px 0}
@media(max-width:700px){main{padding:24px 16px}.grid{grid-template-columns:1fr}article,.panel{padding:18px}}
@media print{body{background:white}main{max-width:none;padding:0}article,.panel{break-inside:avoid}.grid{display:block}article{margin-bottom:15px}nav{display:none}.scroll{overflow:visible}table{min-width:0}td:last-child{min-width:0}}
</style></head><body><main><header><div class="eyebrow">BAANDI / DEVELOPMENT &amp; VERIFICATION</div>
<h1>주요 개발·테스트 보고</h1><p class="muted">2026-11-30 인계 작업 C1–C12 · 정적 스냅샷 · 갱신: STAMP</p></header>
<nav aria-label="보고서 탐색"><a href="#C1">C1</a><a href="#C2">C2</a><a href="#C3">C3</a><a href="#C4">C4</a><a href="#C5">C5</a><a href="#queue">후속 순서</a><a href="#records">검증 원장</a></nav>
<section class="notice" aria-label="현재 진행"><h3>현재: C5 — 의사퍼텐셜 계열별 계산 비용 측정 준비</h3>
<p>등록 상태: <code>REGISTRY</code>. dev08 전체 게이트 실행 중이며 확인된 결과는 <b>build PASS</b>입니다.
최종 종료 코드는 아직 없습니다. 성능 측정용 코어는 다른 계산이 사용 중입니다. <b>새로운 속도 비교 수치는 없습니다.</b></p>
<p class="muted">이 페이지는 자동 갱신되지 않습니다. 게이트 상태는 보고서 작성 시점의 서버 로그를 확인한 내용입니다.</p></section>
<div class="grid">CARDS</div>
<section class="panel"><h2>결과를 읽을 때의 구분</h2><ul>
<li><b>C3의 Mac 관측:</b> Si 12.562→11.798초, 축소 SrVO₃ 255.233→188.707초. 각 한 쌍의 개발 빌드 관측이며 dev08 성능 채택 근거가 아닙니다.</li>
<li><b>C4:</b> H 적용 횟수 감소는 실제 시간 단축의 증거가 아닙니다. 비트 차이만으로 물리적 정확도 악화를 단정할 수도 없습니다. 기존 동일성 조건을 유지하고 실험을 기각했습니다.</li>
<li><b>C5:</b> validate 성공은 SCF 수렴이나 물리적 정확도 검증을 의미하지 않습니다. 지정 데이터에서 Ce가 NC·GBRV에 없어 CeO₂ 전체 비교가 불가능합니다. NiO AFM 초기화는 PR #59에 의존합니다.</li>
<li>제외(ignored) 테스트는 실행·통과 개수에 포함하지 않습니다. 초기 실패와 재실행 경위는 아래 원장에 보존합니다.</li>
</ul></section>
<section id="queue" class="panel"><h2>후속 작업 순서 — 아직 미착수</h2>
<p><b>C5 → C6 → C7 → C8 → C12 → C9 → C11 → C10</b></p><ul>
<li>C6 (#72): Hubbard·자기모멘트 스키마 — #59·#67 병합 후.</li>
<li>C7 (#73): 입력 생성 평가 보완과 격리된 환경에서 재평가.</li>
<li>C8 (#74): 물리적 입력 진단과 오래된 문서 수정.</li>
<li>C12 (#78): DFT+U 힘·응력, Lean 검증, QE 비교 — #54·#59 병합 조건.</li>
<li>C9 (#75): 정확도 프로토콜 — 설계 문서의 소유자 검토 후 구현.</li>
<li>C11 (#77): 파서와 스키마가 공유하는 기본값 상수.</li>
<li>C10 (#76): 읽기 전용 MCP 입력 도구 — C8 이후.</li></ul>
<p class="muted">작업별 최신 origin/main에서 별도 codex 브랜치와 PR을 만듭니다. 병합은 소유자만 수행합니다.</p></section>
<section id="records" class="panel"><h2>실행 기록과 근거</h2>
<p><a href="tests.json">tests.json</a> · <a href="sessions.json">sessions.json</a> · <a href="agents.json">agents.json</a> · <a href="../docs/research/paw-need.md">C5 측정 노트</a> · <a href="../tests/reference/paw-need/README.md">C5 재현 안내</a></p>
<p class="muted">아래 내용은 저장된 영어 원문입니다. 과거 기록의 PR 대기·이슈 상태는 당시 상태이며 현재 GitHub 상태와 다를 수 있습니다.</p>
<details><summary>검증 원장 펼치기</summary><div class="scroll"><table><thead><tr><th>기록 ID</th><th>결과</th><th>기록일</th><th>실행 내용·제한</th></tr></thead><tbody>ROWS</tbody></table></div></details>
</section><footer>근거: artifacts/tests.json · artifacts/sessions.json · 각 PR과 저장된 실험 기록.
이 HTML은 외부 폰트·스크립트·통신 없이 로컬 파일로 열 수 있습니다. 외부 대시보드 서비스 업로드와는 별개입니다.</footer>
</main></body></html>'''
page = page.replace("STAMP", escape(stamp)).replace("REGISTRY", escape(registry)).replace("CARDS", "\n".join(cards)).replace("ROWS", "\n".join(rows))
(ROOT / "development-report.html").write_text(page, encoding="utf-8")
print(ROOT / "development-report.html")
