<p align="center"><img src="docs/img/development-status.svg" alt="開発中であり、まだ安定版ではありません。"></p>

<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <a href="README.ko.md">한국어</a> · <b>日本語</b> · <a href="README.zh.md">中文</a> · <a href="README.es.md">Español</a> · <a href="README.pt.md">Português</a></p>

# BAANDI

![分野別のロードマップ進捗](https://raw.githubusercontent.com/chaeeundad/baandi/roadmap-progress/progress-ja.svg)

バーは現行ロードマップでマージ済みの項目数を示し、投入時間やリリース準備状況を示すものではありません。 [マイルストーン一覧と根拠](https://github.com/chaeeundad/baandi/blob/roadmap-progress/ROADMAP-SNAPSHOT.md).

**BAANDI（Bridging Agents And Numerical Density-functional Interfaces）は Rust で実装したオープンソースの電子構造計算エンジンです。** 平面波 Kohn–Sham DFT を出発点に、異なるスケールの計算手法をつなぎ、AI が実装を書く時代に科学ソフトウェアをどう検証するかを考えます。

## なぜ BAANDI を作るのか？

Quantum ESPRESSO、VASP、ABINIT、CP2K、SIESTA、LAMMPS など、長年にわたって研究者が育ててきた優れたソフトウェアがあります。BAANDI の出発点は、AI で実装の負担が下がれば、これまで試しにくかった科学的な問いを検証できるのではないか、という発想です。たとえば電極・電解質界面では、表面の電荷移動を DFT で、溶媒の動きを分子動力学で扱い、より大きい系には機械学習原子間ポテンシャル（MLIP）が役立ちます。形式、単位、交換する物理量をそろえる必要があります。既存の検証済みエンジンは明確なインターフェースで活用します。

## 四つの研究の方向性

1. **電子構造計算。** ハミルトニアン、固有値、電子密度、SCF は数値アルゴリズムで計算します。混合基底はセル全体の平面波に局在原子軌道を加える方法で、空間を二分する方法ではありません。RPA と cRPA では電子相関と遮蔽を扱います。
2. **電子状態の探索。** SCF が収束しても最低エネルギー状態だとは限りません。初期密度、磁気モーメント、軌道占有を変えて得た自己無撞着解を比較し、構造や条件を変えたときの状態を追跡することが目標です。
3. **マルチスケール計算。** 陰的溶媒、固定電子化学ポテンシャルでの DFT、QM/MM・DFT-CES、MLIP 連携は異なる役割を持ちます。[結合設計](docs/architecture/scientific-coupling.md)でデータの受け渡しを定義します。すべての組み合わせが使えるという意味ではありません。
4. **エージェント向けの計算環境。** 数値コア、科学的状態、実行制御、外部連携、エージェント用インターフェースを分けます。状態は単位付きの構造化データとして伝え、SCF の収束判定は数値エンジンが行います。計算への介入には許された範囲と記録が必要です。

たとえば、TiO<sub>2</sub> 表面にメタンが吸着・活性化しやすい構造や電子状態を探すため、エージェントが表面や吸着位置を比較し、欠陥や溶媒を含む追試を提案することを想定しています。完全な自律ワークフローがすでに利用できるわけではありません。

## なぜ Rust なのか？

Rust はエージェントと開発するために選びました。型でエネルギーと電荷などを区別し、安全な Rust のメモリ規則やコンパイラの診断で一部の誤りを早く見つけられます。ただしコンパイルの成功は、物理的に正しいことの証拠ではありません。

## AI が実装するなら、何を検証するのか？

実装は当初から AI エージェントが書き、人間が問い、物理モデル、許容誤差を決め、結果を解釈し、変更を採用するか判断します。この取り組みを **AI-native Verification-Driven Development（検証駆動開発）** と呼びます。実装とテストが同じ誤った仮定を共有し得るため、回帰・統合テスト、独立コードとの比較、[Lean 4 の証明](docs/research/extensible-dft/formal-verification-map.md)、力とエネルギー微分などの物理的整合性、同等の精度・計算資源での時間計測を区別します。Lean の定理は、Rust の実行経路、浮動小数点誤差、モデルの物理的妥当性まで保証するものではありません。

## 参加するには

既存の研究成果の上に、もう一つの選択肢を作りたいと考えています。実装だけでなく、物理モデルの提案、参照データ、独立した比較、反例、形式証明、実行例も貢献です。人間とエージェントの変更は同じ基準で検証します。[プロジェクト紹介全文（韓国語）](docs/baandi-introduction.ko.md)

## 開発状況

BAANDIは依然として実験段階であり、科学的結論には独立した検証が必要です。シリコンの絶縁体ワークフローに加え、検証が限られた共線スピン、Fermi–Dirac占有、力/応力、非分極の固定占有緩和を実装しています。自由モーメントPBEは未認定のままで、厳密オラクルへのフォールバックを使います。

最近の作業、2026-11-26 から 2026-12-13(詳細は下の表とリンク先のADRを参照):

- **RPAとcRPA。** 多バンドNSCF(R1、[ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md))、誘電行列(R2、[ADR 0054](docs/decisions/0054-response-chi0-conventions.md))、ACFDT–RPA相関エネルギー(R3、[ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md))は、dev08でのQuantum ESPRESSO、Yambo、ABINITの実計算との比較を経て受理されました(結果は下記)。ステージR4では `baandi subspace`(原子軌道射影、[ADR 0059](docs/decisions/0059-subspace-atomic-projection.md))、`baandi wannier-export`(Wannier90ファイルとゲージの取り込み、[ADR 0060](docs/decisions/0060-wannier90-file-interface.md))、`baandi crpa`(Madelung q = 0 ヘッドを持つ制約付きRPAのスライス1、[ADR 0063](docs/decisions/0063-crpa-conventions.md))が追加されました。Fermi–Dirac占有の金属に対応しています。R4にはSrVO3のRESPACK比較があります。QE `projwfc.x`とWannier90の射影・ゲージ規約は別途確認してください。
- **緩和。** イオンの停止規則は原子力のノルムで、FIREはASE単位を使います([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md))。緩和中のSCF閾値の既定値は力の許容値に連動します([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md))。オプトインの前処理付きL-BFGS、`method = "precon_lbfgs"`([ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md)、Proposed)は、dev08ベンチマークの大半のケースでBFGSより少ない評価回数で済みました(状況表を参照)。対称性の開始チェックは、クリップされた対称な原子の開始配置を拒否しなくなりました。
- **implicit solvation、grand-canonical DFT、およびQM/MM / DFT-CES(2)埋め込み(Track BとTrack C)。** 拡張可能DFT計画([決定ログ](docs/research/extensible-dft/decision-log.md))は、自己無撞着なimplicit solvation([ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md)、2026-11-29)、固定電位のgrand-canonical DFT([ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md)、2026-11-30)、および周期的静電QM/MM、DFT-CES(2) 3Dグリッド結合と減算型QM/MLIP([ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)、2026-11-30)をmainに統合し、それぞれ `formal/` 以下にLean 4による証明があります(合計 80 個の公理チェック済み命題、[形式検証マップ](docs/research/extensible-dft/formal-verification-map.md))。オプションの平面波/原子軌道混合ソルバー(Track A)も main にあります。対応範囲はロードマップを参照してください。
- **使いやすさ。** 入口は一つ: `baandi` は `input.toml` の `[task]` で選ばれたジョブを実行し、`progress.jsonl` ストリームを書き出し、`baandi watch` が実行中または終了したジョブを表示します([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md)、Proposed)。入力にはコンパクトな `[structure]` テーブル、またはPOSCARや拡張XYZファイルを直接使えます。DFT-D3分散補正([ADR 0048](docs/decisions/0048-dftd3-dispersion.md))はオプションのビルドフィーチャーです。
- **速度と汎用性。** 高速化されたリファレンスパスは、k点メッシュ、スピン、Fermi–Dirac計算をカバーするようになりました(MPI下のk点プール、結晶群全体による点ごとのk縮約、より高速な力と応力、既定で有効な検証予測子)。測定された効果は[docs/performance/](docs/performance/)と状況表を参照してください。Materials Projectキャンペーンでは、29 個の構造をQuantum ESPRESSO 7.6と比較しました(結果は下記)。

ビルド手順、入力例、CLIの実行方法、Quantum ESPRESSOとの比較の再現方法は[docs/getting-started.md](docs/getting-started.md)にあります。ドキュメント全体の地図は[docs/INDEX.md](docs/INDEX.md)です。

## 使い方

固定されたRustツールチェーンでビルドします([前提条件](docs/getting-started.md)を参照)。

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

最小の実行では `results.json`(エネルギー、固有値、収束、来歴)、`density.bin`、`density.json` が書き出されます。終了ステータスと検証結果を確認してください。終了コード 3 は予算の使い切りを意味します。既存の通常の実行出力は上書きされます。本番用ドライバーはReferenceで、厳密オラクルは明示的な検証ツールです。

`baandi` は一つのプログラムです([CLI](docs/cli.md#running-and-monitoring)、ADR 0053)。`input.toml` のあるディレクトリで、引数なしの `baandi`(または `baandi FILE.toml` / `baandi -i FILE.toml`)は `[task]` テーブルで選ばれたジョブ(`scf`、`relax`、`cell-relax`、`bands`、`dos`、`nscf`、`dielectric`、`rpa`、`subspace`、`wannier-export`、`crpa`、`md`, `phonon`, `transport`, `workflow`, `negf-poisson-3d-model`, `negf`)を実行します。上のサブコマンドは別名として残ります。すべてのジョブは `progress.jsonl` を書き出し、`baandi watch [DIR]` が実行中または最終の状態を表示します(テキスト表示は `--plain`)。構造は `[system]`、コンパクトな `[structure]` テーブル、または実行ファイルが読み込むPOSCARや拡張XYZファイル(`[structure] file = "POSCAR"`、例 15)として与えられます。

対応するNC UPF v2ファイルは[QEのライブラリ](https://www.quantum-espresso.org/pseudopotentials/)または[PseudoDojo](https://www.pseudo-dojo.org/)から用意してください。各チュートリアルに使用ファイルと制約が書かれています。擬ポテンシャルは配布していません。`PSEUDO_DIR` は準備用ヘルパーが使うもので、CLIは使いません。TOMLのパスは明示的で、環境変数は展開されません。[UPF対応](docs/upf-support.md)、[MPI](docs/wiki/mpi.md)、[MKLの設定](docs/howto-mkl.md)を参照してください。

| 例 | ワークフロー |
| --- | --- |
| [01-si-gamma-lda](examples/01-si-gamma-lda/) | Si Gamma LDAのエネルギーと固有値 |
| [02-si-kmesh](examples/02-si-kmesh/) | 対称性を用いたSiのMonkhorst–Packメッシュ |
| [03-si-pbe](examples/03-si-pbe/) | Si PBEとNLCC |
| [04-bands-dos](examples/04-bands-dos/) | バンド経路と状態密度 |
| [05-al-metal-fd](examples/05-al-metal-fd/) | Fermi–Dirac占有によるAl金属 |
| [06-fe-spin](examples/06-fe-spin/) | 固定モーメントによるFeの共線スピン |
| [07-forces-relax](examples/07-forces-relax/) | 変位したSi8の力、応力、イオン緩和 |
| [08-cell-relax](examples/08-cell-relax/) | Siの可変セル緩和 |
| [09-checkpoint-restart](examples/09-checkpoint-restart/) | マップ境界でのチェックポイントと再開 |
| [10-observe](examples/10-observe/) | SCFイベントストリームの観測 |
| [11-python](examples/11-python/) | Pythonの一括実行、力、ステップ実行API |
| [12-mpi](examples/12-mpi/) | 同じSi入力でのMPI |
| [13-strict-oracle](examples/13-strict-oracle/) | 検証用の厳密オラクル |
| [14-structure-file](examples/14-structure-file/) | 構造ファイルまたはMaterials Project IDから入力へ(`baandi-convert`) |
| [15-poscar-input](examples/15-poscar-input/) | 実行ファイルによるPOSCARの読み込み、selective dynamicsを緩和の拘束として使用 |
| [16-implicit-solvation](examples/16-implicit-solvation/) | 暗黙的水溶媒中のH2O(一般化Poisson / VASPsol、ADR 0061) |
| [17-grand-canonical-dft](examples/17-grand-canonical-dft/) | LPB水溶液中で化学ポテンシャルを固定したO2のgrand-canonical DFT(ADR 0062) |
| [18-qmmm-embedding](examples/18-qmmm-embedding/) | ガウス広がりMM電荷と点MM電荷を用いたH2Oの周期的静電QM/MM(ADR 0064) |
| [19-dft-ces-and-qmmlip](examples/19-dft-ces-and-qmmlip/) | H2OのDFT-CES(2) 3Dグリッド結合、静電ポテンシャルのcube出力、および減算型QM/MLIP(ADR 0064) |
| [20-workflow-bands-dos](examples/20-workflow-bands-dos/) | 検証済みのSCF結果をバンドとDOSで共有 |
| [21-negf-poisson-3d-model](examples/21-negf-poisson-3d-model/) | UPF不要の自己無撞着3D Hartree強束縛モデル |

コマンドと出力は[例](examples/README.md)を参照してください。収束と材料ごとの精度は別途確認してください。
[Python](examples/11-python/)は `baandi-py` バインディングを使います。[MCP](crates/baandi-mcp/README.md)はホスト組み込みのツールアダプタで、入力を読み込む単独の実行ファイルはありません。詳しくは[はじめに](docs/getting-started.md)、[CLI](docs/cli.md)、[ユーザーガイド](docs/user/)を参照してください。

<!-- translated-status:begin -->

<a id="what-baandi-can-do-today"></a>
## BAANDIで現在できること

> このセクションは、README.md の自動生成された英語セクション(`scripts/make_readme_figures.py` が生成)を翻訳した写しで、ベースコミット 6f8811af をもとに 2026-12-28 に作成しました。数値や表現が異なる場合は英語版の [README.md](README.md) が正です。

2026-12-28 時点の状況。計算を実行する人向けに書かれています。出典: `docs/feature-status.json`(このセクションは `scripts/make_readme_figures.py` が生成します)。

**現在使える用途:** LDAまたはPBEによる、Gammaまたはkメッシュ上の絶縁体周期系の全エネルギー、固有値、電子密度。再現可能な実行: 結果ファイルにはハッシュ、オプション、エネルギー監査が記録されます。非分極・固定占有系の固定セルのイオン緩和(オプトインの前処理付きL-BFGSオプティマイザを含む)。対応する非分極PBE/LDAセクターでのimplicit solvent、固定電位(grand-canonical)、静電QM/MM、およびDFT-CES(2)計算。実験的な応答ワークフロー: 多バンドNSCF、テスト済みの設定での誘電率とRPA相関エネルギー、Wannier90ファイル交換を伴う局在軌道射影。

**まだ使えないもの:** 磁性体・金属全般の精度、汎用のDFT+UまたはcRPAパラメータ、スピンまたは有限温度での緩和、ハイブリッド汎関数。スピン、NLCC、Fermi–Diracの検証は限定的です。

**速度:** 現在の計時に関する主張は、docs/performance/comparison-rules.md と docs/performance/qe-vs-baandi-current.md にある日付付きの同一モデルの表と条件一致プロトコルに基づきます。2026-11-05 の中継結果は以前の実装を表すもので、現在のリファレンスドライバーの性能ではありません。実数Gammaパスと MPIパスは実装済みです。最新のdev08スナップショット、MPI 8 ランク対QE MPI 8 ランク、それぞれ一回の実行(2026-11-26、[試行台帳](docs/performance/attempts-ledger.md)): BAANDIの経過時間/QEの経過時間は、検証オフで 1.06x(si64)と 1.09x(si128)、検証オンで 1.49x と 1.40x。目標は検証オフで 0.90x です。

### 現在使える機能

| 分野 | 機能 | 備考 |
|---|---|---|
| 物理 | 平面波によるKohn-Sham DFT | 周期系のNC平面波Kohn–Sham DFT。非分極と対応する共線セクター、占有/XCの制約は文書化済み。 |
| 物理 | LDA(Perdew-Zunger)とPBE(GGA) | PBEはxcxライブラリによる。同じ擬ポテンシャルでQEと比較テスト済み。 |
| 物理 | 固定占有の絶縁体 | 固定占有には、サンプリングされたバンドギャップが必要。部分占有には別のFermi-Diracオプションを使用。 |
| k点 | Gamma、Monkhorst-Packグリッド(シフトあり/なし)、明示的なkリスト | 時間反転とオプトインの結晶対称性による縮約。モデル、メッシュ、FFTグリッドを保存する操作のみ。[証拠](tests/reference/symmetry/evidence.json)。 |
| SCF | Broyden/単純密度混合とリファレンスDavidson | Broyden/単純密度混合とリファレンスDavidson。beta 0.7/history 8、閾値 5e-9 Ha、検証は既定で有効。StrictOracleは明示的な検証経路であり、一時的なG4Dフォールバック。検証済みのstandardは厳密認証ではない。2026-11-29 以降、検証ステップは既定で応答予測子を使用(GV1。dev08 A/B: 検証の失敗試行 10 -> 2、経過時間の中央値の比 0.986)。 |
| 入力 | 一つのTOMLファイル。単位(Ha、Ry、eV、Angstrom、Bohr、...)と 1/4 や 5.43/2 Angstrom のような式 | 誤った入力は、問題のあるキーパス付きで拒否される。 |
| 出力 | results.json(エネルギー、固有値、収束履歴、来歴)と電子密度(バイナリ + メタデータ) | すべての実行で入力と擬ポテンシャルのハッシュを記録。 |
| 速度 | スレッド予算と決定論性 | [scf] threads = N によるスレッド予算(既定 1)。同一ビルド/バックエンドの決定論性は、MPIランク数に関する精度とは別に確認。リファレンスのk/スピン/FD処理はMPI下で分散される。 |
| 検証 | シリコンでQuantum ESPRESSO 7.6と一致(エネルギー、固有値、kグリッド、PBE) | 下記の検証結果を参照。今のところ一つのセルと一つの擬ポテンシャルのみ。 |
| 出力 | バンド構造と状態密度(CSV、SVG図、QE/VASP形式のファイル) | `bands` と `dos` サブコマンド: CSV、SVG、QE形式とVASP形式のファイル。固定密度の非自己無撞着計算。リポジトリのテストで確認。 |
| 出力 | 電子密度、ELF、ポテンシャルをcube、XSF、CHGCAR、VTKファイルで出力 | Cube、XSF、CHGCAR、VTKの書き出し。VESTA、VMD、ParaViewなどのビューアで開ける。テストでフォーマット仕様と照合。 |
| 堅牢性 | リファレンスの収束と、歴史的なバッファバンド回復 | リファレンスの収束はDavidsonのRitz変化スケジュール、Broyden混合、独立した検証を使う。歴史的なバッファバンド回復はオラクルの証拠であり、本番用のチューニング手法ではない。 |
| 使いやすさ | 入力の事前チェック: 元素と擬ポテンシャルの対応、SCF設定、何を計算するかの平易な要約 | `validate` は元素と擬ポテンシャルの対応とSCF設定を確認し、平易な要約を表示する。SCFは実行しない。 |
| 速度 | FFTと行列積のためのオプションのIntel MKLバックエンド(コンパイル時に選択) | オプションのIntel MKL FFT/行列バックエンドはコンパイル時フィーチャーの背後に実装済み。既定のビルドは純Rust。エンドツーエンドの測定とその制約は、日付付きの同一モデルのdev08表を参照。 |
| 速度 | オプトインのリファレンスRMM、リファレンスラダー、単純/TF前処理 | リファレンスRMMとリファレンスラダーは、独立したオプトインのアルゴリズムのまま。リファレンスの前処理は単純またはTF。採用済みのリファレンスのロールバック分岐と却下された実験はD3で廃止された。残した選択肢は現在のスイッチ一覧に記載。 |
| ランタイム | リファレンスランタイム、チェックポイント v2、Python/ASE、ホスト組み込みMCP | リファレンスのステッパー/ランタイム、観測・監督付きCLI、チェックポイント v2、Pythonのステップ実行、ホスト組み込みMCPは、文書化された制約付きで実装済み。レガシーの予算回復の証拠は歴史的なもの。リファレンスでの予算延長による回復は非対応。数値コアはLLM/ネットワークに依存しない。 |
| 入力 | ライセンスとSHA-256のチェック付きのオフライン擬ポテンシャルレジストリ | `pseudo` サブコマンド。擬ポテンシャルファイルはリポジトリに同梱しない。 |
| 物理 | Fermi-Dirac占有と化学ポテンシャル | 対応する非分極/共線モデルのFermi–Dirac占有と化学ポテンシャル。検証は限定的で、空バンドのチェックあり。リファレンスの固定カットオフ電子ステッパーは厳密なチェックポイント v2 に対応。ウォームインポートとレガシー v1 のFD再開は使えない。自由モーメントPBEはG4Dオラクルのフォールバックを使う。解析的な合成オラクルとAlのスモーク実行のみで、QEとの金属の比較はない。[証拠](tests/reference/occupations/summary.json)。 |
| 物理 | アップ/ダウン電子数を固定した共線スピン | LDA-PWとPBE。合成の解析的オラクルとゼロモーメントのオラクル。検証済みの磁性材料の基底状態はない。非共線とスピン軌道は使えない。[証拠](crates/dft-engine/tests/collinear-evidence.json)。 |
| 物理 | Grimme DFT-D3分散補正(BJおよびゼロ減衰) | オプションのビルド(`--features dftd3`)で、公式のsimple-dftd3 1.7.0ライブラリを実行時に読み込む。SCFの後でエネルギー、力、応力、緩和に加算。s-dftd3プログラムと 1e-16 Ha まで、有限差分と 1e-10 Ha/Bohr まで一致。QE vdw_corr='dft-d3' との比較は未実施。[ADR](docs/decisions/0048-dftd3-dispersion.md)。 |
| 物理 | 非線形内殻補正とPseudoDojo NCファイル対応 | 独立したヘッダチェックと合成NLCCオラクル。Si/MgOのバルクのスモーク実行、QEとの比較は未実施。データセットは未認定のまま。ultrasoftとPAWのファイルは別の行に記載。[証拠](tests/reference/datasets/p13c-status.json)。 |
| 物理 | 原子に働く力 | NC LDA/PBE、NLCC、固定スピンとFermi-Dirac。検証済みのstandard状態(既定)または厳密認証済みの状態から計算。エネルギーの有限差分と独立したスカラーのチェック。これらの検証例はQEと未比較。[証拠](tests/reference/forces/manifest.json)。 |
| 物理 | 空間群の対称性(k点の縮約、密度の対称化) | オプトインのk点縮約と密度の対称化。全/縮約、スピン、有限温度のチェック。磁気的なスピン入れ替えは非対応。QEとの比較は未実施。[証拠](tests/reference/symmetry/evidence.json)。 |
| 応答 | 多バンドNSCF、誘電応答、ACFDT–RPA相関エネルギー | 実験的な `nscf`、`dielectric`、`rpa` ワークフロー。[R1–R3 の比較](#rpa-building-blocks-many-bands-dielectric-constant-correlation-energy)は、テストした設定と規約に適用される。 |
| 局在軌道 | 原子軌道射影とWannier90ファイル交換 | `subspace` は平面波状態を局在軌道に射影し、実空間のホッピングを出力する。`wannier-export` は外部のWannier90向けの入力を書き出し、そのゲージを `subspace` で読み込める。Fermi-Diracの金属と共線スピンに対応。縮退した組を分割するバンド窓は拒否される。[外部との比較](tests/reference/response/r4/README.md)は未実施。 |
| 静電 | 自己無撞着な連続体implicit solvation(一般化Poisson、線形化Poisson-Boltzmann) | オプションの `[solvation]` 入力。[ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md)で受理され、2026-11-29 にmainへ統合。エネルギー、力、応力に溶媒和の項を含む。`[solvation]` がなければ、結果は純粋な平面波パスとビット単位で同一。厳密オラクルとレガシーのスピン/有限温度パスでは拒否される。PseudoDojo PBEの水分子で有限差分と照合(力の誤差 2.8e-8 Ha/Bohr)し、厳密な恒等式についての 24 個のLean 4による証明あり。他の溶媒和コードや実験との比較はまだない。[報告](docs/research/extensible-dft/gate4-scf-report.md)。 |
| 静電 | implicit solvent中のgrand-canonical(電極電位固定)DFT | 線形化Poisson-Boltzmann溶媒中の帯電セルに対する、`[occupations]` でのオプションの化学ポテンシャル固定(kappa > 0 が必要)。[ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md)、2026-11-30 にmainへ統合。実擬ポテンシャルを用いたLPB水中のO2のスイープ(単調なmuスイープ、Maxwell関係の誤差 1.4e-9 e)と、公理チェック済みの 59 個のLean 4 の命題で確認。実験や他のコードとは検証していない。自由モーメントと厳密オラクルのパスは拒否される。[報告](docs/research/extensible-dft/gate4-gcdft-report.md)。 |
| 速度 | MPI分散リファレンスパス | MPIはビルドフィーチャーの背後に実装済みで、その分散リファレンスパスは文書化されたゲートの下で検証済み。k点プールは既定で有効(`auto`、2026-11-27。dev08 MPI 8 ランク: 実行時間 GeTe -11 %、B12 -6 %、IrI3 変化なし。ピークメモリ -17 から -25 %)。 |
| SCF | 不動点検証付きのstandard収束プロファイル | リファレンスドライバーは、独立した検証を伴う唯一の本番用standardパス(ADR 0047)。StrictOracleは明示的な検証とG4Dの例外のために残る。P17Aの数値は、検証なしのレガシープロファイルの歴史的な証拠のまま。 |
| 物理 | 応力と圧力 | 検証済みのstandard状態(既定。応力の入力は既定で 5e-11 Ha、暫定)または厳密な状態からの、NC凍結基底での歪み微分。ASEによる歪みチェックと別個のPulay推定。実材料のSi/MgOの応力は結論が出ていない。QEとの比較は未実施。[証拠](tests/reference/stress/validation.json)。 |
| 物理 | 固定セルのイオン緩和 | BFGS(既定)、FIRE、デカルト座標の拘束。リファレンスSCFと実行中のウォームシードを使う。停止規則は原子力のノルム([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md))で、SCF閾値の既定値は力の許容値に連動([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md))。オプトインの `method = "precon_lbfgs"`(結合グラフのモデルヘシアンを用いる前処理付きL-BFGS、[ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md)、状態 Proposed): 2026-11-29 のdev08の実行では、Si8の変種、Si8AlP、水分子、63 原子のSi:Al/P空孔セルで 0.02 eV/A に到達するのに、ネイティブBFGSの 0.23-0.67x の評価回数で済み、ランダムに揺らしたMgO8では同じ回数だった。経過時間はMgO8を除いて評価回数に追従した(実行ごとに一コア、63 原子のセルでは実行ごとに 4 スレッド)。これは少数のケースであり、一般的な高速化の主張ではない。オプティマイザの再開はオプティマイザの状態を復元するが、リファレンスの軌道シードを欠き、新たな原子初期配置へのフォールバックを記録する。CLIでのスピン/FD緩和は使えない。Gammaのみ のMgOはバルクの認定ではない。QEとの比較は未実施。[証拠](tests/reference/relaxation/manifest.json)、[前処理付きL-BFGSの実行](tests/reference/relax-precon/dev08-2026-11-29/)。 |
| 物理 | セル緩和 | 可変セル緩和は、Miller/FFTの台を凍結したリファレンスドライバーを使い、最後に公称カットオフで再構築する。歴史的な合成/等方的Si/MgOの再構築+仕上げの証拠は元のドライバーのまま。gen19 はリファレンス/レガシーの格子の差 6.3e-8 Bohr、圧力の差 2.3e-9 Ha/Bohr^3 を報告。シフトメッシュでの全テンソルの対称性とカットオフ収束は未確立。QEとの比較は未実施。[歴史的な証拠](tests/reference/relaxation/cell/validation.json)、[gen19 の中継結果と制約](docs/decisions/0047-reference-driver-single-path.md#evidence-gen14gen28)。 |
| 物理 | ultrasoft(USPP)とPAW擬ポテンシャル: SCF、力、応力、緩和 | SCFはLDA/PBE、共線スピン、Fermi–Dirac占有、kメッシュ、MPIに対応します。下記のQE 7.6との力と応力の比較16件では対称性を無効にしました。PBE PAWの絶対エネルギーは未検証です。結晶対称性を使う力とMiller指数固定の応力には非スピン分極、固定占有、単一密度格子が必要です。 [検証記録](tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md) |
| マルチスケール | 静電QM/MM、DFT-CES(2) 3Dグリッド結合、減算型QM/MLIP(Track C) | オプションの `[embedding]` 入力(厳密な周期的QM-MM Ewald交差和を伴う点MM電荷およびガウス広がりMM電荷、またはDFT-CES(2)の `rho_mm_cube` / `v_pauli_cube` 3Dグリッドとゼロ平均の `electrostatic_potential` `.cube` エクスポート)、PBC対応のアフィンリンク原子射影を備えたPythonの `SubtractiveQMMM` と `DftCesDriver`。[ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)で受理され、2026-11-30 にmainへ統合。`[embedding]` がなければ、結果は純粋な平面波の実行とビット単位で同一(PseudoDojo PBE H2Oで |dE|=0、max|dF|=0)。実擬ポテンシャルを用いたPseudoDojo PBE H2Oで中心有限差分と照合(QM力の誤差 7.0e-7 Ha/Bohr、ガウス広がり/点MM力の誤差 7.2e-9 および 5.7e-9 Ha/Bohr、DFT-CES(2) QM力の誤差 6.3e-7 Ha/Bohr、MPI 1 対 4 ランクの差 6.6e-13 Ha 以内)し、21 個のLean 4による証明(溶媒和、grand-canonical、cRPA、埋め込みの全体で合計 80 個の公理チェック済み命題)あり。溶媒和、grand-canonical、symmetry!=off、応力、厳密オラクルのパスでは拒否される。他のQM/MMコードやDFT-CESコードとの比較はまだない。 |
| 基底 | 平面波と原子軌道の混合(PW+AO)ソルバー | `[mixed_basis]` による結合変分 PW+AO SCF。非スピン分極の Γ点・k点メッシュ、固定または Fermi–Dirac 占有、LDA/PBE、MPI の k 点分散に対応。 解析的 Pulay 力と、固定占有での固定セル原子位置緩和。SCF 後の AO 射影と異なり、SCF の基底そのものを変える。 [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md). |
| 動力学 | 固定セルNVE/NVT-CSVR BOMDと調和フォノン | 対称性を切ったNC純粋PW。サイズ制限付きrestart v3 と追記専用19列CSV。旧v1/v2には元の実行ファイルが必要です。標準は中心差分、NLCCなしのギャップLDAには単一ランクDFPTを選べます。 [範囲](docs/reference/agent-capabilities.md#phonons-and-md). |
| SCF | Dudarev DFT+U | ReferenceのスピンまたはFermi–Dirac SCF。非磁性NC PW+AO Fermi–Diracは別経路。活性Uの力とMiller基底を固定した応力は、固定占有の直列NC純PWで、atomicとortho-atomic射影子に対応します。活性Uでの構造緩和、Pulay評価、PW+AO、複数ランクでの微分は非対応です。 [力](https://github.com/chaeeundad/baandi/pull/208) · [応力](https://github.com/chaeeundad/baandi/pull/261). 共線スピンのNC PW+AOでも一部のSCFとV_Uを固定したバンド、DOS、NSCFに対応します。 [検証記録](https://github.com/chaeeundad/baandi/pull/255) |
| 物理 | USPP/PAW · 固定密度でのバンド、DOS、NSCF | 絶縁体で非スピン分極、固定占有、Davidson法を使い、対称性を無効にします。単一格子と二重格子に対応します。PAWではSCFの射影子対の占有行列を固定します。バンドのチェックポイントは使えません。 [検証記録](tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md) |
| 輸送 | `baandi negf-bulk` | 正規直交基底でゼロバイアスのバルク透過率を求める実験機能です。 [検証記録](docs/validation/negf-phase2-p2a.md) · [接合 (`baandi negf-device`)](docs/validation/negf-phase2-p2b.md) · [ハミルトニアン固定の電流 (`baandi negf-iv`)](docs/validation/negf-phase3-iv.md) |
| 輸送 | 正規直交固定H NEGFワークフロー | 名前付き透過率・I–V計算: `baandi transport-gnr.toml` (`[task] type = "negf"`); 単一ランク純Rust faerでは同じ生成元のキャッシュをDFTなしに再利用できます。非直交固定Hと共線スピン/TMRはライブラリ専用でTOMLオプションではありません。SOC、スピン反転、デバイス全体のDFT SCFは未対応です。 [ワークフロー](docs/reference/negf-workflow.md) · [ライブラリ](docs/validation/negf-phase4ab-nonortho-spin.md) |
| 輸送 | `baandi negf-poisson-3d-model` | 正規直交基底の単一ランク自己無撞着Hartree強束縛モデルです。デバイス全体のDFT計算は対象外です。 [モデル入力](examples/21-negf-poisson-3d-model/README.md) |
| 物理 | `baandi kkr` | 非磁性球面ASAと単一サイトCPAの実験機能です。Ag50Pd50には収束済みの純Agと純Pdのチェックポイントを使ってください。原子初期値では失敗する場合があります。 [検証記録](docs/validation/kkr-cpa-threeway-report.md) |
| 輸送 | `baandi transport` | 検証したNaとn型MgOでの直列NCバルクCRTAです。300 Kのp型MgOには別のWannier部分空間経路が必要です。 [CRTA](docs/validation/transport-t1-crta.md) · [MgO](docs/research/transport-t2-wannier-subspace.md) |
| CLI | 共有TOML | 単一ランクの非磁性固定占有純粋PWでバンドとDOSがSCFを共有します。 [範囲](docs/architecture/shared-toml-workflows.md). |
| CES | DFT-CES/CES2 | ASE、複数ランクLAMMPS、永続セッション、メモリ内格子交換は実験機能です。集団QM MPIは固定構造の非磁性NC純粋PWに限定されます。 |

### 現在開発中

| 分野 | 機能 | 備考 |
|---|---|---|
| 使いやすさ | 構造と入力のインポーター、Materials Projectの検索、ライセンスとハッシュのチェック付き擬ポテンシャルのダウンロード、ガイド付きまたは自然言語風のCLI | `baandi-convert`(ワークステーション側、ASEで検証済み)は、構造ファイルまたはMaterials Project IDを入力に変換する([例 14](examples/14-structure-file/))。入口となる `baandi` は `input.toml` の `[task]` で選ばれたジョブを実行する([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md)、Proposed)。実行ファイルはコンパクトな `[structure]` テーブルとPOSCARや拡張XYZファイルをネイティブに読み、selective dynamicsを緩和の拘束として扱う([例 15](examples/15-poscar-input/))。すべてのジョブは `progress.jsonl` ストリームを書き出し、`baandi watch` がそれをリアルタイムに表示する。擬ポテンシャルのダウンロードとガイド付きまたは自然言語のCLIはまだ設計中。 |
| 基盤 | 汎用のベンチマークと堅牢性のスイート(シリコン専用ではない) | 多様なセル形状、バンド数、擬ポテンシャルで速度と既定値を判断するために使う。 |
| 応答 | cRPAの遮蔽相互作用パラメータ | 実験的な `crpa` ワークフロー、スライス1([ADR 0063](docs/decisions/0063-crpa-conventions.md)): 制約付きchi0(weighted、bandまたはnone)、既定でMadelung q = 0 ヘッド、KanamoriとHubbardへの縮約を伴う裸および遮蔽されたU/Vテンソル。原子軌道またはWannier90の部分空間上で、絶縁体とFermi-Diracの金属に対応。 SrVO3の試験的なRESPACK比較では裸のUに差が残り、汎用のU/Jは未検証です。 [検証記録](tests/reference/response/crpa/dev08-2026-12-01/README.md) · [RPA/cRPA](docs/roadmap/rpa-crpa-plan.md). |
| 速度 | オプションのGPUアクセラレーション | 最初の目標は、単一の NVIDIA H200 上でノルム保存型 (NC) PBE SCF 計算と固定点検証を FP64 で行うことです。現時点でサポート対象の GPU 実行環境や GPU ベンチマーク結果はありません。 [#163](https://github.com/chaeeundad/baandi/issues/163) |

### 計画中、まだ使えないもの

| 分野 | 機能 | 備考 |
|---|---|---|
| 物理 | meta-GGA、ハイブリッド汎関数 | ロードマップと検証オラクルは docs/research/xc-and-manybody-roadmap.md にある。 |
| 手法 | 電子状態の地形探索: 複数の自己無撞着解、状態の比較、分岐の追跡 | 設計は docs/roadmap/esle.md。ベースラインの完成後に開始。 |

<!-- translated-status:end -->

<!-- translated-validation:begin -->

## 検証結果

> このセクションは、README.md の自動生成された英語セクション(`scripts/make_readme_figures.py` が生成)を翻訳した写しで、ベースコミット 6f8811af をもとに 2026-12-28 に作成しました。数値や表現が異なる場合は英語版の [README.md](README.md) が正です。

`tests/reference` に保存された証拠とリンク先の共線スピンの報告から、`scripts/make_readme_figures.py` が生成します(手で編集しないでください)。参照: リモートサーバーで実行したQuantum ESPRESSO 7.6([検証記録](docs/validation.md)を参照)。保存されているQEの表とカットオフスキャンは、現在のリファレンスドライバーではなく、歴史的なレガシードライバーで生成されたものです。下記のQEとの比較は一つのセル(Siダイヤモンド構造)と、由来が未確認の一つの擬ポテンシャルを対象としたもので、一般的な材料の精度についての主張ではありません。

![カットオフに対する全エネルギー](docs/img/cutoff-scan.svg)

| チェック(Si、30 Ry、両コードで同じ擬ポテンシャル) | k点 | QEの反復回数 | エネルギー差(Ha/atom) | 固有値の最大差(Ha) | 許容値(エネルギー / 固有値) | 状態 |
|---|---|---|---|---|---|---|
| LDA Gammaのみ | 1 | 11 | 1.28e-06 | 1.27e-06 | 1e-4 / 1e-3 | 合格 |
| LDA 2x2x2 | 8 | 9 | 1.28e-06 | 1.99e-06 | 1e-4 / 1e-3 | 合格 |
| LDA 2x2x2、シフトあり | 4 | 9 | 1.28e-06 | 1.77e-06 | 1e-4 / 1e-3 | 合格 |
| LDA 4x4x4、シフトあり | 32 | 8 | 1.28e-06 | 2.10e-06 | 1e-4 / 1e-3 | 合格 |
| PBE Gamma(上書き) | 1 | 12 | 1.70e-06 | 1.27e-06 | 1e-4 / 1e-3 | 合格 |
| PBE 2x2x2、シフトあり(上書き) | 4 | 9 | 1.69e-06 | 1.82e-06 | 1e-4 / 1e-3 | 合格 |

![k点の比較](docs/img/kpoint-comparison.svg)

カットオフスキャン: 20 から 80 Ry までの 7 つのカットオフ。QEとのエネルギー差はどのカットオフでも同じ(セルあたり 2.54 から 2.57 micro-Ha)で、G=0 の局所ポテンシャル積分の規約で説明される一定のオフセットです(検証記録 R4)。4x4x4 とPBEの証拠は中継されたテキストの要約で、その他のLDAの実行はハッシュ検証済みのファイル全体の出力です。PBEの行はLDA擬ポテンシャルに対してQEの `input_dft = 'pbe'` の上書きを使っています。これはPBE実装のコード間の整合性テストであり、この擬ポテンシャルに対する物理的に意味のあるPBEの結果ではありません。

### 共線スピン: アップ/ダウン電子数の固定

LDA-PWとPBEの合成チェック: 23 個のゼロモーメント計算が非分極エンジンを再現し、エネルギーの最大差は 6.66e-15 Ha、密度の距離は 6.04e-14 Bohr^-3/2 です。残りの 1 ケースは同じ非絶縁体の拒否を返します。独立した解析的な交換/PW92 の式によるエネルギーの最大誤差は 7.08e-15 Ha/electron、有限差分によるポテンシャルとの差は最大 1.39e-11 Ha です。これらは固定されたスピン占有数をテストするもので、磁性材料の基底状態やQEとの一致をテストするものではありません。[`crates/dft-engine/tests/collinear-evidence.json`](crates/dft-engine/tests/collinear-evidence.json)。

### 非線形内殻補正とPseudoDojoファイル

Rustと独立したPythonのヘッダ読み取りは 5 ファイル(O、Ni、Al、Mg、Si)で一致します。ヘッダの一致はデータセットの認定ではありません。[`tests/reference/datasets/pseudodojo-headers.json`](tests/reference/datasets/pseudodojo-headers.json)。

合成のGaussian内殻変換は解析式と相対誤差 8.33e-16 まで一致し、局在XCポテンシャルは有限差分と 7.25e-12 Ha まで一致します。その後の密度フロアの微分チェックの最大誤差は 2.23e-10 Ha Bohr^3 です。[`tests/reference/datasets/p13c-status.json`](tests/reference/datasets/p13c-status.json)、[`tests/reference/materials/verification.json`](tests/reference/materials/verification.json)。

制約: 合成PBEセルを平行移動すると、粗いグリッドでエネルギーが 3.08e-06 Ha 変化し(1e-07 Ha の上限を満たさない)、グリッドを細かくすると 5.17e-09 Ha まで下がります。保存された孤立原子の計算には失敗が含まれます。すべてのデータセットは、移植性、ゴースト状態、カットオフ収束について未認定のままです。NLCCのチェックポイント保存は歴史的なレガシー v1 の範囲では使えません。これはリファレンス v2 への全面的な制限ではありません。検証済みのNCの力/応力の微分は下記で報告します。

### 実材料のバルク計算: SiとMgO

外部のPseudoDojoファイルを用い、正の一様な初期密度から始めたPBE計算。これらは計算が成功することの確認であり、独立した精度の参照ではありません。SiとMgOについてQEとの比較は未実施です。[`tests/reference/materials/results.json`](tests/reference/materials/results.json)。

| ケース | カットオフ(Ha) | SCF反復回数 | 全エネルギー(Ha/cell) | 電子数の誤差 | 間接ギャップ(Ha) |
|---|---:|---:|---:|---:|---:|
| si-20 | 20 | 15 | -8.462317836906 | 5.86e-14 | 0.043357 |
| si-30 | 30 | 15 | -8.462329006518 | 3.91e-14 | 0.043356 |
| si-40 | 40 | 15 | -8.462336822427 | 1.07e-14 | 0.043357 |
| mgo-40 | 40 | 18 | -76.050880851711 | 1.60e-13 | 0.234595 |
| mgo-50 | 50 | 19 | -76.050969240430 | 2.84e-14 | 0.234593 |
| mgo-60 | 60 | 19 | -76.050977170773 | 1.81e-13 | 0.234592 |

これらのサンプリングしたカットオフは、収束した材料のエネルギーやギャップを確立するものではありません。原子の重ね合わせによる初期化はまだ使えません。[範囲と検証記録](tests/reference/materials/verification.json)を参照してください。

### 最低の電子状態は本当に見つかっているか

最終的な固定ハミルトニアンでの独立したフル行列の密な対角化により、保存されたサンプリングk点で 6 つのSi/MgOのケースを確認しています。占有状態の最大誤差: 3.60e-14 Ha、バッファ状態の最大誤差: 2.84e-11 Ha。これは固有値ソルバーの確認であり、他のDFTコードとの一致の確認ではありません。[`tests/reference/spectral/summary.json`](tests/reference/spectral/summary.json)。

合成の歪んだセルでは、6 反復後に偽の成功が現れます: 占有状態の誤差 1.514952 Ha、固定Hでのバンド和の超過 27.958044 Ha。オプションの最終監査がこれを検出し、修正後の実行は収束を主張せずに 100 反復を使い切ります。バンド和の超過は補正されたSCF全エネルギーではありません。監査の既定値は `off` で、大きな演算子の探索は普遍的な完全性の証明ではありません。[`tests/reference/spectral/final/summary.json`](tests/reference/spectral/final/summary.json)、[`tests/reference/spectral/final/verification.json`](tests/reference/spectral/final/verification.json)。

### standard収束プロファイル: strictとの作業量の比較

standardの閾値: 5e-09 Ha。2026-11-16 以降、収束後に不動点検証を行うstandardパスが既定です(ADR 0043)。下の行は、検証なしのstandardプロファイルについてのP17Aの歴史的なレガシードライバーによる測定です。**standardの結果は認証されていません。** この表はBAANDIを自身のstrict実行と比較するもので、QEとの比較ではありません。エネルギー差はセルあたりで、「なし」は成功したペアがないことを意味します。失敗した実行も作業量を保持しています。[`tests/reference/perf/p17a/final-report.json`](tests/reference/perf/p17a/final-report.json)。

| ケース | 状態 strict / standard | SCF反復回数 strict / standard | Davidsonステップ strict / standard | E standard - E strict (Ha) |
|---|---|---:|---:|---:|
| si8 | ok / ok | 15 / 14 | 345 / 69 | +1.00e-09 |
| k444s | ok / ok | 10 / 9 | 1827 / 866 | +1.33e-10 |
| si-20 | ok / ok | 15 / 11 | 2865 / 1042 | +2.59e-10 |
| mgo-40 | ok / ok | 18 / 13 | 1306 / 609 | +1.50e-10 |
| syn20-skew | ok / failed | 6 / 100 | 15 / 212 | なし |
| syn4-elongated | ok / ok | 9 / 9 | 31 / 28 | +9.03e-10 |
| syn4-slab | failed / failed | 100 / 13 | 539 / 57 | なし |
| syn16-gamma | ok / ok | 10 / 7 | 69 / 24 | +3.66e-10 |
| syn16-k211 | failed / failed | 100 / 100 | 622 / 442 | なし |

strictの成功だけではスペクトルの完全性は証明されません(上記の歪んだセルの結果を参照)。閾値の較正は中継されたQEの推定誤差を使っており、独立に再現した同精度の測定ではありません。Macでの計時は観測値であり、サーバーでの高速化の主張ではありません。[`tests/reference/perf/p17a/default-freeze.json`](tests/reference/perf/p17a/default-freeze.json)。

### 有限温度のFermi-Dirac占有

参照: 独立した解析的な占有/エントロピーの式、自由エネルギーの有限差分、同じエンジンの固定占有での低温極限。QEとの比較はありません。[`tests/reference/occupations/summary.json`](tests/reference/occupations/summary.json)、[`tests/reference/occupations/verification.json`](tests/reference/occupations/verification.json)。

合成SCF: E = -0.461893304214 Ha、F = -0.475756247825 Ha、S/kB = 1.386294361120、11 反復。温度-エネルギーのステップを 0.004 から 0.001 Ha に小さくすると、エントロピー微分の誤差は 5.67e-06 から 3.46e-07(無次元)に下がります。空バンドの精緻化によるFの変化は最大 1.55e-14 Ha です。kB T = 0.001 Ha では、エネルギーは固定占有と 4.44e-16 Ha 異なります。

外部ファイルによるAlのスモーク実行: kB T = 0.01 Ha、カットオフ 20 Ha、20 バンド、メッシュ 2x2x2、E = -2.308957374807 Ha、8 反復。これは検証済みの金属材料の精度ではありません。空バンドの収束は計算ごとに確認する必要があります。有限温度のチェックポイント保存は歴史的なレガシー v1 の範囲では使えません。リファレンス v2 の電子状態の継続の証拠は下で別途報告します。

### 結晶対称性: 同じ計算でより少ないk点

シフトしたSiメッシュは、時間反転による 32 個の代表点から、結晶対称性により 10 個に減ります。Macでの経過時間の中央値(それぞれ 3 サンプル): 3.328 から 1.106 s。これは観測値であり、サーバーでのベンチマークやQEとの比較ではありません。[`tests/reference/symmetry/mac-k444s.json`](tests/reference/symmetry/mac-k444s.json)。

同じエンジンでの全メッシュと縮約メッシュの比較(独立したDFTコードではありません): 7 つのSi、MgO、合成ケースでエネルギーの最大差は 5.68e-14 Ha、密度の距離は 1.58e-12 Bohr^-3/2 です。固定スピンでの差: 5.55e-17 Ha、5.36e-17 Bohr^-3/2、4.44e-16 mu_B。有限温度での差: E 1.11e-15 Ha、F 1.11e-15 Ha、密度 7.88e-16 Bohr^-3/2。[`tests/reference/symmetry/evidence.json`](tests/reference/symmetry/evidence.json)。

モデル、kメッシュ、FFTグリッドを保存する操作のみを残し、磁気的なスピン入れ替えと磁気的な反ユニタリ操作は無効にしています。[対称性の範囲](docs/validation/symmetry.md)を参照してください。QEとの比較は未実施です。

### 原子に働く力: エネルギー変化との照合

中心差分による変位の有限差分で、個々の項と収束した組み合わせを確認します。保存された変位ステップ: 0.01、0.005、0.0025 Bohr。[`tests/reference/forces/manifest.json`](tests/reference/forces/manifest.json)。

| 力のチェック | 最大差(Ha/Bohr) | 参照 |
|---|---:|---|
| Ewald | 8.06e-08 | エネルギーの有限差分 |
| 凍結した局所項 | 8.16e-09 | エネルギーの有限差分 |
| 凍結した非局所項 | 5.36e-07 | エネルギーの有限差分 |
| 収束した局所 + 非局所 | 3.05e-08 | 全エネルギーの有限差分 |
| NLCCとの組み合わせ | 5.77e-08 | 全エネルギーの有限差分 |
| PBE + NLCCの組み合わせ | 5.73e-08 | 全エネルギーの有限差分 |
| 有限温度 | 2.70e-08 | 自由エネルギーの有限差分 |
| 独立した局所 + Ewald | 5.44e-08 | スカラーエネルギーの第二の再実装、有限差分 |
| ゼロモーメントのスピン縮約 | 9.92e-16 | 非分極エンジン |

分解したMgOの正味の力の最大成分: 3.40e-09 Ha/Bohr(上限 1e-08)。同じマニフェストからの実ファイルでの結果:

| 材料 | 力と有限差分の差(Ha/Bohr) | 数値的不確かさの合計(Ha/Bohr) |
|---|---:|---:|
| Si | 5.43e-09 | 5.55e-07 |
| MgO | 2.81e-08 | 3.11e-05 |

不確かさはSCF、カットオフ、FFTグリッドのチェックを含むもので、微分の誤差ではありません。どちらの合計も、実際の力の上限 1e-04 Ha/Bohr の三分の一を下回っています。これらの結果は擬ポテンシャルの移植性を確立するものではありません。保存された実行は厳密認証済みの状態を使いました。ADR 0043 以降、力は不動点検証に合格したstandard状態(既定のパス)からも得られ、常に完全なNCの微分を伴います。これらの例は活性Uの力を検証していません。スピンと有限温度の力はエンジン/CLIにありますが、ASEアダプタはGamma/非分極のままです。[力の範囲](docs/validation/forces.md)。QEとの比較は未実施です。

Macでのコストの観測値(ケースごとに一サンプル、性能の受け入れ判定ではありません): [`tests/reference/forces/cost.json`](tests/reference/forces/cost.json)。

| ケース | SCF (s) | 力の計算 (s) | 力 / (SCF + 力) |
|---|---:|---:|---:|
| si8 | 2.554 | 1.008 | 28.30% |
| k444s | 2.439 | 0.298 | 10.88% |

### イオン緩和: 固定セルで原子を動かす

BFGS/FIREがデカルト座標の拘束付きで使えます。独立したスカラーエネルギーのスキャンに対し、圧縮/伸長した合成の初期配置は 6.04e-10 Bohr 以内で周期的な最小に到達します。これは周期モデルであり、孤立分子や大域的最小の証明ではありません。ウォームSCFと新規SCFのエネルギー差は最大 5.55e-16 Ha です。ASE BFGSとCLI BFGSの差は 3.62e-07 Bohr と 7.77e-16 Ha です。ASEはBAANDIの力を使う独立したオプティマイザで、別のDFTコードではありません。[`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json)。

Gammaのみ のSiは理想的なダイヤモンドの結合に戻ります: 最終的な原子の分率座標 (0.249999999984, 0.249999999987, 0.249999999983)、5 ステップ後、自由な力の最大値 5.57e-11 Ha/Bohr。歴史的なレガシードライバーで、受理された境界の後に再開すると、4 ステップのフィクスチャでバイト単位で同一の完全な出力ファイルが得られます。[`tests/reference/relaxation/logs/cli-all.log`](tests/reference/relaxation/logs/cli-all.log)、[`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json)。

MgOについての注意: Gammaのみ のモデルは理想的な岩塩構造から離れる方向に緩和します。新規SCFでのスカラーエネルギーのスキャンでは、理想位置で負の曲率 -0.08178 Ha/Bohr^2 が見つかります。これはバルクの構造の認定ではありません。[`tests/reference/relaxation/mgo-curvature.json`](tests/reference/relaxation/mgo-curvature.json)。CLIでのスピン分極または有限温度の緩和は非対応で、非分極の固定占有のみです(保存された実行はstrict。既定の実行はstandardパスで毎ステップ検証、ADR 0043)。[緩和の範囲](docs/validation/relaxation.md)。QEとの比較は未実施です。

![Siの緩和における力の履歴](docs/img/relaxation-forces.svg)

### 応力: セルの歪みとの照合

引張を正とする応力は、原子の分率座標と平面波インデックスの集合を凍結したまま、エネルギー(有限温度では自由エネルギー)を微分します。これは有限基底の微分の確認であり、カットオフ収束の確認ではありません。歪みのステップ: 0.002、0.001、0.0005。[`tests/reference/stress/validation.json`](tests/reference/stress/validation.json)。

歪みエネルギーの有限差分に対する個々の項(保存された最小のステップでの最大値): [`tests/reference/stress/physics-terms.log`](tests/reference/stress/physics-terms.log)。

| 項 | 差(Ha/Bohr^3) |
|---|---:|
| 運動エネルギー | 4.37e-10 |
| Ewald(背景を含む) | 5.32e-11 |
| 非局所 | 2.34e-08 |
| 局所 | 2.45e-10 |
| Hartree | 1.20e-11 |
| NLCC内殻 | 5.78e-10 |
| XC計量(LDA/PBE/スピン) | 3.33e-10 |

10 個の合成の全応力ケース(歪み/スラブ、局所/非局所、NLCC、PBE、スピン、有限温度)にわたり、最終的な歪みの最大誤差は 1.30e-09 Ha/Bohr^3、生の反対称部分のノルムの最大値は 8.57e-20 Ha/Bohr^3 です。ASE 3.26.0 の独立した数値的歪みオラクルとの差は、BAANDIのエネルギーを使って 3.67e-10 eV/Angstrom^3 です。[`tests/reference/stress/validation.json`](tests/reference/stress/validation.json)。

実ファイルでの結果は、収束した材料の応力としては依然として **結論が出ていません**。歪みの誤差が小さくても、カットオフ/k/グリッドの不確かさは取り除かれません。同じ証拠ファイル:

| ケース | 歪みの誤差(Ha/Bohr^3) | 数値的不確かさ(Ha/Bohr^3) | 状態 |
|---|---:|---:|---|
| Si-a10.2612 | 1.06e-09 | 1.14e-03 | 結論なし |
| Si-a10.6 | 7.45e-10 | 9.24e-04 | 結論なし |
| MgO-a7.96 | 5.93e-09 | 2.22e-03 | 結論なし |

別個の等方的なPulay推定はカットオフへの感度を測るものです。その二段階の幅は誤差の上限ではなく、異方的な収束を確立するものでもなく、解析的なテンソルに黙って加算されることもありません。保存された実行は厳密認証済みの状態を使いました。ADR 0043 以降、応力も不動点検証に合格したstandard状態(既定のパス。応力の入力は既定で 5e-11 Ha、暫定)から得られます。[応力の範囲](docs/validation/stress.md)。QEとの比較は未実施です。

Macでのコストの観測値、ケースごとにオン/オフ一組。解析的な時間には、力に基づく前提条件のチェックが含まれます。Pulayスキャンは別途です。[`tests/reference/stress/cost.json`](tests/reference/stress/cost.json)。

| ケース | SCF (s) | 解析的応力 (s) | 計算 / (SCF + 計算) | Pulayスキャン (s) | 追加のSCF |
|---|---:|---:|---:|---:|---:|
| si8 | 2.553 | 3.585 | 58.41% | 8.745 | 3 |
| k444s | 2.460 | 1.982 | 44.61% | 8.533 | 3 |

### セル緩和

ドライバーの来歴: 下記の保存された合成および等方的Si/MgOの再構築+仕上げの結果は、歴史的なレガシードライバーを使っています。新しいリファレンスドライバーでの測定ではありません。

合成のチェックでは、緩和した格子定数を、格子定数に対するエネルギーの独立した細かいスキャンと放物線フィット(印加圧力下のエンタルピー)と比較します。最大相対差: 9.24e-07。正方晶から立方晶への復帰: 軸の相対差 1.46e-07。力/応力を合わせた勾配は、SCFエンタルピーの方向有限差分(共役性)と照合しています: 相対誤差 5.85e-10。再開: 同一ビルドの出力ファイルはバイト単位で同一。これはセルオプティマイザの継続であり、電子状態の厳密な継続ではありません。[`tests/reference/relaxation/cell/validation.json`](tests/reference/relaxation/cell/validation.json)。

実材料の計算はPseudoDojo PBEのSiとMgOを使います。以下の凍結基底の計算は、各開始時に選ばれた平面波インデックスを保持します。最終圧力は公称カットオフで再構築した基底で改めて評価します。格子定数は慣用的な立方晶の長さです。[`tests/reference/relaxation/cell/real-followup/real-validation.json`](tests/reference/relaxation/cell/real-followup/real-validation.json)。

| 材料 | カットオフ(Ha) | シフトメッシュ | 開始(Bohr) | 緩和後の格子(Bohr) | 再構築後の最終圧力(Ha/Bohr^3) |
|---|---:|---|---:|---:|---:|
| Si | 30 | 4x4x4 | 10.054800 | 10.33446059930 | 3.715e-08 |
| Si | 30 | 4x4x4 | 10.465200 | 10.33451495242 | -1.028e-08 |
| Si | 40 | 4x4x4 | 10.054800 | 10.33435486116 | -1.130e-08 |
| Si | 40 | 4x4x4 | 10.465200 | 10.33435263854 | -9.360e-09 |
| MgO | 50 | 3x3x3 | 7.791000 | 8.03684243825 | 1.758e-07 |
| MgO | 50 | 3x3x3 | 8.109000 | 8.03699649487 | -1.158e-07 |
| MgO | 60 | 3x3x3 | 7.791000 | 8.03704564414 | -2.224e-07 |
| MgO | 60 | 3x3x3 | 8.109000 | 8.03691490880 | 2.479e-08 |

これらの凍結基底の最小のカットオフ依存性(高いカットオフ − 低いカットオフ):

| 材料 | 開始 / 公称格子 | 格子の変化(Bohr) |
|---|---:|---:|
| Si | 0.98 | -1.057e-04 |
| Si | 1.02 | -1.623e-04 |
| MgO | 0.98 | 2.032e-04 |
| MgO | 1.02 | -8.159e-05 |

開始セルが異なると、凍結される平面波の集合とFFTグリッドが異なります。セルの歪みの下ではそれらが異なる実効カットオフを固定するため、異なる有限基底のエネルギーを最小化することになります。凍結のみのMgOの開始配置の比較は、両方のカットオフで当初の推定格子許容値を満たしませんでした。オプティマイザの残差が小さいだけではこれは解消しません。追跡調査では基底を周期的に再構築し、その後、受理された構造から新しい基底での仕上げサイクルを開始します。当初の許容値と凍結のみの既定値は維持しています。下のNは、イオンの移動回数で指定した再構築の間隔です。[`tests/reference/relaxation/cell/rebuild-followup/validation.json`](tests/reference/relaxation/cell/rebuild-followup/validation.json)。

| 材料 | カットオフ(Ha) | 凍結での開始配置間の差(Bohr、絶対値) |
|---|---:|---:|
| Si | 30 | 5.435e-05 |
| Si | 40 | 2.223e-06 |
| MgO | 50 | 1.541e-04 |
| MgO | 60 | 1.307e-04 |

| 材料 | カットオフ(Ha) | N | 開始 / 公称格子 | 仕上げサイクル | 緩和後の格子(Bohr) | 再構築後の最終圧力(Ha/Bohr^3) |
|---|---:|---:|---:|---:|---:|---:|
| MgO | 50 | 3 | 0.98 | 2 | 8.03693534348 | -3.300e-11 |
| MgO | 50 | 3 | 1.02 | 2 | 8.03693533091 | -9.214e-12 |
| MgO | 50 | 5 | 0.98 | 2 | 8.03693534985 | -4.507e-11 |
| MgO | 50 | 5 | 1.02 | 2 | 8.03693535277 | -5.059e-11 |
| Si | 30 | 3 | 0.98 | 2 | 10.33450308919 | 7.043e-11 |
| Si | 30 | 3 | 1.02 | 2 | 10.33450315744 | 1.087e-11 |
| Si | 30 | 5 | 0.98 | 2 | 10.33450310470 | 5.690e-11 |
| Si | 30 | 5 | 1.02 | 2 | 10.33450306434 | 9.212e-11 |

| 材料 | カットオフ(Ha) | N | 再構築 + 仕上げでの開始配置間の差(Bohr、絶対値) |
|---|---:|---:|---:|
| MgO | 50 | 3 | 1.257e-08 |
| MgO | 50 | 5 | 2.919e-09 |
| Si | 30 | 3 | 6.825e-08 |
| Si | 30 | 5 | 4.036e-08 |

仕上げ後の再構築後の最終圧力の最大の大きさ: 9.212e-11 Ha/Bohr^3(許容値は変更なしの 1e-07 Ha/Bohr^3)。これは記載したシフトメッシュでの等方的緩和を検証するもので、シフトメッシュ上で完全な対称性を保つ全テンソルの緩和を検証するものではありません。カットオフ収束は主張しません。実験や他のコードとの比較はなく、QEとの比較も未実施です。[使い方](docs/user/cell-relaxation.md)と[検証の範囲](docs/validation/cell-relaxation.md)を参照してください。

### ultrasoft(USPP)とPAW: QE 7.6との力と応力の比較

QE 7.6とBAANDIを、同じUPFファイル(GBRV USPP、PSlibrary 1.0.0 PAW、PBE)、同じセル、原子位置、カットオフ、FFTグリッド、バンド数、smearing、そして両側とも結晶対称性をオフにした同じ基礎のkメッシュで実行します。QEはメッシュ全体を評価し、BAANDIは該当する場合に時間反転のペアリングを使いました。各物質について、原子を一つ変位させた場合(d)と、その変位にせん断を含む固定ひずみを加えた場合(ds)を実行します: 16 回の実行。QEの力と応力の符号は、QE自身のエネルギーの有限差分で確認しました。圧縮を正とするQEの応力は、符号を反転して比較します。ゲート: 力 1e-04 Ha/Bohr、応力 1e-05 Ha/Bohr^3。[`tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json)、[`tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md)。

| 擬ポテンシャル | 物質 | 力の差の最大値 d / ds (Ha/Bohr) | 同、BAANDIの平均力を除去 | 応力の差の最大値 d / ds (Ha/Bohr^3) | 状態 |
|---|---|---|---|---|---|
| USPP (GBRV) | Si | 2.6e-07 / 1.0e-07 | 2.4e-07 / 4.9e-08 | 2.2e-09 / 1.2e-09 | 合格 |
| USPP (GBRV) | MgO | 8.3e-07 / 4.6e-07 | 2.6e-07 / 2.0e-07 | 1.1e-07 / 8.7e-08 | 合格 |
| USPP (GBRV) | GaN | 1.7e-06 / 2.4e-06 | 2.0e-07 / 1.1e-06 | 1.8e-08 / 6.2e-08 | 合格 |
| USPP (GBRV) | Fe(スピン、Fermi-Dirac) | 1.9e-06 / 3.8e-06 | 1.8e-08 / 3.6e-08 | 3.1e-08 / 2.3e-08 | 合格 |
| PAW (PSL 1.0.0) | Si | 1.4e-06 / 1.9e-06 | 2.0e-07 / 1.4e-07 | 4.1e-08 / 4.0e-08 | 合格 |
| PAW (PSL 1.0.0) | MgO | 1.5e-07 / 1.3e-07 | 8.0e-08 / 8.6e-08 | 2.3e-08 / 3.2e-08 | 合格 |
| PAW (PSL 1.0.0) | GaN | 1.0e-06 / 7.8e-07 | 1.7e-07 / 2.1e-07 | 8.0e-08 / 1.3e-07 | 合格 |
| PAW (PSL 1.0.0) | Fe(スピン、Fermi-Dirac) | 2.2e-05 / 2.3e-05 | 4.6e-07 / 4.5e-07 | 6.0e-08 / 4.8e-08 | 合格 |

力のゲートは補正前の生の差に適用します。QEの力は和がゼロになります(|sum F| の最大値 3e-18 Ha/Bohr)が、BAANDIは補正前の解析的な力をそのまま報告し、その和はグリッドによる(egg-box)正味の力です。平均力を除去した列は、これが差の大部分であることを示しています。Fe: 両コードで同じ強磁性状態で、全磁気モーメントは 5.6e-05 mu_B 以内で一致します。範囲: 物質ごとに一つのセル、結晶対称性なし、圧力-体積曲線なし。

ABINIT 10.8.3(同じサーバーにインストール済み)を二つ目のコードとして試しましたが、使えませんでした。ultrasoftのUPFファイルを拒否し、ノルム保存のUPF2ファイルしか受け付けないため、QEとBAANDIが使うファイルを読めません。ABINITの数値はなく、代わりのデータセットもありません。[`tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit)。

PBE PAWの絶対エネルギーはQEに対して検証されていません。セルあたり +5.7e-04 から +3.4e-03 Ha の差があります。可能性が高い説明は、QEのPBE PAWの一中心項における動径メッシュの離散化です(DEF-BAANDI-003)。この原因は確立されておらず、どちらのコードもメッシュについて収束していることは示されていません。この差は二つの構造の間で 2e-07 Ha まで同じであり、試験したケースでは力と応力は上記のゲートの範囲内で一致します。[`tests/reference/uspp-paw/def-baandi-003-2026-12-07`](tests/reference/uspp-paw/def-baandi-003-2026-12-07)。

USPP/PAWの緩和には非スピン分極、固定占有、対称性の無効化が必要です。既定では各段階で新たに開始し、任意で前段の軌道を再利用できます。DFT+U、分散補正、溶媒和、埋め込み、混合基底、応答、RPA、cRPAは対象外です。NCファイルのみの場合、二重格子の応力と緩和は使えません。 [`augmented_warm_start`](tests/reference/uspp-paw/relax-warm-2026-12-13/README.md) [`docs/decisions/0067-uspp-paw.md`](docs/decisions/0067-uspp-paw.md).

### レガシー v1 のチェックポイント/再開の等価性(合成フィクスチャ)

ドライバー: 歴史的なレガシー/オラクルのパス、チェックポイント v1。参照: 同じビルドでの中断なしのBAANDIエンジン。162 回のメモリ上の再開比較と 18 回のバイナリファイルの再開比較で、エネルギー、密度、軌道、科学的な反復履歴、証明書がビット単位で保たれます(経過時間は除く)。フィクスチャは立方晶のGamma、四つのk点、歪んだ二元素のセルをカバーし、Linear/Pulay/KerkerPulay、要求スレッド数 [1, 4] です。異なるミキサーでのウォームスタートのエネルギーの最大差は 8.22e-15 Ha です(受け入れ基準: 1e-10 Ha)。一時停止したランタイム/監査の復元と、プロセスをまたぐCLIの再開も合格します。これらはレガシー v1 の結果であり、v2 のランタイム監査の復元の証拠ではありません。これらは自己等価性のチェックで、QEとの比較やビルドをまたいだ再開の保証ではありません。[フォーマット、コマンド、制約](docs/checkpoint-format.md)と[保存された証拠](tests/reference/checkpoint/results.json)を参照してください。

### レガシーのself-healing SCF: オフラインでの予算回復

ドライバー: 歴史的なレガシー/オラクルのランタイム(P11)。合成の二イオンGammaフィクスチャ。参照は、同じビルドでの 1000 反復の予算による新規の認証済みBAANDI実行です(QEではありません)。四つの実行はすべて二回ずつ繰り返され、正規化した数値結果と最終的な密度/軌道の配列はすべて再実行でビット単位で一致します。規則と記録されたエージェントによる回復も、参照とビット単位で一致します。ネットワークやLLMは不要です。

| アーム | 収束 | 反復回数 | 認証済みエネルギー(Ha) | 参照との誤差(Ha) | 適用 / 拒否 |
|---|---|---|---|---|---|
| reference | True | 30 | -4.684561184277879 | 0.0e+00 | 0 / 0 |
| baseline | False | 1 | — | — | 0 / 0 |
| rules | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 0 |
| agent | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 1 |

受け入れ基準は 1e-10 Ha です。無効な beta=1.1 の要求は状態を変えずに拒否されます。これは初期予算の修復と決定論的な制御を証明するもので、数値的不安定性の修復、高速化、一般的な回復の既定値、大域的な基底状態を証明するものではありません。リファレンスでの予算回復を確立するものでもなく、リファレンスランタイムは予算延長を拒否します。`scripts/demo_self_healing.sh` で[再現して来歴を確認](docs/demos/self-healing-scf.md#executed-p11e-demo)できます。

### リファレンスのチェックポイント v2: 別個の継続の証拠

保存されたR8B報告の状態: **BLOCKED**(2026-11-25T07:24:14.618837+00:00)。ソースの状態: コミットされていない実装。v2 のexplainラッパーの所有権拡張は未完了。参照: 同じフィクスチャ、ビルド、スイッチ、ランク数での、独立した中断なしのBAANDIの軌道。QEについての主張はなく、ランクをまたいだビット同一性の主張もありません。[`tests/reference/checkpoint/reference-v2-results.json`](tests/reference/checkpoint/reference-v2-results.json)。

| 継続のチェック | ビット同一の比較 / 保存された比較 | 収束した行列のケース | 追加のケース |
|---|---:|---:|---:|
| メモリ | 32 / 32 | 27 | 5 |
| バイナリファイル | 32 / 32 | 27 | 5 |

合成のGamma、シフトしたkメッシュ、歪んだ二元素のフィクスチャ。ランク [1, 3, 8]、スレッド 1。決定論的な集団通信シミュレータで、物理的なMPI実行はありません。電子状態の補足: 3 つの模擬ランクでの 4 つの合格したFermiDirac、FixedSpinのケース、予算 2 マップ。二マップの使い切りのみ。継承された、より長い一電子のFDフィクスチャは、チェックポイントの前に負の混合XC密度を拒否します。許容値/既定値の変更はありません。プロセスをまたいだ再開の同一性: True、explainチェックの合格: False。保存されたワークスペースのゲートには 1 件の失敗があります: checkpoint_v2 のプロセスをまたいだexplainが、v2 の証拠のデコードに成功した後に inspect.rs のレガシーデコーダーを呼び出します。

リファレンスの `restart` はResultExportコンテナとルーティング用の付属ファイルを書き出すもので、通常の結果ファイルや別の厳密な継続ではありません。v2 はランタイムの監査状態を復元しません。ポリシー変更後のチェックポイントは非対応です。ウォームな v2 のインポート、粗いラダー/外部シードによる継続、終端の厳密なキャプチャは使えません。これらのチェックは、物理的なMPI転送、ランクをまたいだビット同一性、ビルドをまたいだ互換性を確立するものではありません。[フォーマットと現在の制約](docs/checkpoint-format.md)を参照してください。

### リファレンスランタイム: 観測と制御の証拠

参照: 同一ビルドの素のリファレンスドライバー。合成フィクスチャで、QEの参照はありません。ランクの範囲: エンジンのテストは模擬ランク 1/3 を使い、CLIのサブプロセステストは一ランクを使います。16 / 16 の観測レコードが同一性を保ち、一時停止/再開と検証のオフ/オンを含みます。件数にはランクごとのレコードが含まれます。報告には 8 件のポリシー再生レコードと 4 件のキャンセルレコードも記録されています。[`tests/reference/runtime/generated/reference-results.json`](tests/reference/runtime/generated/reference-results.json)。

保存されたベースラインとの比較(リファレンスドライバー、QEではありません):

| ケース | 反復回数 | エネルギー差(Ha) | 密度 |
|---|---:|---:|---|
| gamma | 7 | 0.00e+00 | 同一 |
| k222s | 7 | 0.00e+00 | 同一 |
| k222 | 7 | 0.00e+00 | 同一 |

ベースライン: `docs/performance/baseline-reference.json`、3 回の繰り返し、1 スレッド。複合ポリシーのレコードは、収束した同一性の結果とともに、一致する数値的な拒否も保持しています。CLIのエージェントエンドポイントの状態: 利用不可(Operation not permitted (os error 1))。ソケットペアのテストは別です。リファレンスでの予算延長による回復は非対応です。保存されたself-healingのレコードはレガシーの予算ポリシーを拒否し、回復を主張しません。ネイティブMPIの計時や数値的不安定性の修復は確立されていません。このランタイムの証拠は v2 のランタイム監査の復元を確立するものではありません。[ランタイムの契約](docs/design/reference-scf.md#runtime-control)を参照してください。

### Materials Projectの構造とQuantum ESPRESSO 7.6の比較

キャンペーン: MPQE gen66(Materials Projectの構造とQuantum ESPRESSO 7.6の比較)。BAANDIコミット `fb419f49`、2026-11-27。参照: dev08で実行したQuantum ESPRESSO 7.6、QEはMPI 8 ランク。PseudoDojoのノルム保存PBE擬ポテンシャル。Materials Projectからエントリごとに一つの構造(MPQE 01-30、09 は除外)。BAANDIは検証、力、応力をオンにして実行し、それぞれ一回の実行です。来歴: dev08 /data/sig-dft/mpqe/RESULT-gen66.md からの中継。このファイルの作成時、Macからdev08には到達できませんでした。証拠 [`tests/reference/mpqe/gen66-summary.json`](tests/reference/mpqe/gen66-summary.json)。

29 エントリ、比較した 40 行、検証済み 40、フラグ付き 0、失敗 0。

| 全行での最大の絶対差 | 値 | エントリ |
|---|---:|---|
| 原子あたりの自由エネルギー(Ha) | 7.2e-06 | Au |
| 力の成分(Ha/Bohr) | 5.5e-05 | Na4IrO4 |
| 応力の成分(Ha/Bohr^3) | 2.8e-07 | |
| Fermiエネルギー(eV) | 5.0e-05 | |
| バンドギャップ(eV) | 5.5e-05 | |

![エントリごとの経過時間の比](docs/img/mpqe-wall-ratio.svg)

経過時間は参考情報であり、k点の集合が等しいエントリのみを比較しています(29 のうち 26。13 Ti2MnIr、23 NaCl、26 LiAlGe は、QEが自身の許容値でより小さい対称群を検出してk点の集合が異なるため除外)。合計: BAANDI 2335.2 s 対 QE 2004.8 s(x1.165)。BAANDIの内訳: 検証 179.1 s(QEにはなし)、SCFのみで約 1995.7 s 対 QEのelectrons 1875.4 s、力 48.1 s と応力 98.5 s 対 QEの力と応力 74.6 s。エントリごとの比は 0.82 から 1.95 の範囲で、Si、B、Na4IrO4 ではBAANDIの方が高速です。エントリ 02、16、17、20、21、22、27、29 は、QEのk点の集合に合わせるため対称性の許容値 1e-7 を使いました。制約: それぞれ一回の実行で、検証を含むBAANDIの完全な実行をQEの既定のレイアウトと比べたもので、QEの最良の構成とではありません。速度目標は、検証オフの実行をQEの最良のレイアウトと比べて別途判定します。構造と擬ポテンシャルはMaterials Projectエントリの一組であり、一般的な精度の保証ではありません。

<a id="rpa-building-blocks-many-bands-dielectric-constant-correlation-energy"></a>
### RPAの構成要素: 多バンド、誘電率、相関エネルギー

[RPA/cRPA計画](docs/roadmap/rpa-crpa-plan.md)のステージR1からR3。それぞれ、dev08上で同一条件(セル、擬ポテンシャルファイル、カットオフ、FFTグリッド、kメッシュ、バンド)での独立したコードの実計算と比較しています。メッシュとカットオフはオラクルとの比較のための設定であり、収束した材料の値ではありません。プロトコル: [R1](tests/reference/response/r1/README.md)、[R2](tests/reference/response/r2/README.md)、[R3](tests/reference/response/r3/README.md)。

**R1、多バンドNSCF固有値とQuantum ESPRESSO(PWSCF v.7.6)の比較**(`pw.x` nscf、cg、`nbnd` = N_b + 8、最初のN_b本を比較。最初のkのVBMで一定のオフセットを一つ除去)。ゲート 2e-5 Ha。[`tests/reference/response/r1/dev08-2026-11-27/summary.json`](tests/reference/response/r1/dev08-2026-11-27/summary.json)。

| ケース | k点 | バンド | 位置合わせ後の最大差(Ha) | オフセット(Ha) | 平面波の数 | 状態 |
|---|---:|---:|---:|---:|---|---|
| si2-444 | 64 | 400 | 2.32e-06 | -2.07e-06 | 全k点で一致 | 合格 |
| si2-888 | 512 | 400 | 2.32e-06 | -2.07e-06 | 全k点で一致 | 合格 |
| lif-222 | 8 | 40 | 8.05e-06 | +6.33e-06 | 全k点で一致 | 合格 |
| aln-222 | 8 | 80 | 7.84e-06 | +7.25e-06 | 全k点で一致 | 合格 |
| si2-skewed-222 | 8 | 60 | 2.34e-06 | +8.38e-08 | 全k点で一致 | 合格 |

**R2、静的誘電率 eps_inf(omega = 0、q -> 0、RPA)とYambo 5.3.0およびABINIT 10.8.3の比較**。YamboとABINITはGammaでk+G = 0 の非局所速度項を落とします(Yamboは [V_NL, r] のk+G = 0 の平面波全体、ABINITはその l = 1 の勾配)。BAANDIはそれを保持します。厳密なdH/dkの一部だからです(k = 0 での有限差分による証明、R2-GAMMA-VEL)。そのため、条件を合わせた比較では、BAANDIの診断用速度スイッチとしてYambo向けに `no-g0-all`、ABINIT向けに `no-g0` を使い、既定の `full` の値はBAANDIの結果として記載します。ゲートは、局所場(LF)の有無の両方で、すべての対角成分について相対 0.5 %。[`tests/reference/response/r2/dev08-2026-11-28/summary.json`](tests/reference/response/r2/dev08-2026-11-28/summary.json)。`full` でのYamboとの最初の実行: [`tests/reference/response/r2/dev08-2026-11-27/summary.json`](tests/reference/response/r2/dev08-2026-11-27/summary.json)。

| ケース | N_G | バンド | BAANDI既定の eps_inf LFあり / LFなし | `full` 対 Yambo(最大相対) | `no-g0-all` 対 Yambo(最大相対) | `no-g0` 対 ABINIT(最大相対) | 条件一致のゲート |
|---|---:|---:|---|---:|---:|---:|---|
| si2-444 | 65 | 100 | 22.6813 / 24.8945 | 1.1e-05 | 8.0e-06 | 未実行 | 合格 |
| c2-444 | 27 | 100 | 7.1525 / 7.4393 | 4.3e-05 | 6.9e-06 | 未実行 | 合格 |
| lif-444 | 27 | 60 | 1.9988 / 2.0893 | 3.2e-03 | 1.9e-05 | 5.0e-05 | 合格 |
| aln-444 | 67 | 120 | 4.5744 / 4.5431 ; 4.9347 / 4.9010 | 5.2e-03 | 1.3e-05 | 1.4e-05 | 合格 |
| si2-888 | 65 | 100 | 13.4268 / 14.8668 | 1.8e-05 | 未実行 | 未実行 | 合格(`full` のみ) |

AlN: LFあり xx = yy / zz ; LFなし xx = yy / zz。ABINITは Si.pz-vbc.UPF を読めないため、LiFとAlNでのみ実行しました(ABINITが出力するのは小さなqの方向に沿ったepsで 4 から 5 桁。BAANDIのテンソルをその方向に射影)。`full` での差(LiF 3.2e-03、AlN 5.2e-03)は、これらの粗いメッシュ(Gammaの重み 1/64、1/48)でのオラクル側のGammaの扱いによるもので、BAANDIの誤差ではありません。オラクルに合わせた調整は一切していません。BAANDIのみ: MPIランク 2/4/8 と 1 の差は相対で最大 6.2e-14、Chebyshevと密なバンドの差は 7.0e-10。

**R3、RPA相関エネルギー(ACFDT)とABINIT 10.8.3の比較**(`gwrpacorr`、nfreqim 32。BAANDI `[rpa] response_sphere = "G"`、すべてのqに一つの|G|球、v = 4 pi/|q+G|^2、各メッシュのqを第一ゾーンの像に置く、というABINITの規約)。q = 0 の項は別に報告します: 二つのコードはCoulomb特異点を異なる方法で扱います(BAANDI: 方向について平均したk.pのヘッドとウィング。ABINIT: 補助関数、`gw_icutcoul` 6。その他の選択肢 3/7/16 ではSiの q = 0 の項は最大 0.5 % 変わる)。ゲート: 一致させた各カットオフで、有限qの和が 1 meV/atom 以内。ここではSiにPseudoDojoファイルを使います(ABINITは Si.pz-vbc を読めない)。[`tests/reference/response/r3/dev08-2026-11-28/summary.json`](tests/reference/response/r3/dev08-2026-11-28/summary.json)。

| ケース | E_cut^chi (Ha) | バンド | BAANDI E_c (Ha/cell) | ABINIT E_c (Ha/cell) | 有限qの和の差(meV/atom) | 単一のqでの最大差(meV/atom) | q = 0 の項の差、重み 1/N_q (meV/atom) | 有限qのゲート |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| si2-dojo-444 | 6 | 181 | -0.437579 | -0.429884 | -0.004 | 0.003 | -104.69 | 合格 |
| si2-dojo-444 | 8 | 283 | -0.445863 | -0.438168 | -0.006 | 0.003 | -104.69 | 合格 |
| si2-dojo-444 | 10 | 411 | -0.450043 | -0.442348 | -0.010 | 0.003 | -104.69 | 合格 |
| si2-dojo-444 | 12 | 537 | -0.452143 | -0.444447 | -0.014 | 0.004 | -104.69 | 合格 |
| lif-444 | 4 | 51 | -0.224771 | -0.224094 | -0.065 | 0.021 | -9.15 | 合格 |
| lif-444 | 5 | 59 | -0.251487 | -0.250803 | -0.062 | 0.025 | -9.25 | 合格 |
| lif-444 | 6 | 65 | -0.265058 | -0.264370 | -0.063 | 0.023 | -9.30 | 合格 |
| lif-444 | 8 | 113 | -0.340970 | -0.340265 | -0.063 | 0.021 | -9.53 | 合格 |
| c2-444 | 4 | 27 | -0.354100 | -0.349503 | +0.273 | 0.112 | -62.82 | 合格 |
| c2-444 | 5 | 51 | -0.430747 | -0.426086 | -0.005 | 0.011 | -63.42 | 合格 |
| c2-444 | 6 | 59 | -0.448918 | -0.444247 | +0.037 | 0.055 | -63.59 | 合格 |
| c2-444 | 8 | 65 | -0.456849 | -0.452174 | +0.010 | 0.004 | -63.61 | 合格 |

したがって、全E_cの差は q = 0 の項のみによるものです。これはメッシュとともに消える規約上の差です: Si(PseudoDojo、6 Ha、両コードとも 4x4x4 でSCF)をより細かいqメッシュで計算した結果:

| qメッシュ | N_q | BAANDI E_c (Ha/cell) | ABINIT E_c (Ha/cell) | 差(meV/atom) | 差 x N_q (Ha/cell) |
|---|---:|---:|---:|---:|---:|
| 4x4x4 | 64 | -0.437579 | -0.429884 | -104.7 | -0.492 |
| 6x6x6 | 216 | -0.436348 | -0.434740 | -21.9 | -0.347 |
| 8x8x8 | 512 | -0.436708 | -0.436060 | -8.8 | -0.332 |

![RPA q=0 の収束](docs/img/rpa-q0-convergence.svg)

差 x N_q は約 -0.33 Ha/cell に近づくため、残りの差は 1/N_q で減少します。これは純粋に q = 0 の規約によるものです(6x6x6 と 8x8x8 でのABINITの q = 0 の項は、全体からBAANDIの有限q部分を引いたものとして推定)。ABINITの周波数グリッド(nfreqim 16/32/64)によるE_cの変化は 0.001 meV/atom 未満です(Si、6 Ha)。BAANDIのみ: MPIランク 2/4/8 と 1 のE_cは 1.0e-13 Ha 以内で一致(ゲート 1e-09 Ha。Si.pz-vbc、4 Ha、4x4x4)。まだ確認していないもの: カットオフ外挿値、分子、スピンのケース(R3 の後続項目)。規約: [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md)、[ADR 0054](docs/decisions/0054-response-chi0-conventions.md)、[ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md)。

### 静電QM/MMおよびDFT-CES(2)埋め込み(Track C、ADR 0064)

ドライバー: リファレンス(本番用 mpi+mkl リリースビルド)(マージ済み PR #39、コミット `eed057fd`、および PR #46 の独立した物理/cube/リンク原子オラクル)。実擬ポテンシャルベンチマーク: 12 Bohr 立方ボックス中の `H2O`、PBE(PseudoDojo NC-SR v0.4 PBE standard(O.upf、H.upf。外部ファイル、リポジトリには未収録))、80 Ry、72x72x72 FFTグリッド、Gamma、`standard_threshold_ha = 1e-11`、MPI `np=1` と `np=4`、中心有限差分ステップ `dh = 2e-03` Bohr。

![QM/MMおよびDFT-CES(2)の検証誤差](docs/img/qmmm-validation.svg)

| スイート / チェック | 測定結果 | 受理ゲート | 状態 |
|---|---|---|---|
| Suite A: オフパス純粋PBE `H2O` 対 `main`(`|dE|` / `max|dF|`) | 0.0e+00 Ha / 0.0e+00 Ha/Bohr。余分なキー `False` | `< 1e-12` / `False` | 合格 |
| Suite B: QM/MM TIP3P様水分子の埋め込みエネルギー(`el_mm` / `ion_mm` / `total`) | +0.135185 / -0.147509 / -0.012325 Ha | 有限、加法的な内訳 | 合格 |
| Suite B: QM/MM MPI `np=1` 対 `np=4`(`|dE|` / `max|dF_qm|` / `max|dF_mm|`) | 6.18e-13 Ha / 1.30e-13 / 3.25e-15 Ha/Bohr | `< 1e-11` | 合格 |
| Suite B: QM/MM中心有限差分の力(QM `O_x` / ガウス広がりMM `O_x` / 点MM `H1_x`) | 7.04e-07 / 7.22e-09 / 5.72e-09 Ha/Bohr | `< 1e-6` Ha/Bohr | 合格 |
| Suite B: 大域的運動量保存 `|sum F_qm + sum F_mm|` | 3.60e-05 Ha/Bohr(純粋PBE `main` のegg-box 3.36e-05。0.1377 Ha/Bohr 結合の >99.97% が相殺) | egg-box ベースラインと一致 | 合格 |
| Suite C: DFT-CES(2) 3Dグリッド(`rho_mm.cube` + `v_pauli.cube`)Pauli / 全シフト | `pauli_ha` = +0.004488 Ha (> 0) / 合計 = -0.008383 Ha | `pauli_ha > 0` | 合格 |
| Suite C: DFT-CES(2) MPI `np=1` 対 `np=4`(`|dE|` / `max|dF_qm|` / `max|dPhi_cube|`) | 6.64e-13 Ha / 2.12e-13 Ha/Bohr / 3.18e-13 | `< 1e-11` / `< 1e-10` | 合格 |
| Suite C: DFT-CES(2) QM `O_x` 中心有限差分の力と `electrostatic_potential.cube` 平均 | 6.33e-07 Ha/Bohr。`|mean(phi_QM)|` = 2.42e-15 Ha/e | `< 1e-6` / `< 1e-11` | 合格 |
| L1–L3 および独立オラクル(Lean 4 / ユニット / SCF / CLI / Python / PR #46) | Lean 4 定理 21 個(公理合計 80 個)、ユニット 8、SCF 6、CLI 4、Python 8(+1 オプションASE)、オラクルスイート 3(`SubtractiveQMMM |sum F|` = 2.22e-16) | すべて合格、0 `sorry` | 合格 |

範囲と制約: 内部の数値検証(中心有限差分、MPIランク間の一致、Lean 4の代数的証明、および独立した物理/cube/リンク原子オラクル)です。外部のQM/MMコードやDFT-CESコード、または実験とのエネルギー比較はまだありません。溶媒和、grand-canonical、symmetry!=off、応力、厳密オラクルのパスでは拒否されます。[保存された証拠](tests/reference/embedding/validation.json)と[ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)を参照してください。

その他の検証済みの結果: PBE(xcx)は公表されている閉じた形の式と 2e-16 Ha まで一致し、LDAのパスはビット単位で変化していません。Gammaでのk点エンジンは以前の密度をビット単位で再現します。`uom` による単位変換と入力の算術式は、実際のSiの密度をビット単位で同一に保ちます。高速ゲート(`scripts/check.sh`)とPythonの回帰テストは合格します。結果は、検証済みの実装のたびにここへ追加されます。

<!-- translated-validation:end -->

## 設計思想

- **性能より物理を先に。** 最適化の前に数値的な正確性と物理的な一貫性を確立し、すべての最適化を測定・記録します。
- **明示的な科学的規約。** 単位、符号、座標系、境界条件、数値的な仮定を文書化します。
- **不要な抽象化のないモジュール性。** コンポーネントは独立にテスト・交換可能なまま保ちます。
- **依存なき相互運用性。** AIエージェントを含む外部ソフトウェアは、DFTコアの外にある明確に定義されたインターフェースを通じて接続します。
- **観測・制御可能だが、決して黙って変えない。** 実行中の計算を変えるものはすべて型付けされ、検証され、安全点で適用され、記録されます。
- **設計による再現性。** 計算は、それを理解し再現するために必要なメタデータを保持します。
- **暗黙の物理的仮定を置かない。** 異なる電子状態、近似、収束の限界を可視化します。
- **シリコン専用ではない汎用コード。** 既定値とアルゴリズムは、一つのベンチマークではなく多様な系からの証拠に基づいて採用します。
- **オープンフォーマット優先。** 結果は、標準的で広く読めるフォーマットと、確立されたコードの規約が存在する場合はその規約で書き出します。

## 実装

BAANDIは **Rust** で書かれています。開発と検証はApple Siliconで行い、Quantum ESPRESSOとの比較検証はLinuxサーバーで行います。既定のビルドは純Rustで、オプションのIntel MKLバックエンドはコンパイル時に選択され、再配布はしません。CPU実行が既定であり、数値検証の基準です。

実装は独立に開発されています。確立されたコードは検証のための科学的な参照として使い、そのソースはコピーしません。擬ポテンシャルファイルはリポジトリに含まれません。

新しい物理の定式化は形式的にも確認されます: Mathlibを用いたLean 4 により、implicit solvation、grand-canonical、およびマルチスケール埋め込みモデルの厳密な恒等式(変分微分、演算子の正値性、運動量保存、符号と極限の規則)を証明し、各証明の仮定からRustコードへの対応表を用意しています([形式検証マップ](docs/research/extensible-dft/formal-verification-map.md))。証明は、数値的な有限差分と参照コードによるチェックを補完するもので、決して置き換えるものではありません。

## AI支援による開発

BAANDIは役割を定めたAI支援のワークフローで開発されています: 人間が科学的な目標、検証の基準、アーキテクチャの方向を定め、最終承認を行います。一つのAIエージェントがアーキテクト兼レビュアーを務め、他のAIエージェントが隔離されたブランチでチケットを実装します。完了の主張はすべて、ゲート(`scripts/check.sh`)を実行して実際の終了コードと数値を報告することで確認されます。チケット、決定(ADR)、検証記録、エージェントの実行ログはリポジトリに保存されています。

AIが生成したコードには、人間が書いたコードと同じ正確性、再現性、科学的検証の基準が適用されます。AIを使ったことは、数値的・物理的な正しさの証拠にはなりません。

BAANDIはエージェントに駆動されるようにも作られていますが、これは別の話です: 上で説明した制御可能なランタイムが、エージェントに計算を操作するための安全で監査可能な方法を提供します。

## 名前の由来

**BAANDI** は **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces の略です。また、韓国語でホタルを意味する *bandi*(반디)にも着想を得ています: 小さな光が、普段は隠れているものを照らし出すことがあります。この名前には、従来のワークフローが見落とす電子状態と計算の振る舞いを照らし、人、エージェント、数値手法をつなぐという志が込められています。

## ロードマップ

[マージ済みの範囲と検証記録](docs/roadmap/README.md) · `6f8811af`. 盲検VDD試験と完全な3D Kohn–Sham Poisson–NEGFはこの版の対象外です。

### 平面波DFTと構造物性

- **利用可能:** ノルム保存型平面波 SCF（LDA/PBE、Γ点・k点メッシュ）、対応範囲での共線スピンと Fermi–Dirac 占有、力・応力、原子位置・セル緩和。
- 固定セルNVE、NVT-CSVR、ストリーミング再開と調和フォノンが利用可能です。長時間の実物理NVT軌道、NPT、磁性体・金属全般の精度は未検証です。

### PW+AO混合基底

- **利用可能:** `[mixed_basis]` による結合変分 PW+AO SCF。非スピン分極の Γ点・k点メッシュ、固定または Fermi–Dirac 占有、LDA/PBE、MPI の k 点分散に対応。 [#60](https://github.com/chaeeundad/baandi/pull/60).
- **利用可能:** 解析的 Pulay 力と、固定占有での固定セル原子位置緩和。SCF 後の AO 射影と異なり、SCF の基底そのものを変える。
- **ベンチマーク未実施:** H₂O と MgO で基底サイズと精度を検証済み。同一精度での実行時間短縮は未確認。
- 別々のNC経路で拘束ΓスピンSCF、非磁性対称性、応力とセル緩和、チェックポイントv2、バンド/DOS/NSCFに対応します。応答と埋め込みは対象外です。 一部の複数k点の共線スピン計算では自由磁気モーメントと原子種ラベルごとの初期磁化も使えます。 [#255](https://github.com/chaeeundad/baandi/pull/255) · [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md).

### 電子応答と相関

- **利用可能:** 純 PW 状態のバンド・DOS と AO 射影。NSCF、誘電応答、RPA、cRPA は検証条件内で実験的に利用可能。
- Dudarev DFT+U SCFは一部で利用可能です。より広範な材料の検証は今後の課題です。 [#59](https://github.com/chaeeundad/baandi/pull/59) / [#78](https://github.com/chaeeundad/baandi/issues/78).

### 溶媒和とマルチスケール結合

- **利用可能:** 暗黙的溶媒和、固定電位 GC-DFT、静電 QM/MM、DFT-CES 結合、減算型 QM/MLIP。それぞれ文書化された範囲内。
- `baandi ces input.toml` — ASE、複数ランクLAMMPS、永続セッション、メモリ内格子交換は実験機能です。集団QM MPIは固定構造の非磁性NC純粋PWに限定されます。 [ADR 0068](docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md).
- 酸化物の濡れ性の差は未解決です。体系的な電子状態探索は計画段階です。 [#121](https://github.com/chaeeundad/baandi/issues/121) · [ESLE](docs/roadmap/esle.md).

### ランタイムとエージェントツール

- **利用可能:** TOML 入力と事前検査、観測可能なリファレンス SCF、リファレンスチェックポイント v2、Python/ASE、ホスト組み込み MCP。
- エージェント用レシピ、意図評価用の例とチェッカーが利用可能です。より広い評価は今後の課題です。 [#196](https://github.com/chaeeundad/baandi/pull/196).

### 性能と検証

- **利用可能:** CPU MPI とオプションの MKL、条件を絞った QE 比較、明示された数学的恒等式の Lean 検証。
- **進行中:** 同等の精度での CPU ベンチマークと参照検証の拡大。 オプションのGPUアクセラレーションを開発中です。 [#163](https://github.com/chaeeundad/baandi/issues/163) · [Performance](docs/performance/README.md).

この順序は探索的なもので、実装と科学的な要件に応じて変わることがあります。詳細な計画: [docs/roadmap/](docs/roadmap/)。

## コントリビュート

BAANDIは初期段階の研究用ソフトウェアプロジェクトです。開発は公開されており、issueとプルリクエストはGitHubにあります。まず[AGENTS.md](AGENTS.md)と[docs/INDEX.md](docs/INDEX.md)(読む順序、所有権、チケットの形式、検証ゲート)から始めてください。コントリビューションは `scripts/check.sh` に合格し、検証の証拠を誠実に保つ必要があります。コントリビューションの条件(GPL、著作権はコントリビューターに残る、DCOの署名): [CONTRIBUTING.md](CONTRIBUTING.md)。

## ライセンス

BAANDIはGNU General Public License バージョン3またはそれ以降の任意のバージョン(GPL-3.0-or-later)の下でライセンスされています。

BAANDIは、協働的な科学研究とソフトウェア開発を支えることを目的としたオープンソースの計算材料科学プロジェクトです。学術利用と商用利用はいずれもGPLの条件の下で認められています。

MITライセンスで公開された以前のバージョンは、元のライセンス条件の下で引き続き利用できます。サードパーティのコンポーネント、擬ポテンシャル、外部ライブラリはそれぞれのライセンスに従います。

ライセンス全文: [LICENSE](LICENSE)。著作権表示: [NOTICE](NOTICE)。以前のMIT表示: [LICENSES/](LICENSES/)。

---

*BAANDI: エージェントと数値的な密度汎関数のインターフェースをつなぎ、単一の電子状態を超えて物質を探るために。*
