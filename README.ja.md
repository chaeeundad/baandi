<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <a href="README.ko.md">한국어</a> · <b>日本語</b> · <a href="README.zh.md">中文</a> · <a href="README.es.md">Español</a> · <a href="README.pt.md">Português</a></p>

# BAANDI

**材料研究のための平面波DFT。単一のコードベースでマルチスケールシミュレーションを目指します。**

*BAANDI* は **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces の略です。

BAANDIは実験的なオープンソースのKohn–Sham DFTエンジンです。現在のソルバーは平面波を用います。マルチスケール計画には、平面波/原子軌道の結合ソルバー(計画段階)、すでにmainに入っている自己無撞着なimplicit solvationと固定電位(grand-canonical)DFT、研究ブランチで開発中の静電QM/MMおよびMLIP結合、専門ツールとの明示的なインターフェースが含まれます。人、スクリプト、AIエージェントが、型付きインターフェースを通じて計算を実行・観測・制御・検証できます。

## なぜBAANDIか

従来のDFTワークフローは計算を最後まで実行し、1つの原子配置に対する収束した電子構造を返します。この図には3つの欠落があります。

**収束がすべてではありません。** 収束したSCFが最低エネルギーの電子状態とは限りません。初期条件によって異なる自己無撞着解に至ることがあります。

**計算は単一の呼び出しではなくプロセスです。** SCFは停滞・振動・発散し、現状ではジョブを止めて手作業でやり直すのが普通です。実行中の計算の状態はほとんど観測できず、安全に変更することもできません。

**DFTは部品になりつつあります。** 分子動力学、機械学習原子間ポテンシャル、電気化学環境、溶媒・連続体モデルに入力を供給し、AIエージェントも計算を駆動し始めています。物理的に一貫し、機械可読なインターフェースが必要です。

開発は4つの原則に従います。

1. **現代的な電子構造の基盤。** 物理モデル、数値アルゴリズム、計算バックエンドを分離したモジュール式のRust平面波DFTエンジン。正確性と再現性を早すぎる最適化より優先し、テストを通すために許容誤差を緩めません。
2. **電子状態の地形探索。** 収束したSCF1つで十分という前提を超え、物理モデルが許す範囲で準安定解を含む異なる自己無撞着状態を発見・比較・追跡することを目指します。大域的最小は保証しません。
3. **マルチスケール対応のインターフェース。** [結合設計](docs/architecture/scientific-coupling.md)は、構造・密度・ポテンシャル・エネルギー・微分を他の手法と交換する方法を定めます。連続体溶媒と固定電位DFTが先に実装され(ADR 0061、0062、main)、静電QM/MMとMLIP結合は研究ブランチで開発中、平面波-原子軌道の結合ソルバーは別の研究方向です。
4. **観測・制御可能なエージェントネイティブ実行環境。** 数値コアは言語モデル、ネットワーク、ツールプロトコルを知りません。その上に、型付き科学状態、実行制御(ステップ実行、一時停止/再開、チェックポイント、イベントストリーム)、統合(Python/ASE、MLIP、外部ソルバー)、薄いMCPサーバー層を重ねます。ステップ実行と一括実行は同じ数値軌道を保ち、収束判定はエンジンだけが行い、独立した参照検証が既定で有効です。

## 現在の実装範囲

- 平面波基底、周期境界条件、Monkhorst–Pack k点、時間反転と任意の空間対称性による縮約
- ノルム保存擬ポテンシャル(UPF v2の一部)、LDAとPBE
- Davidson固有値解法、Broyden/単純密度混合、既定で有効な不動点検証とエネルギー監査
- 決定論的マルチスレッド(スレッド数によらず同一結果)、Quantum ESPRESSOとの比較検証
- 力、応力、イオン/セル緩和(BFGS、FIRE、任意の前処理付きL-BFGS)、共線スピンとFermi–Dirac(検証に限界あり)、DFT-D3、RPAの構成要素、implicit solvationと固定電位DFT

## 開発状況

BAANDIはまだ実験段階であり、科学的結論には独立した検証が必要です。機能別の表、制約、検証結果は英語の[README](README.md#what-baandi-can-do-today)(自動生成)と[docs/INDEX.md](docs/INDEX.md)にあり、翻訳版には複製しません。

## 使い方

ビルドと最初の実行(詳細は[getting-started](docs/getting-started.md)):

```sh
cargo build --release -p dft-cli   # target/release/baandi
export PSEUDO_DIR=/absolute/path/outside/repository/pseudo
python3 examples/prepare.py 01-si-gamma-lda
input=target/tmp/examples/01-si-gamma-lda/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/si
```

擬ポテンシャルは配布しません。[QEライブラリ](https://www.quantum-espresso.org/pseudopotentials/)または[PseudoDojo](https://www.pseudo-dojo.org/)から入手してください。例01–14は[examples/](examples/README.md)にあります。

## 2026-11-30時点の要約

- **現在使えるもの:** 絶縁体の周期系の全エネルギー・固有値・電子密度、力と応力、固定セルのイオン緩和とセル緩和、implicit solvationと固定電位DFT(対応する非分極セクター)、バンド/DOS、RPAの構成要素。
- **開発中:** 静電QM/MMとMLIP結合(研究ブランチ、mainにはなし)、平面波-原子軌道の結合ソルバー、電子状態探索。
- **未対応:** 検証済みの磁性/金属材料の精度、DFT+U、ハイブリッド汎関数、分子動力学、フォノン、GPU。
- **イオン緩和:** オプションの`precon_lbfgs`(ADR 0058、Proposed)は、dev08の少数の事例でBFGSの0.23–0.67倍の評価回数で0.02 eV/Åに到達しました。一般的な高速化の主張ではありません。
