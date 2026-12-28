<p align="center"><img src="docs/img/development-status.svg" alt="正在积极开发，尚非稳定版本。"></p>

<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <a href="README.ko.md">한국어</a> · <a href="README.ja.md">日本語</a> · <b>中文</b> · <a href="README.es.md">Español</a> · <a href="README.pt.md">Português</a></p>

# BAANDI

![各领域路线图进度](https://raw.githubusercontent.com/chaeeundad/baandi/roadmap-progress/progress-zh.svg)

进度条反映当前路线图中已合并的里程碑数量，不代表投入时间或发布准备程度。 [里程碑列表与依据](https://github.com/chaeeundad/baandi/blob/roadmap-progress/ROADMAP-SNAPSHOT.md).

**BAANDI（Bridging Agents And Numerical Density-functional Interfaces）是用 Rust 编写的开源电子结构计算引擎。** 它从平面波 Kohn–Sham DFT 出发，探索如何连接不同尺度的计算方法，以及在 AI 编写实现代码时如何验证科学软件。

## 为什么构建 BAANDI？

Quantum ESPRESSO、VASP、ABINIT、CP2K、SIESTA、LAMMPS 等工具凝聚了研究人员多年的积累。BAANDI 想问的是：如果 AI 降低了实现成本，能否验证过去难以付诸实践的科学想法？以电极与电解液界面为例，表面电荷转移可用 DFT 描述，溶剂运动可用分子动力学采样，更大的体系可能需要机器学习原子间势（MLIP）。连接这些方法时，输入输出、单位和交换的物理量都要对齐。适合使用既有成熟引擎时，我们用明确的接口连接，而不是重写一切。

## 四个研究方向

1. **电子结构计算。** 哈密顿量、特征值、电子密度和 SCF 由显式数值算法计算。混合基组是在覆盖整个晶胞的平面波之外添加局域原子轨道，并非将空间切成两个区域。RPA 和 cRPA 用来研究电子关联和屏蔽。
2. **探索电子态。** SCF 收敛到自洽解，并不代表找到了能量最低的解。比较不同初始密度、磁矩和轨道占据得到的解，并追踪它们在结构或计算条件变化时的演变，是我们的目标。
3. **多尺度模拟。** 隐式溶剂、固定电子化学势的巨正则 DFT、QM/MM 和 DFT-CES、MLIP 耦合分别有不同用途。[耦合设计](docs/architecture/scientific-coupling.md)规定方法间应交换什么数据。这不代表任意组合均已支持。
4. **面向智能体的计算环境。** 区分数值核心、科学状态、运行控制、外部引擎集成和智能体接口。引擎提供带单位的结构化记录，并负责判断 SCF 是否收敛。智能体只应在允许的节点介入，且操作应可追溯。

例如，什么样的结构和电子态有利于甲烷在 TiO<sub>2</sub> 表面的吸附与活化？智能体可以比较表面、吸附位点和初始电子态，并提出含缺陷或溶剂的后续计算。这是研究愿景，不是已经交付的全自主功能。

## 为什么选 Rust？

选择 Rust 是为了与编程智能体协作。类型可以区分能量、密度和电荷等量；安全 Rust 的内存规则和编译器诊断有助于及早发现一些错误，但编译成功不等于物理结果正确。

## AI 写实现，需要哪些验证？

实现从一开始由 AI 编程智能体编写。人类确定问题、物理假设和容差，解释结果，并决定接受哪些变更。我们称之为 **AI-native Verification-Driven Development（AI 原生验证驱动开发）**。实现与测试可能共享同一个错误假设，因此要分开看证据：回归与集成测试、与独立代码的对比、明确假设的 [Lean 4 证明](docs/research/extensible-dft/formal-verification-map.md)、力与能量导数等物理一致性检查，以及在相同准确度和计算资源下的耗时测量。数学定理不自动验证 Rust 实现、浮点误差或物理适用性。

## 参与项目

BAANDI 希望在成熟工具之外为研究人员增加一个选项。提出物理模型、提供参考数据、做独立比较、报告反例、补充证明或改进示例，都是有价值的贡献。人和智能体提交的修改应满足相同的验证标准。[阅读项目介绍全文（韩语）](docs/baandi-introduction.ko.md)。

## 开发状态

BAANDI 仍处于实验阶段,用于科学结论时需要独立验证。除硅的绝缘体工作流外,它还实现了验证有限的共线自旋、Fermi–Dirac 占据、力/应力以及非极化固定占据弛豫。自由磁矩 PBE 仍未获认证,并使用 strict-oracle 回退路径。

近期工作,2026-11-26 至 2026-12-13(详见下方表格和所链接的 ADR):

- **RPA 与 cRPA。** 多能带 NSCF(R1,[ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md))、介电矩阵(R2,[ADR 0054](docs/decisions/0054-response-chi0-conventions.md))和 ACFDT–RPA 关联能(R3,[ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md))在 dev08 上与 Quantum ESPRESSO、Yambo 和 ABINIT 的真实运行比对后被接受(结果见下文)。阶段 R4 新增 `baandi subspace`(原子轨道投影,[ADR 0059](docs/decisions/0059-subspace-atomic-projection.md))、`baandi wannier-export`(Wannier90 文件与规范导入,[ADR 0060](docs/decisions/0060-wannier90-file-interface.md))和 `baandi crpa`(受限 RPA slice 1,带 Madelung q = 0 head,[ADR 0063](docs/decisions/0063-crpa-conventions.md));支持带 Fermi–Dirac 占据的金属。R4 包含 SrVO3 的 RESPACK 比较。请另行核对 QE `projwfc.x` 和 Wannier90 的投影及规范约定。
- **弛豫。** 离子停止规则为原子力范数,FIRE 使用 ASE 单位([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md));弛豫中的默认 SCF 阈值与力容差挂钩([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md));可选的预条件 L-BFGS,`method = "precon_lbfgs"`([ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md),Proposed),在 dev08 的大多数基准算例上所需的评估次数少于 BFGS(见状态表)。对称性起始检查不再拒绝经过裁剪的对称原子起始构型。
- **隐式溶剂化、巨正则 DFT 与 QM/MM / DFT-CES(2) 嵌入(Tracks B 与 C)。** 可扩展 DFT 计划([决策日志](docs/research/extensible-dft/decision-log.md))已将自洽隐式溶剂化([ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md),2026-11-29)、固定电势巨正则 DFT([ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md),2026-11-30),以及周期性静电 QM/MM、DFT-CES(2) 3D 网格耦合与减法式 QM/MLIP([ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md),2026-11-30)合并进 main,每一项都在 `formal/` 下附有 Lean 4 证明(共 80 条经过公理检查的命题;[形式化验证映射](docs/research/extensible-dft/formal-verification-map.md))。可选的平面波/原子轨道混合求解器(Track A)也已并入 main。支持范围见路线图。
- **易用性。** 单一入口:`baandi` 运行由 `input.toml` 中 `[task]` 选定的作业,写出 `progress.jsonl` 流,`baandi watch` 显示正在运行或已完成的作业([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md),Proposed)。输入可以使用紧凑的 `[structure]` 表,也可以直接使用 POSCAR 或扩展 XYZ 文件。DFT-D3 色散([ADR 0048](docs/decisions/0048-dftd3-dispersion.md))是一个可选的构建特性。
- **速度与通用性。** 加速的参考路径现已覆盖 k 点网格、自旋和 Fermi–Dirac 计算(MPI 下的 k 点池、使用完整晶体群的逐点 k 约化、更快的力和应力计算、默认开启的验证预测器);测得的效果见 [docs/performance/](docs/performance/) 和状态表。一次 Materials Project 测试活动将 29 个结构与 Quantum ESPRESSO 7.6 进行了比较(结果见下文)。

构建说明、示例输入、如何运行 CLI 以及如何复现 Quantum ESPRESSO 比对,见 [docs/getting-started.md](docs/getting-started.md);完整的文档地图是 [docs/INDEX.md](docs/INDEX.md)。

## 使用方法

使用固定版本的 Rust 工具链构建(见[前提条件](docs/getting-started.md)):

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

最小的运行会写出 `results.json`(能量、本征值、收敛情况和来源信息)、`density.bin` 和 `density.json`。请检查退出状态和验证结果;
退出码 3 表示预算耗尽。已有的普通运行输出会被覆盖。
生产驱动是 Reference;strict oracle 是一个显式的验证工具。

`baandi` 是一个单一程序([CLI](docs/cli.md#running-and-monitoring),ADR 0053)。在包含 `input.toml` 的目录中,
直接运行 `baandi`(或 `baandi FILE.toml` / `baandi -i FILE.toml`)会执行由 `[task]` 表选定的作业(`scf`、`relax`、
`cell-relax`、`bands`、`dos`、`nscf`、`dielectric`、`rpa`、`subspace`、`wannier-export`、`crpa`、`md`, `phonon`, `transport`, `workflow`, `negf-poisson-3d-model`, `negf`);
上面的子命令保留为别名。每个作业都会写出 `progress.jsonl`,
`baandi watch [DIR]` 显示其实时或最终状态(`--plain` 为纯文本视图)。
结构可以以 `[system]`、紧凑的 `[structure]` 表,或者由可执行程序读取的
POSCAR 或扩展 XYZ 文件给出(`[structure] file = "POSCAR"`,示例 15)。

请从 [QE 的赝势库](https://www.quantum-espresso.org/pseudopotentials/)
或 [PseudoDojo](https://www.pseudo-dojo.org/) 获取匹配的 NC UPF v2 文件;每个教程都写明了所用的文件及其限制。
本项目不分发任何赝势。`PSEUDO_DIR` 由准备辅助脚本使用,
而不是由 CLI 使用:TOML 中的路径是显式的,不会展开环境变量。
参见 [UPF 支持](docs/upf-support.md)、[MPI](docs/wiki/mpi.md) 和 [MKL 设置](docs/howto-mkl.md)。

| 示例 | 工作流 |
| --- | --- |
| [01-si-gamma-lda](examples/01-si-gamma-lda/) | Si Gamma LDA 能量与本征值 |
| [02-si-kmesh](examples/02-si-kmesh/) | 带对称性的 Si Monkhorst–Pack 网格 |
| [03-si-pbe](examples/03-si-pbe/) | Si PBE 与 NLCC |
| [04-bands-dos](examples/04-bands-dos/) | 能带路径与态密度 |
| [05-al-metal-fd](examples/05-al-metal-fd/) | 带 Fermi–Dirac 占据的 Al 金属 |
| [06-fe-spin](examples/06-fe-spin/) | 固定磁矩的 Fe 共线自旋 |
| [07-forces-relax](examples/07-forces-relax/) | 位移后 Si8 的力、应力与离子弛豫 |
| [08-cell-relax](examples/08-cell-relax/) | Si 变胞弛豫 |
| [09-checkpoint-restart](examples/09-checkpoint-restart/) | map 边界检查点与重启 |
| [10-observe](examples/10-observe/) | 观测 SCF 事件流 |
| [11-python](examples/11-python/) | Python 批量、力与分步 API |
| [12-mpi](examples/12-mpi/) | 使用相同 Si 输入的 MPI |
| [13-strict-oracle](examples/13-strict-oracle/) | 用于验证的 strict oracle |
| [14-structure-file](examples/14-structure-file/) | 从结构文件或 Materials Project id 生成输入(`baandi-convert`) |
| [15-poscar-input](examples/15-poscar-input/) | 由可执行程序读取 POSCAR,选择性动力学(selective dynamics)作为弛豫约束 |
| [16-implicit-solvation](examples/16-implicit-solvation/) | 隐式水中的 H2O(广义 Poisson / VASPsol,ADR 0061) |
| [17-grand-canonical-dft](examples/17-grand-canonical-dft/) | LPB 水溶液中固定化学势下的 O2 巨正则 DFT(ADR 0062) |
| [18-qmmm-embedding](examples/18-qmmm-embedding/) | 带展宽与点 MM 电荷的 H2O 周期性静电 QM/MM(ADR 0064) |
| [19-dft-ces-and-qmmlip](examples/19-dft-ces-and-qmmlip/) | H2O DFT-CES(2) 3D 网格耦合、静电势 cube 导出与减法式 QM/MLIP(ADR 0064) |
| [20-workflow-bands-dos](examples/20-workflow-bands-dos/) | 能带和 DOS 共用已验证的 SCF 结果 |
| [21-negf-poisson-3d-model](examples/21-negf-poisson-3d-model/) | 无需 UPF 的自洽 3D Hartree 紧束缚模型 |

命令和输出见[示例](examples/README.md)。请单独检查收敛性和材料精度。
[Python](examples/11-python/) 使用 `baandi-py` 绑定;[MCP](crates/baandi-mcp/README.md)
是一个宿主嵌入的工具适配器,没有可独立加载输入的可执行程序。
更多内容见[入门指南](docs/getting-started.md)、[CLI](docs/cli.md) 和[用户指南](docs/user/)。

<!-- translated-status:begin -->

<a id="what-baandi-can-do-today"></a>
## BAANDI 目前能做什么

> 本节是 [README.md](README.md) 中自动生成的英文章节(由 `scripts/make_readme_figures.py` 生成)的翻译副本,于 2026-12-28 基于提交 6f8811af 制作;如数字或措辞有出入,以英文 README.md 为准。

截至 2026-12-28 的状态,为进行计算的用户撰写。来源:`docs/feature-status.json`(本节由 `scripts/make_readme_figures.py` 生成)。

**目前可用于:** 使用 LDA 或 PBE、在 Gamma 点或 k 网格上计算绝缘体周期体系的总能量、本征值和电子密度。可复现的运行:结果文件带有哈希、选项和能量审计。非极化固定占据体系的固定晶胞离子弛豫,包括一个可选的预条件 L-BFGS 优化器。受支持的非极化 PBE/LDA 范围内的隐式溶剂、固定电势(巨正则)、静电 QM/MM 与 DFT-CES(2) 计算。实验性的响应工作流:多能带 NSCF、在测试过的设置下的介电常数和 RPA 关联能,以及带 Wannier90 文件交换的局域轨道投影。

**尚不可用:** 磁性和金属材料的普遍精度、通用 DFT+U 或 cRPA 参数、自旋或有限温度弛豫、杂化泛函。自旋、NLCC、Fermi–Dirac 的验证有限。

**速度:** 当前的计时结论使用 docs/performance/comparison-rules.md 和 docs/performance/qe-vs-baandi-current.md 中带日期的同模型表格和条件匹配协议。2026-11-05 的转述描述的是较早的实现,并不代表当前参考驱动的性能。Real-Gamma 和 MPI 路径已实现。最新的 dev08 快照,MPI 8 个 rank 对 QE MPI 8 个 rank,各运行一次(2026-11-26,[尝试记录(attempts ledger)](docs/performance/attempts-ledger.md)):BAANDI 墙钟时间与 QE 墙钟时间之比,验证关闭时为 1.06x(si64)和 1.09x(si128),验证开启时为 1.49x 和 1.40x;目标是验证关闭时 0.90x。

### 目前可用

| 领域 | 功能 | 说明 |
|---|---|---|
| 物理 | 平面波 Kohn-Sham DFT | 周期性 NC 平面波 Kohn–Sham DFT;非极化以及受支持的共线范围,占据/XC 限制已有文档说明。 |
| 物理 | LDA(Perdew-Zunger)与 PBE(GGA) | PBE 来自 xcx 库;在相同赝势下与 QE 进行了测试比对。 |
| 物理 | 固定占据的绝缘体 | 固定占据要求采样到的能隙。部分占据请使用单独的 Fermi-Dirac 选项。 |
| k 点 | Gamma、Monkhorst-Pack 网格(平移或不平移)、显式 k 列表 | 时间反演与可选的晶体对称约化;仅保留保持模型、网格和 FFT 网格不变的操作。[证据](tests/reference/symmetry/evidence.json)。 |
| SCF | Broyden/简单密度混合与参考 Davidson | Broyden/简单密度混合与参考 Davidson;默认 beta 0.7/history 8、阈值 5e-9 Ha 且验证开启。StrictOracle 是一条显式的验证路径,也是临时的 G4D 回退。经过验证的 standard 并不等于 strict 认证。自 2026-11-29 起,验证步骤默认使用响应预测器(GV1;dev08 A/B:验证失败次数 10 -> 2,墙钟时间中位数之比 0.986)。 |
| 输入 | 单个 TOML 文件;单位(Ha、Ry、eV、Angstrom、Bohr 等)以及 1/4 或 5.43/2 Angstrom 这样的表达式 | 错误的输入会被拒绝,并给出问题所在的键路径。 |
| 输出 | results.json(能量、本征值、收敛历史、来源信息)与电子密度(二进制 + 元数据) | 每次运行都记录输入和赝势的哈希。 |
| 速度 | 线程预算与确定性 | 通过 [scf] threads = N 设置线程预算(默认 1);同一构建/后端下的确定性与 MPI rank 数下的精度分别检查。参考 k/自旋/FD 计算在 MPI 下分布执行。 |
| 验证 | 在硅上与 Quantum ESPRESSO 7.6 一致(能量、本征值、k 网格、PBE) | 见下方的验证结果。目前只有一个晶胞和一个赝势。 |
| 输出 | 能带结构与态密度(CSV、SVG 图、QE/VASP 风格文件) | `bands` 和 `dos` 子命令:CSV、SVG、QE 与 VASP 风格文件。固定密度的非自洽计算;由仓库测试检查。 |
| 输出 | 电子密度、ELF 和势的 cube、XSF、CHGCAR 和 VTK 文件 | Cube、XSF、CHGCAR 和 VTK 写出器;可在 VESTA、VMD、ParaView 等查看器中打开。测试中按格式规范进行检查。 |
| 稳健性 | 参考收敛与历史上的缓冲能带恢复 | 参考收敛使用其 Davidson Ritz 变化调度、Broyden 混合和独立验证。历史上的缓冲能带恢复是 oracle 证据;它不是生产调参方案。 |
| 易用性 | 输入预检:元素与赝势的对应、SCF 设置、用通俗语言概述将要计算的内容 | `validate` 检查元素与赝势的对应和 SCF 设置,并打印通俗语言的概要;不运行 SCF。 |
| 速度 | 用于 FFT 和矩阵乘积的可选 Intel MKL 后端,在编译时选择 | 可选的 Intel MKL FFT/矩阵后端已在编译期 feature 后实现;默认构建为纯 Rust。端到端测量及其限制见带日期的同模型 dev08 表格。 |
| 速度 | 可选的参考 RMM、参考 ladder 以及 plain/TF 预条件 | 参考 RMM 和参考 ladder 仍是相互隔离的可选算法;参考预条件为 plain 或 TF。已采纳的参考回退分支和被拒绝的实验已在 D3 下移除;保留的选项列在当前的开关清单中。 |
| 运行时 | 参考运行时、checkpoint v2、Python/ASE 与宿主嵌入的 MCP | 参考 stepper/运行时、可观测与受监督的 CLI、checkpoint v2、Python 分步执行以及宿主嵌入的 MCP 已实现,限制有文档说明。旧版预算恢复证据仍属历史;不支持参考路径的预算扩展恢复。数值核心不依赖 LLM/网络。 |
| 输入 | 带许可证和 SHA-256 检查的离线赝势注册表 | `pseudo` 子命令;赝势文件绝不随仓库分发。 |
| 物理 | Fermi-Dirac 占据与化学势 | 适用于受支持的非极化/共线模型的 Fermi–Dirac 占据与化学势,验证有限,并带有空能带检查。参考固定截断能电子 stepper 支持精确的 checkpoint v2;热启动导入和旧版 v1 FD 重启仍不可用。自由磁矩 PBE 使用 G4D oracle 回退。解析合成 oracle 与一次 Al 冒烟测试;没有与 QE 的金属比对。[证据](tests/reference/occupations/summary.json)。 |
| 物理 | 固定上/下自旋电子数的共线自旋 | LDA-PW 与 PBE;合成解析 oracle 与零磁矩 oracle。没有经过验证的磁性材料基态;非共线与自旋轨道耦合仍不可用。[证据](crates/dft-engine/tests/collinear-evidence.json)。 |
| 物理 | Grimme DFT-D3 色散(BJ 与零阻尼) | 可选构建(`--features dftd3`),在运行时加载官方 simple-dftd3 1.7.0 库;在 SCF 之后加到能量、力、应力和弛豫中。与 s-dftd3 程序一致到 1e-16 Ha,与有限差分一致到 1e-10 Ha/Bohr;与 QE vdw_corr='dft-d3' 的比较待进行。[ADR](docs/decisions/0048-dftd3-dispersion.md)。 |
| 物理 | 非线性芯修正与 PseudoDojo NC 文件支持 | 独立的文件头检查与合成 NLCC oracle;Si/MgO 体相冒烟测试,与 QE 的比较待进行。数据集仍未获认证;超软赝势和 PAW 文件另行列出。[证据](tests/reference/datasets/p13c-status.json)。 |
| 物理 | 原子力 | NC LDA/PBE、NLCC、固定自旋和 Fermi-Dirac,来自经过验证的 standard 态(默认)或 strict 认证态;能量有限差分与独立的标量检查。这些验证算例尚未与 QE 比较。[证据](tests/reference/forces/manifest.json)。 |
| 物理 | 空间群对称性(k 点约化、密度对称化) | 可选的 k 点约化与密度对称化;完整/约化、自旋和有限温度检查。不支持磁性自旋交换;与 QE 的比较待进行。[证据](tests/reference/symmetry/evidence.json)。 |
| 响应 | 多能带 NSCF、介电响应与 ACFDT–RPA 关联能 | 实验性的 `nscf`、`dielectric` 和 `rpa` 工作流。[R1–R3 比对](#rpa-building-blocks-many-bands-dielectric-constant-correlation-energy)适用于测试过的设置与约定。 |
| 局域轨道 | 原子轨道投影与 Wannier90 文件交换 | `subspace` 将平面波态投影到局域轨道上并导出实空间跃迁积分。`wannier-export` 为外部 Wannier90 写出输入,其规范可由 `subspace` 读回。支持 Fermi-Dirac 金属和共线自旋;会拒绝切分简并组的能带窗口。[外部比对](tests/reference/response/r4/README.md)待进行。 |
| 静电 | 自洽连续介质隐式溶剂化(广义 Poisson、线性化 Poisson-Boltzmann) | 可选的 `[solvation]` 输入,在 [ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md) 中被接受,并于 2026-11-29 合并进 main。能量、力和应力包含溶剂化项;没有 `[solvation]` 时结果与纯平面波路径逐位相同。在 strict-oracle 和旧版自旋/有限温度路径上会被拒绝。在一个 PseudoDojo PBE 水分子上与有限差分进行了检查(力误差 2.8e-8 Ha/Bohr),并有 24 个关于精确恒等式的 Lean 4 证明;尚未与其他溶剂化代码或实验比较。[报告](docs/research/extensible-dft/gate4-scf-report.md)。 |
| 静电 | 隐式溶剂中的巨正则(固定电极电势)DFT | `[occupations]` 中的可选固定化学势,用于线性化 Poisson-Boltzmann 溶剂中的带电晶胞(要求 kappa > 0),[ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md),于 2026-11-30 合并进 main。用真实赝势的 O2 在 LPB 水中的扫描进行了检查(mu 扫描单调,Maxwell 关系误差 1.4e-9 e),并有 59 条经过公理检查的 Lean 4 命题。未与实验或其他代码进行验证;自由磁矩和 strict-oracle 路径会被拒绝。[报告](docs/research/extensible-dft/gate4-gcdft-report.md)。 |
| 速度 | MPI 分布式参考路径 | MPI 在构建 feature 后实现;其分布式参考路径已按文档化的门槛验证。k 点池默认开启(`auto`,2026-11-27;dev08 MPI 8 个 rank:墙钟时间 GeTe -11 %,B12 -6 %,IrI3 持平;峰值内存 -17 至 -25 %)。 |
| SCF | 带不动点验证的标准收敛配置 | 参考驱动是唯一的生产 standard 路径,带独立验证(ADR 0047)。StrictOracle 保留用于显式验证和 G4D 例外。P17A 的数字仍是历史上未经验证的旧版配置证据。 |
| 物理 | 应力与压强 | 来自经过验证的 standard 态(默认;应力输入默认 5e-11 Ha,暂定)或 strict 态的 NC 冻结基组应变导数;ASE 应变检查和单独的 Pulay 估计;真实 Si/MgO 材料应力无定论;与 QE 的比较待进行。[证据](tests/reference/stress/validation.json)。 |
| 物理 | 固定晶胞离子弛豫 | BFGS(默认)、FIRE 和笛卡尔约束,使用参考 SCF 和实时热启动种子;停止规则为原子力范数([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)),默认 SCF 阈值与力容差挂钩([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md))。可选的 `method = "precon_lbfgs"`(带键图模型 Hessian 的预条件 L-BFGS,[ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md),状态 Proposed):在 2026-11-29 的 dev08 运行中,对 Si8 变体、Si8AlP、一个水分子和 63 原子的 Si:Al/P 空位晶胞,达到 0.02 eV/A 所需的评估次数为原生 BFGS 的 0.23-0.67x,对随机扰动的 MgO8 则次数相同;墙钟时间与评估次数一致,MgO8 除外(每次运行一个核心;63 原子晶胞每次运行 4 个线程)。这只是少量算例,不是普遍加速的结论。优化器续算会恢复优化器状态,但缺少参考轨道种子,并记录一次全新的原子起始回退。CLI 自旋/FD 弛豫仍不可用。仅 Gamma 点的 MgO 不构成体相认证;与 QE 的比较待进行。[证据](tests/reference/relaxation/manifest.json);[预条件 L-BFGS 运行](tests/reference/relax-precon/dev08-2026-11-29/)。 |
| 物理 | 晶胞弛豫 | 变胞弛豫使用参考驱动,冻结 Miller/FFT 支撑,并在最后以名义截断能重建。历史上的合成/各向同性 Si/MgO 重建加精修证据保留其原始驱动;gen19 报告参考/旧版晶格差 6.3e-8 Bohr,压强差 2.3e-9 Ha/Bohr^3。全张量平移网格对称性和截断能收敛仍未确立。与 QE 的比较待进行。[历史证据](tests/reference/relaxation/cell/validation.json);[gen19 转述与限制](docs/decisions/0047-reference-driver-single-path.md#evidence-gen14gen28)。 |
| 物理 | 超软(USPP)与 PAW 赝势:SCF、力、应力与弛豫 | SCF 支持 LDA/PBE、共线自旋、Fermi–Dirac 占据、k 网格和 MPI。下文与 QE 7.6 比较力和应力的 16 次计算均关闭了对称性。PBE PAW 绝对能量尚未验证。利用晶体对称性计算力和固定 Miller 指数的应力时，须采用非自旋极化、固定占据和单一密度网格。 [验证记录](tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md) |
| 多尺度 | 静电 QM/MM、DFT-CES(2) 3D 网格耦合与减法式 QM/MLIP(Track C) | 可选的 `[embedding]` 输入(带精确周期性 QM-MM Ewald 交叉求和的点电荷与高斯展宽 MM 电荷,或 DFT-CES(2) `rho_mm_cube` / `v_pauli_cube` 3D 网格及零均值 `electrostatic_potential` `.cube` 导出)、带 PBC 感知仿射连接原子投影的 Python `SubtractiveQMMM` 以及 `DftCesDriver`,在 [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md) 中被接受并于 2026-11-30 合并进 main。没有 `[embedding]` 时结果与纯平面波运行逐位相同(PseudoDojo PBE H2O |dE|=0, max|dF|=0)。在真实 PseudoDojo PBE H2O 上对照中心有限差分进行了检查(QM 力误差 7.0e-7 Ha/Bohr,展宽/点 MM 力误差 7.2e-9 与 5.7e-9 Ha/Bohr,DFT-CES(2) QM 力误差 6.3e-7 Ha/Bohr,MPI 1 与 4 个 rank 相差在 6.6e-13 Ha 以内),并有 21 个 Lean 4 证明(涵盖溶剂化、巨正则、cRPA 与嵌入共 80 条经过公理检查的命题)。在溶剂化、巨正则、symmetry!=off、应力和 strict-oracle 路径上会被拒绝;尚未与其他 QM/MM 或 DFT-CES 代码进行比较。 |
| 基组 | 平面波与原子轨道混合(PW+AO)求解器 | 通过 `[mixed_basis]` 启用联合变分 PW+AO SCF，支持非自旋极化的 Γ 点及 k 点网格、固定或 Fermi–Dirac 占据、LDA/PBE 及 MPI k 点分布。 解析 Pulay 力和固定占据下的固定晶胞离子弛豫。与 SCF 后的 AO 投影不同，这会改变 SCF 本身的基组。 [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md). |
| 动力学 | 固定晶胞 NVE/NVT-CSVR BOMD 与谐波声子 | 关闭对称性的 NC 纯 PW。有界 restart v3 和只追加的19列CSV；旧v1/v2需要原执行文件。默认中心差分，无NLCC的带隙LDA可选单进程DFPT。 [范围](docs/reference/agent-capabilities.md#phonons-and-md). |
| SCF | Dudarev DFT+U | Reference 自旋或 Fermi–Dirac SCF。非磁性 NC PW+AO Fermi–Dirac 使用独立路径。非零 U 的力和固定 Miller 基组应力支持固定占据的串行 NC 纯 PW 计算,可用 atomic 和 ortho-atomic 投影子。不支持非零 U 的结构弛豫、Pulay 评估、PW+AO 或多进程导数。 [力](https://github.com/chaeeundad/baandi/pull/208) · [应力](https://github.com/chaeeundad/baandi/pull/261). 共线自旋 NC PW+AO 也支持部分 SCF 以及固定 V_U 的能带、DOS 和 NSCF。 [验证记录](https://github.com/chaeeundad/baandi/pull/255) |
| 物理 | USPP/PAW · 固定密度的能带、DOS 和 NSCF | 对绝缘体使用非自旋极化、固定占据和 Davidson 方法，并关闭对称性。支持单网格和双网格。PAW 固定 SCF 的投影子对占据矩阵。不支持能带检查点。 [验证记录](tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md) |
| 输运 | `baandi negf-bulk` | 用正交归一基组计算零偏压体相透射率的实验功能。 [验证记录](docs/validation/negf-phase2-p2a.md) · [结区 (`baandi negf-device`)](docs/validation/negf-phase2-p2b.md) · [固定哈密顿量的电流 (`baandi negf-iv`)](docs/validation/negf-phase3-iv.md) |
| 输运 | 正交归一固定 H NEGF 工作流 | 具名透射率及 I–V 计算： `baandi transport-gnr.toml` (`[task] type = "negf"`); 单进程纯 Rust faer 支持同一生成者的缓存复用，无需 DFT。非正交固定 H 和共线自旋/TMR 仅为库功能，并非 TOML 选项；不支持 SOC、自旋翻转或完整器件 DFT SCF。 [工作流](docs/reference/negf-workflow.md) · [库](docs/validation/negf-phase4ab-nonortho-spin.md) |
| 输运 | `baandi negf-poisson-3d-model` | 单进程、正交归一基组的自洽 Hartree 紧束缚模型。范围不包括完整器件 DFT。 [模型输入](examples/21-negf-poisson-3d-model/README.md) |
| 物理 | `baandi kkr` | 实验性非磁性球形 ASA 和单格点 CPA。Ag50Pd50 请使用已收敛的纯 Ag 和纯 Pd 检查点。从原子初值开始可能失败。 [验证记录](docs/validation/kkr-cpa-threeway-report.md) |
| 输运 | `baandi transport` | 已测试的 Na 和 n 型 MgO 可用串行 NC 体相 CRTA。300 K 的 p 型 MgO 需要单独的 Wannier 子空间路径。 [CRTA](docs/validation/transport-t1-crta.md) · [MgO](docs/research/transport-t2-wannier-subspace.md) |
| CLI | 共享 TOML | 单进程非磁性固定占据纯 PW 的能带和 DOS 共享 SCF。 [范围](docs/architecture/shared-toml-workflows.md). |
| CES | DFT-CES/CES2 | 实验功能包括 ASE、多进程 LAMMPS、持久会话和内存网格交换。集体 QM MPI 仅用于固定构型非磁性 NC 纯 PW。 |

### 正在开发

| 领域 | 功能 | 说明 |
|---|---|---|
| 易用性 | 结构与输入导入器、Materials Project 查询、带许可证和哈希检查的赝势下载、引导式或自然语言风格的 CLI | `baandi-convert`(工作站端,经 ASE 验证)把结构文件或 Materials Project id 转换为输入([示例 14](examples/14-structure-file/));单一入口 `baandi` 运行由 `input.toml` 中 `[task]` 选定的作业([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md),Proposed)。可执行程序原生读取紧凑的 `[structure]` 表以及 POSCAR 或扩展 XYZ 文件,选择性动力学作为弛豫约束([示例 15](examples/15-poscar-input/));每个作业都写出 `progress.jsonl` 流,`baandi watch` 实时显示。赝势下载和引导式或自然语言 CLI 仍在设计中。 |
| 基础设施 | 通用的基准与稳健性测试集(不限于硅) | 用于在多种晶胞形状、能带数和赝势上评判速度和默认值。 |
| 响应 | cRPA 屏蔽相互作用参数 | 实验性的 `crpa` 工作流,slice 1([ADR 0063](docs/decisions/0063-crpa-conventions.md)):受限 chi0(weighted、band 或 none),默认使用 Madelung q = 0 head,裸的与屏蔽的 U/V 张量及其 Kanamori 和 Hubbard 约化,基于原子轨道或 Wannier90 子空间,适用于绝缘体和 Fermi-Dirac 金属。 SrVO3 与 RESPACK 的实验性比较仍有裸 U 偏差。U/J 尚未普遍验证。 [证据](tests/reference/response/crpa/dev08-2026-12-01/README.md) · [RPA/cRPA](docs/roadmap/rpa-crpa-plan.md). |
| 速度 | 可选 GPU 加速 | 首个目标是在单块 NVIDIA H200 上以 FP64 精度完成模守恒 (NC) PBE SCF 计算和不动点验证。目前尚无受支持的 GPU 运行环境或 GPU 基准测试结果。 [#163](https://github.com/chaeeundad/baandi/issues/163) |

### 计划中,尚不可用

| 领域 | 功能 | 说明 |
|---|---|---|
| 物理 | meta-GGA、杂化泛函 | 路线图和验证 oracle 见 docs/research/xc-and-manybody-roadmap.md。 |
| 方法 | 电子态景观探索:多个自洽解、态比较、分支追踪 | 设计见 docs/roadmap/esle.md;在基线完成后开始。 |

<!-- translated-status:end -->

<!-- translated-validation:begin -->

## 验证结果

> 本节是 [README.md](README.md) 中自动生成的英文章节(由 `scripts/make_readme_figures.py` 生成)的翻译副本,于 2026-12-28 基于提交 6f8811af 制作;如数字或措辞有出入,以英文 README.md 为准。

由 `scripts/make_readme_figures.py` 根据 `tests/reference` 中存储的证据和所链接的共线报告生成(请勿手工编辑)。参考:在远程服务器上运行的 Quantum ESPRESSO 7.6(见[验证记录](docs/validation.md))。存储的 QE 表格和截断能扫描由历史上的旧版驱动产生,而非当前的参考驱动。下面的 QE 比对只涵盖一个晶胞(Si 金刚石结构)和一个来源未经核实的赝势;它并不是关于一般材料精度的陈述。

![Total energy versus cutoff](docs/img/cutoff-scan.svg)

| 检查(Si,30 Ry,两个代码使用相同赝势) | k 点 | QE 迭代次数 | 能量差(Ha/原子) | 最大本征值差(Ha) | 容差(能量 / 本征值) | 状态 |
|---|---|---|---|---|---|---|
| LDA 仅 Gamma | 1 | 11 | 1.28e-06 | 1.27e-06 | 1e-4 / 1e-3 | 通过 |
| LDA 2x2x2 | 8 | 9 | 1.28e-06 | 1.99e-06 | 1e-4 / 1e-3 | 通过 |
| LDA 2x2x2,平移 | 4 | 9 | 1.28e-06 | 1.77e-06 | 1e-4 / 1e-3 | 通过 |
| LDA 4x4x4,平移 | 32 | 8 | 1.28e-06 | 2.10e-06 | 1e-4 / 1e-3 | 通过 |
| PBE Gamma(override) | 1 | 12 | 1.70e-06 | 1.27e-06 | 1e-4 / 1e-3 | 通过 |
| PBE 2x2x2,平移(override) | 4 | 9 | 1.69e-06 | 1.82e-06 | 1e-4 / 1e-3 | 通过 |

![k-point comparison](docs/img/kpoint-comparison.svg)

截断能扫描:从 20 到 80 Ry 共 7 个截断能;在每个截断能下与 QE 的能量差都相同(每晶胞 2.54 至 2.57 micro-Ha),这一常数偏移可由 G=0 局域势积分约定解释(验证记录 R4)。4x4x4 与 PBE 证据是转述的文本摘要;其他 LDA 计算是完整文件、经哈希校验的输出。PBE 行在 LDA 赝势上使用 QE 的 `input_dft = 'pbe'` 覆盖:这是对 PBE 实现的代码间一致性测试,而不是该赝势下具有物理意义的 PBE 结果。

### 共线自旋:固定上/下自旋电子数

LDA-PW 与 PBE 合成检查:23 个零磁矩计算重现了非极化引擎的结果,最大能量差 6.66e-15 Ha,密度距离 6.04e-14 Bohr^-3/2。其余 1 个算例给出了相同的非绝缘体拒绝。独立的解析交换/PW92 公式给出的最大能量误差为 7.08e-15 Ha/电子;有限差分势的差异最多 1.39e-11 Ha。这些测试的是固定自旋占据数,而不是磁性材料的基态或与 QE 的一致性。[`crates/dft-engine/tests/collinear-evidence.json`](crates/dft-engine/tests/collinear-evidence.json)。

### 非线性芯修正与 PseudoDojo 文件

Rust 与独立的 Python 文件头读取器对 5 个文件(O、Ni、Al、Mg、Si)结果一致。文件头一致并不等于数据集认证。[`tests/reference/datasets/pseudodojo-headers.json`](tests/reference/datasets/pseudodojo-headers.json)。

合成高斯芯变换与解析公式一致,相对误差 8.33e-16;局域化的 XC 势与有限差分一致到 7.25e-12 Ha。后来的密度下限导数检查最大误差为 2.23e-10 Ha Bohr^3。[`tests/reference/datasets/p13c-status.json`](tests/reference/datasets/p13c-status.json);[`tests/reference/materials/verification.json`](tests/reference/materials/verification.json)。

限制:在粗网格上平移合成 PBE 晶胞会使能量改变 3.08e-06 Ha(未通过 1e-07 Ha 的上限),网格加密后降至 5.17e-09 Ha。存储的孤立原子计算包含失败;所有数据集在可迁移性、鬼态和截断能收敛方面仍未获认证。NLCC 检查点持久化在历史旧版 v1 范围内不可用;这并不是对参考 v2 的一概限制。经过验证的 NC 力/应力导数见下文。

### 真实材料体相计算:Si 与 MgO

使用外部 PseudoDojo 文件、正的均匀初始密度进行的 PBE 计算。这些是计算成功的检查,而不是独立的精度参考;Si 和 MgO 与 QE 的比较待进行。[`tests/reference/materials/results.json`](tests/reference/materials/results.json)。

| 算例 | 截断能(Ha) | SCF 迭代次数 | 总能量(Ha/晶胞) | 电子数误差 | 间接能隙(Ha) |
|---|---:|---:|---:|---:|---:|
| si-20 | 20 | 15 | -8.462317836906 | 5.86e-14 | 0.043357 |
| si-30 | 30 | 15 | -8.462329006518 | 3.91e-14 | 0.043356 |
| si-40 | 40 | 15 | -8.462336822427 | 1.07e-14 | 0.043357 |
| mgo-40 | 40 | 18 | -76.050880851711 | 1.60e-13 | 0.234595 |
| mgo-50 | 50 | 19 | -76.050969240430 | 2.84e-14 | 0.234593 |
| mgo-60 | 60 | 19 | -76.050977170773 | 1.81e-13 | 0.234592 |

这些采样的截断能并不能确立收敛的材料能量或能隙。原子叠加初始化仍不可用;见[范围与验证记录](tests/reference/materials/verification.json)。

### 最低的电子态真的找到了吗?

在最终固定的哈密顿量上进行独立的全矩阵稠密对角化,于存储的采样 k 点检查了 6 个 Si/MgO 算例。最大占据态误差:3.60e-14 Ha;最大缓冲态误差:2.84e-11 Ha。这检查的是本征求解器,而不是与另一个 DFT 代码的一致性。[`tests/reference/spectral/summary.json`](tests/reference/spectral/summary.json)。

一个合成的斜晶胞在 6 次迭代后暴露出虚假的成功:占据态误差 1.514952 Ha,固定 H 能带和超出 27.958044 Ha。可选的最终审计能检测到它;修正后的运行耗尽 100 次迭代,而不是声称收敛。能带和超出并不是修正后的 SCF 总能量。审计默认为 `off`;大算符搜索并不是普遍的完备性证明。[`tests/reference/spectral/final/summary.json`](tests/reference/spectral/final/summary.json);[`tests/reference/spectral/final/verification.json`](tests/reference/spectral/final/verification.json)。

### 标准收敛配置:工作量与 strict 的比较

标准阈值:5e-09 Ha。自 2026-11-16 起,收敛后进行不动点验证的标准路径成为默认(ADR 0043);下面各行是 P17A 历史旧版驱动对未经验证的标准配置的测量。**标准结果未经认证。** 该表比较的是 BAANDI 与它自己的 strict 运行,而不是 QE。能量差按每晶胞计;"不可用"表示没有成功的配对。失败的运行保留其工作量计数。[`tests/reference/perf/p17a/final-report.json`](tests/reference/perf/p17a/final-report.json)。

| 算例 | 状态 strict / standard | SCF 迭代次数 strict / standard | Davidson 步数 strict / standard | E standard - E strict (Ha) |
|---|---|---:|---:|---:|
| si8 | 成功 / 成功 | 15 / 14 | 345 / 69 | +1.00e-09 |
| k444s | 成功 / 成功 | 10 / 9 | 1827 / 866 | +1.33e-10 |
| si-20 | 成功 / 成功 | 15 / 11 | 2865 / 1042 | +2.59e-10 |
| mgo-40 | 成功 / 成功 | 18 / 13 | 1306 / 609 | +1.50e-10 |
| syn20-skew | 成功 / 失败 | 6 / 100 | 15 / 212 | 不可用 |
| syn4-elongated | 成功 / 成功 | 9 / 9 | 31 / 28 | +9.03e-10 |
| syn4-slab | 失败 / 失败 | 100 / 13 | 539 / 57 | 不可用 |
| syn16-gamma | 成功 / 成功 | 10 / 7 | 69 / 24 | +3.66e-10 |
| syn16-k211 | 失败 / 失败 | 100 / 100 | 622 / 442 | 不可用 |

仅有 strict 成功并不能证明谱的完备性(见上面的斜晶胞结果)。阈值标定使用的是转述的 QE 估计误差,而不是独立复现的等精度测量。Mac 计时只是观测,不是服务器加速的结论。[`tests/reference/perf/p17a/default-freeze.json`](tests/reference/perf/p17a/default-freeze.json)。

### 有限温度 Fermi-Dirac 占据

参考:独立的解析占据/熵公式、自由能的有限差分,以及同一引擎的固定占据低温极限;没有 QE 比较。[`tests/reference/occupations/summary.json`](tests/reference/occupations/summary.json);[`tests/reference/occupations/verification.json`](tests/reference/occupations/verification.json)。

合成 SCF:E = -0.461893304214 Ha,F = -0.475756247825 Ha,S/kB = 1.386294361120,共 11 次迭代。随着温度-能量步长从 0.004 减小到 0.001 Ha,熵导数误差从 5.67e-06 降至 3.46e-07(无量纲)。空能带精修使 F 的变化最多 1.55e-14 Ha。在 kB T = 0.001 Ha 时,能量与固定占据的差异为 4.44e-16 Ha。

外部文件 Al 冒烟测试:kB T = 0.01 Ha,截断能 20 Ha,20 条能带,网格 2x2x2,E = -2.308957374807 Ha,8 次迭代。这并不是经过验证的金属材料精度。每次计算都必须检查空能带收敛;有限温度检查点持久化在历史旧版 v1 范围内不可用;参考 v2 的电子续算证据另见下文。

### 晶体对称性:同一计算用更少的 k 点

平移的 Si 网格从 32 个时间反演代表点减少到使用晶体对称性后的 10 个。Mac 墙钟时间中位数(各 3 个样本):3.328 降至 1.106 s;这只是观测,不是服务器基准,也不是与 QE 的比较。[`tests/reference/symmetry/mac-k444s.json`](tests/reference/symmetry/mac-k444s.json)。

同一引擎中完整网格与约化网格的比较(不是独立的 DFT 代码):7 个 Si、MgO 和合成算例的最大能量差为 5.68e-14 Ha,密度距离 1.58e-12 Bohr^-3/2。固定自旋差异:5.55e-17 Ha、5.36e-17 Bohr^-3/2 和 4.44e-16 mu_B。有限温度差异:E 1.11e-15 Ha,F 1.11e-15 Ha,密度 7.88e-16 Bohr^-3/2。[`tests/reference/symmetry/evidence.json`](tests/reference/symmetry/evidence.json)。

只保留保持模型、k 网格和 FFT 网格不变的操作;磁性自旋交换和磁性反幺正操作被禁用。见[对称性范围](docs/validation/symmetry.md);与 QE 的比较待进行。

### 原子力:与能量变化对照检查

中心位移有限差分检查各单独项及收敛后的组合。存储的位移步长:0.01, 0.005, 0.0025 Bohr。[`tests/reference/forces/manifest.json`](tests/reference/forces/manifest.json)。

| 力检查 | 最大差(Ha/Bohr) | 参考 |
|---|---:|---|
| Ewald | 8.06e-08 | 能量有限差分 |
| 冻结局域 | 8.16e-09 | 能量有限差分 |
| 冻结非局域 | 5.36e-07 | 能量有限差分 |
| 收敛后局域 + 非局域 | 3.05e-08 | 总能量有限差分 |
| NLCC 组合 | 5.77e-08 | 总能量有限差分 |
| PBE + NLCC 组合 | 5.73e-08 | 总能量有限差分 |
| 有限温度 | 2.70e-08 | 自由能有限差分 |
| 独立的局域 + Ewald | 5.44e-08 | 第二个标量能量重新实现,有限差分 |
| 零磁矩自旋约化 | 9.92e-16 | 非极化引擎 |

已分辨的 MgO 净力最大分量:3.40e-09 Ha/Bohr(上限 1e-08)。同一清单中的真实文件结果:

| 材料 | 力与有限差分之差(Ha/Bohr) | 数值不确定度之和(Ha/Bohr) |
|---|---:|---:|
| Si | 5.43e-09 | 5.55e-07 |
| MgO | 2.81e-08 | 3.11e-05 |

不确定度涵盖 SCF、截断能和 FFT 网格检查;它不是导数误差。两个和都低于 1e-04 Ha/Bohr 真实力上限的三分之一。这些结果并不能确立赝势的可迁移性。存储的运行使用的是 strict 认证态;自 ADR 0043 起,力也来自通过了不动点验证的 standard 态(默认路径),始终带有完整的 NC 导数。这些算例不验证非零 U 下的力。自旋和有限温度的力已在引擎/CLI 中存在;ASE 适配器仍仅限 Gamma/非极化。[力的范围](docs/validation/forces.md);与 QE 的比较待进行。

Mac 开销观测(每个算例一个样本,不作为性能验收):[`tests/reference/forces/cost.json`](tests/reference/forces/cost.json)。

| 算例 | SCF (s) | 力计算 (s) | 力 / (SCF + 力) |
|---|---:|---:|---:|
| si8 | 2.554 | 1.008 | 28.30% |
| k444s | 2.439 | 0.298 | 10.88% |

### 离子弛豫:在固定晶胞中移动原子

BFGS/FIRE 可用,支持笛卡尔约束。与独立的标量能量扫描相比,压缩/拉伸的合成起始构型在 6.04e-10 Bohr 以内到达周期性最小值。这是一个周期模型,不是孤立分子,也不是全局最小的证明。热启动与全新 SCF 的能量差最多 5.55e-16 Ha。ASE BFGS 与 CLI BFGS 相差 3.62e-07 Bohr 和 7.77e-16 Ha;ASE 是使用 BAANDI 力的独立优化器,而不是另一个 DFT 代码。[`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json)。

仅 Gamma 点的 Si 回到理想的金刚石键:最终原子分数坐标 (0.249999999984, 0.249999999987, 0.249999999983),经过 5 步,最大自由力 5.57e-11 Ha/Bohr。在 4 步的测试用例中,历史旧版驱动在一个已接受的边界之后重启,得到逐字节相同的完整输出文件。[`tests/reference/relaxation/logs/cli-all.log`](tests/reference/relaxation/logs/cli-all.log);[`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json)。

MgO 注意事项:仅 Gamma 点的模型会弛豫离开理想岩盐结构。全新 SCF 的标量能量扫描在理想位置发现负曲率 -0.08178 Ha/Bohr^2;这不是体相结构认证。[`tests/reference/relaxation/mgo-curvature.json`](tests/reference/relaxation/mgo-curvature.json)。不支持 CLI 自旋极化或有限温度弛豫;仅限非极化固定占据(存储的运行为 strict;默认运行在 standard 路径上每一步都进行验证,ADR 0043)。[弛豫范围](docs/validation/relaxation.md);与 QE 的比较待进行。

![Si relaxation force history](docs/img/relaxation-forces.svg)

### 应力:与晶胞应变对照检查

以拉伸为正的应力在固定分数坐标原子和冻结的平面波指标集下对能量(有限温度下为自由能)求导。这检查的是有限基组导数,而不是截断能收敛。应变步长:0.002, 0.001, 0.0005。[`tests/reference/stress/validation.json`](tests/reference/stress/validation.json)。

各单独项与应变能量有限差分的比较(在存储的最小步长处取最大值):[`tests/reference/stress/physics-terms.log`](tests/reference/stress/physics-terms.log)。

| 项 | 差(Ha/Bohr^3) |
|---|---:|
| 动能 | 4.37e-10 |
| Ewald(含背景) | 5.32e-11 |
| 非局域 | 2.34e-08 |
| 局域 | 2.45e-10 |
| Hartree | 1.20e-11 |
| NLCC 芯 | 5.78e-10 |
| XC 度规(LDA/PBE/自旋) | 3.33e-10 |

在 10 个合成总应力算例(斜/平板、局域/非局域、NLCC、PBE、自旋和有限温度)中,最大最终应变误差为 1.30e-09 Ha/Bohr^3;最大原始反对称范数为 8.57e-20 Ha/Bohr^3。ASE 3.26.0 的独立数值应变 oracle(使用 BAANDI 能量)相差 3.67e-10 eV/Angstrom^3。[`tests/reference/stress/validation.json`](tests/reference/stress/validation.json)。

真实文件结果作为收敛的材料应力仍**无定论**;小的应变误差并不能消除截断能/k/网格的不确定度。同一证据文件:

| 算例 | 应变误差(Ha/Bohr^3) | 数值不确定度(Ha/Bohr^3) | 状态 |
|---|---:|---:|---|
| Si-a10.2612 | 1.06e-09 | 1.14e-03 | 无定论 |
| Si-a10.6 | 7.45e-10 | 9.24e-04 | 无定论 |
| MgO-a7.96 | 5.93e-09 | 2.22e-03 | 无定论 |

单独的各向同性 Pulay 估计衡量的是截断能敏感性;其两步之间的离散并不是误差界,不能确立各向异性收敛,也不会被悄悄加到解析张量上。存储的运行使用的是 strict 认证态;自 ADR 0043 起,应力也来自通过了不动点验证的 standard 态(默认路径;应力输入默认 5e-11 Ha,暂定)。[应力范围](docs/validation/stress.md);与 QE 的比较待进行。

Mac 开销观测,每个算例一组开/关。解析时间包括基于力的前提检查;Pulay 扫描另计。[`tests/reference/stress/cost.json`](tests/reference/stress/cost.json)。

| 算例 | SCF (s) | 解析应力 (s) | 应力计算 / (SCF + 应力计算) | Pulay 扫描 (s) | 额外 SCF 次数 |
|---|---:|---:|---:|---:|---:|
| si8 | 2.553 | 3.585 | 58.41% | 8.745 | 3 |
| k444s | 2.460 | 1.982 | 44.61% | 8.533 | 3 |

### 晶胞弛豫

驱动来源:下面存储的合成与各向同性 Si/MgO 重建加精修结果使用的是历史旧版驱动;它们不是新的参考驱动测量。

合成检查把弛豫后的晶格常数与独立的能量-晶格常数精细扫描及抛物线拟合(施加压强下的焓)进行比较。最大相对差:9.24e-07。四方回到立方:相对轴差 1.46e-07。组合的力/应力梯度与 SCF 焓的方向有限差分(共轭性)对照检查:相对误差 5.85e-10。重启:同一构建的输出文件逐字节相同;这是晶胞优化器的续算,而不是电子结构的精确续算。[`tests/reference/relaxation/cell/validation.json`](tests/reference/relaxation/cell/validation.json)。

真实材料计算使用 PseudoDojo PBE 的 Si 和 MgO。以下冻结基组计算保持在每次起始时选定的平面波指标;最终压强再用在名义截断能下重建的基组重新计算。晶格常数是惯用立方晶胞的边长。[`tests/reference/relaxation/cell/real-followup/real-validation.json`](tests/reference/relaxation/cell/real-followup/real-validation.json)。

| 材料 | 截断能(Ha) | 平移网格 | 起始(Bohr) | 弛豫后晶格(Bohr) | 最终重建压强(Ha/Bohr^3) |
|---|---:|---|---:|---:|---:|
| Si | 30 | 4x4x4 | 10.054800 | 10.33446059930 | 3.715e-08 |
| Si | 30 | 4x4x4 | 10.465200 | 10.33451495242 | -1.028e-08 |
| Si | 40 | 4x4x4 | 10.054800 | 10.33435486116 | -1.130e-08 |
| Si | 40 | 4x4x4 | 10.465200 | 10.33435263854 | -9.360e-09 |
| MgO | 50 | 3x3x3 | 7.791000 | 8.03684243825 | 1.758e-07 |
| MgO | 50 | 3x3x3 | 8.109000 | 8.03699649487 | -1.158e-07 |
| MgO | 60 | 3x3x3 | 7.791000 | 8.03704564414 | -2.224e-07 |
| MgO | 60 | 3x3x3 | 8.109000 | 8.03691490880 | 2.479e-08 |

这些冻结基组极小值对截断能的依赖(较高截断能减较低截断能):

| 材料 | 起始 / 名义晶格 | 晶格变化(Bohr) |
|---|---:|---:|
| Si | 0.98 | -1.057e-04 |
| Si | 1.02 | -1.623e-04 |
| MgO | 0.98 | 2.032e-04 |
| MgO | 1.02 | -8.159e-05 |

不同的起始晶胞会选出不同的冻结平面波集合和 FFT 网格。在晶胞应变下它们固定了不同的有效截断能,因此最小化的是不同的有限基组能量。仅冻结基组的 MgO 起始比较在两个截断能下都未通过其原先估计的晶格容差;仅靠很小的优化器残差并不能解决这个问题。后续工作定期重建基组,然后从已接受的几何构型开始新基组的精修循环。它保留原先的容差和仅冻结基组的默认设置。下面的 N 是以离子移动步数计的请求重建间隔。[`tests/reference/relaxation/cell/rebuild-followup/validation.json`](tests/reference/relaxation/cell/rebuild-followup/validation.json)。

| 材料 | 截断能(Ha) | 冻结基组起始差(Bohr,绝对值) |
|---|---:|---:|
| Si | 30 | 5.435e-05 |
| Si | 40 | 2.223e-06 |
| MgO | 50 | 1.541e-04 |
| MgO | 60 | 1.307e-04 |

| 材料 | 截断能(Ha) | N | 起始 / 名义晶格 | 精修循环数 | 弛豫后晶格(Bohr) | 最终重建压强(Ha/Bohr^3) |
|---|---:|---:|---:|---:|---:|---:|
| MgO | 50 | 3 | 0.98 | 2 | 8.03693534348 | -3.300e-11 |
| MgO | 50 | 3 | 1.02 | 2 | 8.03693533091 | -9.214e-12 |
| MgO | 50 | 5 | 0.98 | 2 | 8.03693534985 | -4.507e-11 |
| MgO | 50 | 5 | 1.02 | 2 | 8.03693535277 | -5.059e-11 |
| Si | 30 | 3 | 0.98 | 2 | 10.33450308919 | 7.043e-11 |
| Si | 30 | 3 | 1.02 | 2 | 10.33450315744 | 1.087e-11 |
| Si | 30 | 5 | 0.98 | 2 | 10.33450310470 | 5.690e-11 |
| Si | 30 | 5 | 1.02 | 2 | 10.33450306434 | 9.212e-11 |

| 材料 | 截断能(Ha) | N | 重建 + 精修起始差(Bohr,绝对值) |
|---|---:|---:|---:|
| MgO | 50 | 3 | 1.257e-08 |
| MgO | 50 | 5 | 2.919e-09 |
| Si | 30 | 3 | 6.825e-08 |
| Si | 30 | 5 | 4.036e-08 |

精修后最终重建压强的最大绝对值:9.212e-11 Ha/Bohr^3(容差不变,1e-07 Ha/Bohr^3)。这验证了在所述平移网格上的各向同性弛豫,而不是在平移网格上保持完整对称性的全张量弛豫。不声称截断能收敛。没有与实验或其他代码的比较;与 QE 的比较待进行。见[用法](docs/user/cell-relaxation.md)和[验证范围](docs/validation/cell-relaxation.md)。

### 超软(USPP)与 PAW:与 QE 7.6 对比的力和应力

QE 7.6 与 BAANDI 使用相同的 UPF 文件(GBRV USPP、PSlibrary 1.0.0 PAW;PBE),以及相同的晶胞、原子位置、截断能、FFT 网格、能带数和 smearing,以及相同的底层 k 网格,两边都关闭晶体对称性:QE 计算了完整网格,BAANDI 在适用时使用了时间反演配对。每种材料分别运行一个原子位移(d)以及位移再加上一个包含剪切的固定应变(ds):共 16 次运行。QE 的力和应力符号已用 QE 自身能量的有限差分核对;QE 以压缩为正的应力在比较时翻转符号。阈值:力 1e-04 Ha/Bohr,应力 1e-05 Ha/Bohr^3。[`tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json);[`tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md)。

| 赝势 | 材料 | 最大力差 d / ds (Ha/Bohr) | 同上,扣除 BAANDI 平均力 | 最大应力差 d / ds (Ha/Bohr^3) | 状态 |
|---|---|---|---|---|---|
| USPP (GBRV) | Si | 2.6e-07 / 1.0e-07 | 2.4e-07 / 4.9e-08 | 2.2e-09 / 1.2e-09 | 通过 |
| USPP (GBRV) | MgO | 8.3e-07 / 4.6e-07 | 2.6e-07 / 2.0e-07 | 1.1e-07 / 8.7e-08 | 通过 |
| USPP (GBRV) | GaN | 1.7e-06 / 2.4e-06 | 2.0e-07 / 1.1e-06 | 1.8e-08 / 6.2e-08 | 通过 |
| USPP (GBRV) | Fe(自旋,Fermi-Dirac) | 1.9e-06 / 3.8e-06 | 1.8e-08 / 3.6e-08 | 3.1e-08 / 2.3e-08 | 通过 |
| PAW (PSL 1.0.0) | Si | 1.4e-06 / 1.9e-06 | 2.0e-07 / 1.4e-07 | 4.1e-08 / 4.0e-08 | 通过 |
| PAW (PSL 1.0.0) | MgO | 1.5e-07 / 1.3e-07 | 8.0e-08 / 8.6e-08 | 2.3e-08 / 3.2e-08 | 通过 |
| PAW (PSL 1.0.0) | GaN | 1.0e-06 / 7.8e-07 | 1.7e-07 / 2.1e-07 | 8.0e-08 / 1.3e-07 | 通过 |
| PAW (PSL 1.0.0) | Fe(自旋,Fermi-Dirac) | 2.2e-05 / 2.3e-05 | 4.6e-07 / 4.5e-07 | 6.0e-08 / 4.8e-08 | 通过 |

力的阈值作用于未经修正的原始差值。QE 的力之和为零(最大 |sum F| 3e-18 Ha/Bohr),而 BAANDI 报告未经修正的原始解析力,其和为网格(egg-box)净力;扣除平均力的一列表明,这是差值的主要部分。Fe:两个代码得到同一铁磁态,总磁矩相差在 5.6e-05 mu_B 以内。范围:每种材料一个晶胞,无晶体对称性,无压强-体积曲线。

曾尝试将 ABINIT 10.8.3(安装在同一服务器上)作为第二个代码,但无法使用:它拒绝超软 UPF 文件,只接受模守恒 UPF2 文件,因此无法读取 QE 和 BAANDI 使用的文件。没有 ABINIT 数值,也没有替代数据集。[`tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit)。

PBE PAW 绝对能量未与 QE 对照验证:每个晶胞相差 +5.7e-04 至 +3.4e-03 Ha。一个很可能的解释是 QE 的 PBE PAW 单中心项的径向网格离散化(DEF-BAANDI-003);这一原因尚未确立,也未证明任一代码已达到网格收敛。该差值在两个几何构型下相同,相差在 2e-07 Ha 以内;在所测试的情形中,力和应力在上述阈值内一致。[`tests/reference/uspp-paw/def-baandi-003-2026-12-07`](tests/reference/uspp-paw/def-baandi-003-2026-12-07)。

USPP/PAW 弛豫要求非自旋极化、固定占据并关闭对称性。默认每步重新开始，也可以复用上一步的轨道。不支持 DFT+U、色散修正、溶剂化、嵌入、混合基组、响应、RPA 和 cRPA。仅使用 NC 文件时不支持双网格应力和弛豫。 [`augmented_warm_start`](tests/reference/uspp-paw/relax-warm-2026-12-13/README.md) [`docs/decisions/0067-uspp-paw.md`](docs/decisions/0067-uspp-paw.md).

### 旧版 v1 检查点/重启等价性(合成测试用例)

驱动:历史旧版/oracle 路径,checkpoint v1。参考:同一构建中不中断运行的 BAANDI 引擎。162 次内存重启比较和 18 次二进制文件重启比较逐位保持了能量、密度、轨道、科学迭代历史和证书(不含墙钟计时)。测试用例涵盖立方 Gamma、四个 k 点以及一个斜的双组分晶胞;Linear/Pulay/KerkerPulay;请求的线程数 [1, 4]。不同混合器的热启动最大能量差为 8.22e-15 Ha(验收标准:1e-10 Ha)。暂停的运行时/审计恢复和跨进程 CLI 重启也通过。这些是旧版 v1 的结果,而不是 v2 运行时审计恢复的证据。这些是自洽等价性检查,不是 QE 比较,也不是跨构建重启的承诺。见[格式、命令与限制](docs/checkpoint-format.md)和[存储的证据](tests/reference/checkpoint/results.json)。

### 旧版自愈 SCF:离线预算恢复

驱动:历史旧版/oracle 运行时(P11)。合成双离子 Gamma 测试用例;参考是同一构建中预算为 1000 次迭代的全新、经认证的 BAANDI 运行(不是 QE)。全部四次运行都各重复了两次;归一化的数值结果和每个最终密度/轨道数组在回放时逐位一致。规则恢复和录制的智能体恢复也与参考逐位一致。不需要网络或 LLM。

| 分组 | 收敛 | 迭代次数 | 认证能量(Ha) | 相对参考的误差(Ha) | 应用 / 拒绝 |
|---|---|---|---|---|---|
| 参考 | True | 30 | -4.684561184277879 | 0.0e+00 | 0 / 0 |
| 基线 | False | 1 | — | — | 0 / 0 |
| 规则 | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 0 |
| 智能体 | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 1 |

验收标准为 1e-10 Ha;无效的 beta=1.1 请求被拒绝且不改变状态。这证明的是初始预算修复和确定性控制,而不是数值不稳定性的修复、加速、通用的恢复默认值或全局基态。它不能确立参考路径的预算恢复;参考运行时拒绝预算扩展。[复现并检查来源信息](docs/demos/self-healing-scf.md#executed-p11e-demo),使用 `scripts/demo_self_healing.sh`。

### 参考 checkpoint v2:单独的续算证据

存储的 R8B 报告状态:**BLOCKED**(2026-11-25T07:24:14.618837+00:00);源状态:未提交的实现;v2 explain 包装器的归属扩展待处理。参考:使用相同测试用例、构建、开关和 rank 数的独立、不中断的 BAANDI 轨迹。不涉及 QE 的结论;不声称跨 rank 逐位一致。[`tests/reference/checkpoint/reference-v2-results.json`](tests/reference/checkpoint/reference-v2-results.json)。

| 续算检查 | 逐位一致的比较 / 存储的比较 | 收敛的矩阵算例 | 附加算例 |
|---|---:|---:|---:|
| 内存 | 32 / 32 | 27 | 5 |
| 二进制文件 | 32 / 32 | 27 | 5 |

合成 Gamma、平移 k 网格和斜的双组分测试用例;rank [1, 3, 8],线程 1;确定性的集合通信模拟器;没有物理 MPI 运行。电子结构补充:4 个通过的 FermiDirac、FixedSpin 算例,在 3 个模拟 rank 上,预算 2 个 map。仅测试了两个 map 的耗尽。较长的继承下来的单电子 FD 测试用例在任何检查点之前就拒绝了负的混合 XC 密度;没有更改容差/默认值。跨进程重启一致性:True;explain 检查通过:False。存储的工作区门槛有 1 个失败:checkpoint_v2 跨进程 explain 在成功解码 v2 证据之后,调用了 inspect.rs 中的旧版解码器。

参考 `restart` 写出的是一个 ResultExport 容器和路由伴随文件,而不是普通结果文件或另一次精确续算。v2 不恢复运行时审计状态;不支持策略变更后的检查点。热启动 v2 导入、粗 ladder/外部种子续算以及终止时的精确捕获仍不可用。这些检查不能确立物理 MPI 传输、跨 rank 逐位一致或跨构建兼容性。见[格式与当前限制](docs/checkpoint-format.md)。

### 参考运行时:观测与控制证据

参考:同一构建的普通参考驱动;合成测试用例,没有 QE 参考。rank 范围:引擎测试使用模拟 rank 1/3;CLI 子进程测试使用一个 rank。16 / 16 条观测记录保持一致,包括暂停/恢复以及验证关闭/开启;计数包含每个 rank 的记录。报告还记录了 8 条策略回放记录和 4 条取消记录。[`tests/reference/runtime/generated/reference-results.json`](tests/reference/runtime/generated/reference-results.json)。

存储的基线比较(参考驱动,不是 QE):

| 算例 | 迭代次数 | 能量差(Ha) | 密度 |
|---|---:|---:|---|
| gamma | 7 | 0.00e+00 | 完全相同 |
| k222s | 7 | 0.00e+00 | 完全相同 |
| k222 | 7 | 0.00e+00 | 完全相同 |

基线:`docs/performance/baseline-reference.json`,3 次重复,1 个线程。复杂策略记录既保留了匹配的数值拒绝,也保留了收敛的一致性结果。CLI 智能体端点状态:不可用(Operation not permitted (os error 1));socket-pair 测试是单独的。不支持参考路径的预算扩展恢复;存储的自愈记录拒绝旧版预算策略,不声称任何恢复。没有确立原生 MPI 计时或数值不稳定性的修复。此运行时证据不能确立 v2 运行时审计恢复。见[运行时契约](docs/design/reference-scf.md#runtime-control)。

### Materials Project 结构与 Quantum ESPRESSO 7.6 的比较

测试活动:MPQE gen66(Materials Project 结构 vs Quantum ESPRESSO 7.6);BAANDI 提交 `fb419f49`,2026-11-27。参考:在 dev08 上运行的 Quantum ESPRESSO 7.6,QE 使用 MPI 8 个 rank;PseudoDojo 模守恒 PBE 赝势;每个条目一个来自 Materials Project 的结构(MPQE 01-30,跳过 09)。BAANDI 在验证、力和应力均开启的情况下运行;各运行一次。来源:转述自 dev08 /data/sig-dft/mpqe/RESULT-gen66.md;写入本文件时 Mac 无法访问 dev08。证据 [`tests/reference/mpqe/gen66-summary.json`](tests/reference/mpqe/gen66-summary.json)。

29 个条目,40 行比较,40 行已验证,0 行被标记,0 个失败。

| 所有行中的最大绝对差 | 数值 | 条目 |
|---|---:|---|
| 每原子自由能(Ha) | 7.2e-06 | Au |
| 力分量(Ha/Bohr) | 5.5e-05 | Na4IrO4 |
| 应力分量(Ha/Bohr^3) | 2.8e-07 | |
| 费米能(eV) | 5.0e-05 | |
| 能隙(eV) | 5.5e-05 | |

![Wall time ratio per entry](docs/img/mpqe-wall-ratio.svg)

墙钟时间仅供参考,只比较 k 点集合相同的条目(29 个中的 26 个;排除了 13 Ti2MnIr、23 NaCl、26 LiAlGe,因为 QE 在其自身的容差下检测到更小的对称群,因而 k 点集合不同)。总计:BAANDI 2335.2 s 对 QE 2004.8 s(x1.165)。BAANDI 的分解:验证 179.1 s(QE 没有这一项),仅 SCF 约 1995.7 s 对 QE electrons 1875.4 s,力 48.1 s 加应力 98.5 s 对 QE 力加应力 74.6 s。各条目的比值范围为 0.82 至 1.95;BAANDI 在 Si、B、Na4IrO4 上更快。条目 02, 16, 17, 20, 21, 22, 27, 29 使用对称容差 1e-7 以匹配 QE 的 k 点集合。限制:各运行一次,是包含验证的完整 BAANDI 运行对 QE 的默认布局,而不是 QE 的最佳配置;速度目标另行以 verify-off 运行对 QE 的最佳布局来评判。结构和赝势只是一组 Materials Project 条目,不构成一般精度保证。

<a id="rpa-building-blocks-many-bands-dielectric-constant-correlation-energy"></a>
### RPA 构件:多能带、介电常数、关联能

[RPA/cRPA 计划](docs/roadmap/rpa-crpa-plan.md)的阶段 R1 至 R3,每一阶段都在 dev08 上以相同条件(晶胞、赝势文件、截断能、FFT 网格、k 网格、能带)与独立代码的真实运行进行比较。网格和截断能是用于 oracle 比较的设置,而不是收敛的材料数值。协议:[R1](tests/reference/response/r1/README.md)、[R2](tests/reference/response/r2/README.md)、[R3](tests/reference/response/r3/README.md)。

**R1,多能带 NSCF 本征值与 Quantum ESPRESSO(PWSCF v.7.6)的比较**(`pw.x` nscf,cg,`nbnd` = N_b + 8,比较前 N_b 条;在第一个 k 点的 VBM 处去掉一个常数偏移)。门槛 2e-5 Ha。[`tests/reference/response/r1/dev08-2026-11-27/summary.json`](tests/reference/response/r1/dev08-2026-11-27/summary.json)。

| 算例 | k 点 | 能带 | 对齐后的最大差(Ha) | 偏移(Ha) | 平面波数 | 状态 |
|---|---:|---:|---:|---:|---|---|
| si2-444 | 64 | 400 | 2.32e-06 | -2.07e-06 | 每个 k 点均相同 | 通过 |
| si2-888 | 512 | 400 | 2.32e-06 | -2.07e-06 | 每个 k 点均相同 | 通过 |
| lif-222 | 8 | 40 | 8.05e-06 | +6.33e-06 | 每个 k 点均相同 | 通过 |
| aln-222 | 8 | 80 | 7.84e-06 | +7.25e-06 | 每个 k 点均相同 | 通过 |
| si2-skewed-222 | 8 | 60 | 2.34e-06 | +8.38e-08 | 每个 k 点均相同 | 通过 |

**R2,静态介电常数 eps_inf(omega = 0,q -> 0,RPA)与 Yambo 5.3.0 和 ABINIT 10.8.3 的比较**。Yambo 和 ABINIT 在 Gamma 点舍去了 k+G = 0 的非局域速度项(Yambo 舍去 [V_NL, r] 中整个 k+G = 0 平面波,ABINIT 舍去其 l = 1 梯度);BAANDI 保留了它,因为它是精确 dH/dk 的一部分(k = 0 处的有限差分证明,R2-GAMMA-VEL),因此匹配比较对 Yambo 使用 BAANDI 的诊断速度开关 `no-g0-all`,对 ABINIT 使用 `no-g0`,而默认 `full` 的数值作为 BAANDI 的结果列出。门槛为相对 0.5 %,包含与不包含局域场(LF)两种情况,每个对角分量都检查。[`tests/reference/response/r2/dev08-2026-11-28/summary.json`](tests/reference/response/r2/dev08-2026-11-28/summary.json);首次使用 `full` 与 Yambo 的比较:[`tests/reference/response/r2/dev08-2026-11-27/summary.json`](tests/reference/response/r2/dev08-2026-11-27/summary.json)。

| 算例 | N_G | 能带 | BAANDI 默认 eps_inf 含 LF / 不含 LF | `full` vs Yambo(最大相对差) | `no-g0-all` vs Yambo(最大相对差) | `no-g0` vs ABINIT(最大相对差) | 匹配门槛 |
|---|---:|---:|---|---:|---:|---:|---|
| si2-444 | 65 | 100 | 22.6813 / 24.8945 | 1.1e-05 | 8.0e-06 | 未运行 | 通过 |
| c2-444 | 27 | 100 | 7.1525 / 7.4393 | 4.3e-05 | 6.9e-06 | 未运行 | 通过 |
| lif-444 | 27 | 60 | 1.9988 / 2.0893 | 3.2e-03 | 1.9e-05 | 5.0e-05 | 通过 |
| aln-444 | 67 | 120 | 4.5744 / 4.5431 ; 4.9347 / 4.9010 | 5.2e-03 | 1.3e-05 | 1.4e-05 | 通过 |
| si2-888 | 65 | 100 | 13.4268 / 14.8668 | 1.8e-05 | 未运行 | 未运行 | 通过(仅 `full`) |

AlN:含 LF 时 xx = yy / zz;不含 LF 时 xx = yy / zz。ABINIT 无法读取 Si.pz-vbc.UPF,因此只在 LiF 和 AlN 上运行(其输出沿一个小 q 方向的 eps,4 至 5 位有效数字;BAANDI 的张量投影到该方向)。`full` 的差异(LiF 3.2e-03,AlN 5.2e-03)来自 oracle 在这些粗网格上对 Gamma 的处理(Gamma 权重 1/64, 1/48),而不是 BAANDI 的误差;没有任何东西向 oracle 调参。仅 BAANDI:MPI rank 2/4/8 与 1 相比最多相差相对 6.2e-14,Chebyshev 与稠密能带相比相差 7.0e-10。

**R3,RPA 关联能(ACFDT)与 ABINIT 10.8.3 的比较**(`gwrpacorr`,nfreqim 32;BAANDI `[rpa] response_sphere = "G"`,对每个 q 使用同一个 |G| 球,v = 4 pi/|q+G|^2,每个网格 q 取其第一布里渊区像,即 ABINIT 的约定)。q = 0 项单独报告:两个代码对库仑奇点的处理不同(BAANDI:k.p head 和 wings 对方向取平均;ABINIT:辅助函数,`gw_icutcoul` 6;其另外的选项 3/7/16 使 Si 的 q = 0 项最多改变 0.5 %)。门槛:在每个匹配的截断能下有限 q 求和相差在 1 meV/原子以内。此处 Si 使用 PseudoDojo 文件(ABINIT 无法读取 Si.pz-vbc)。[`tests/reference/response/r3/dev08-2026-11-28/summary.json`](tests/reference/response/r3/dev08-2026-11-28/summary.json)。

| 算例 | E_cut^chi (Ha) | 能带 | BAANDI E_c(Ha/晶胞) | ABINIT E_c(Ha/晶胞) | 有限 q 求和之差(meV/原子) | 单个 q 的最大差(meV/原子) | q = 0 项之差,权重 1/N_q(meV/原子) | 有限 q 门槛 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| si2-dojo-444 | 6 | 181 | -0.437579 | -0.429884 | -0.004 | 0.003 | -104.69 | 通过 |
| si2-dojo-444 | 8 | 283 | -0.445863 | -0.438168 | -0.006 | 0.003 | -104.69 | 通过 |
| si2-dojo-444 | 10 | 411 | -0.450043 | -0.442348 | -0.010 | 0.003 | -104.69 | 通过 |
| si2-dojo-444 | 12 | 537 | -0.452143 | -0.444447 | -0.014 | 0.004 | -104.69 | 通过 |
| lif-444 | 4 | 51 | -0.224771 | -0.224094 | -0.065 | 0.021 | -9.15 | 通过 |
| lif-444 | 5 | 59 | -0.251487 | -0.250803 | -0.062 | 0.025 | -9.25 | 通过 |
| lif-444 | 6 | 65 | -0.265058 | -0.264370 | -0.063 | 0.023 | -9.30 | 通过 |
| lif-444 | 8 | 113 | -0.340970 | -0.340265 | -0.063 | 0.021 | -9.53 | 通过 |
| c2-444 | 4 | 27 | -0.354100 | -0.349503 | +0.273 | 0.112 | -62.82 | 通过 |
| c2-444 | 5 | 51 | -0.430747 | -0.426086 | -0.005 | 0.011 | -63.42 | 通过 |
| c2-444 | 6 | 59 | -0.448918 | -0.444247 | +0.037 | 0.055 | -63.59 | 通过 |
| c2-444 | 8 | 65 | -0.456849 | -0.452174 | +0.010 | 0.004 | -63.61 | 通过 |

因此总 E_c 的差异完全来自 q = 0 项。这是一个随网格加密而消失的约定差异:Si(PseudoDojo,6 Ha,两个代码均在 4x4x4 上做 SCF)在更细 q 网格上的结果:

| q 网格 | N_q | BAANDI E_c(Ha/晶胞) | ABINIT E_c(Ha/晶胞) | 差(meV/原子) | 差 x N_q(Ha/晶胞) |
|---|---:|---:|---:|---:|---:|
| 4x4x4 | 64 | -0.437579 | -0.429884 | -104.7 | -0.492 |
| 6x6x6 | 216 | -0.436348 | -0.434740 | -21.9 | -0.347 |
| 8x8x8 | 512 | -0.436708 | -0.436060 | -8.8 | -0.332 |

![RPA q=0 convergence](docs/img/rpa-q0-convergence.svg)

差 x N_q 趋于约 -0.33 Ha/晶胞,因此剩余的差异按 1/N_q 下降:这是一个纯粹的 q = 0 约定差异(6x6x6 和 8x8x8 的 ABINIT q = 0 项是由总值减去 BAANDI 的有限 q 部分推得的)。ABINIT 的频率网格(nfreqim 16/32/64)使其 E_c 的变化小于 0.001 meV/原子(Si,6 Ha)。仅 BAANDI:MPI rank 2/4/8 与 1 相比给出的 E_c 相差在 1.0e-13 Ha 以内(门槛 1e-09 Ha;Si.pz-vbc,4 Ha,4x4x4)。尚未检查:外推截断能的数值、分子和自旋情形(后续的 R3 项目)。约定:[ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md)、[ADR 0054](docs/decisions/0054-response-chi0-conventions.md)、[ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md)。

### 静电 QM/MM 与 DFT-CES(2) 嵌入(Track C,ADR 0064)

驱动:参考驱动(生产 mpi+mkl release 构建)(已合并的 PR #39,提交 `eed057fd`,以及 PR #46 中独立的物理/cube/连接原子 oracle)。真实赝势基准:12 Bohr 立方晶胞中的 `H2O`,PBE(PseudoDojo NC-SR v0.4 PBE standard(O.upf, H.upf;外部文件,未提交至仓库)),80 Ry,72x72x72 FFT 网格,Gamma,`standard_threshold_ha = 1e-11`,MPI `np=1` 与 `np=4`,中心有限差分步长 `dh = 2e-03` Bohr。

![QM/MM and DFT-CES(2) validation errors](docs/img/qmmm-validation.svg)

| 套件 / 检查 | 实测结果 | 验收门槛 | 状态 |
|---|---|---|---|
| 套件 A:关闭路径纯 PBE `H2O` vs `main`(`|dE|` / `max|dF|`) | 0.0e+00 Ha / 0.0e+00 Ha/Bohr;多余键 `False` | `< 1e-12` / `False` | 通过 |
| 套件 B:QM/MM 类 TIP3P 水嵌入能量(`el_mm` / `ion_mm` / `total`) | +0.135185 / -0.147509 / -0.012325 Ha | 有限且可加的能量台账 | 通过 |
| 套件 B:QM/MM MPI `np=1` vs `np=4`(`|dE|` / `max|dF_qm|` / `max|dF_mm|`) | 6.18e-13 Ha / 1.30e-13 / 3.25e-15 Ha/Bohr | `< 1e-11` | 通过 |
| 套件 B:QM/MM 中心有限差分力(QM `O_x` / 展宽 MM `O_x` / 点 MM `H1_x`) | 7.04e-07 / 7.22e-09 / 5.72e-09 Ha/Bohr | `< 1e-6` Ha/Bohr | 通过 |
| 套件 B:全局动量守恒 `|sum F_qm + sum F_mm|` | 3.60e-05 Ha/Bohr(纯 PBE `main` egg-box 3.36e-05;0.1377 Ha/Bohr 耦合抵消 >99.97%) | 与 egg-box 基线一致 | 通过 |
| 套件 C:DFT-CES(2) 3D 网格(`rho_mm.cube` + `v_pauli.cube`)Pauli / 总能量偏移 | `pauli_ha` = +0.004488 Ha(> 0)/ 总计 = -0.008383 Ha | `pauli_ha > 0` | 通过 |
| 套件 C:DFT-CES(2) MPI `np=1` vs `np=4`(`|dE|` / `max|dF_qm|` / `max|dPhi_cube|`) | 6.64e-13 Ha / 2.12e-13 Ha/Bohr / 3.18e-13 | `< 1e-11` / `< 1e-10` | 通过 |
| 套件 C:DFT-CES(2) QM `O_x` 中心有限差分力与 `electrostatic_potential.cube` 均值 | 6.33e-07 Ha/Bohr;`|mean(phi_QM)|` = 2.42e-15 Ha/e | `< 1e-6` / `< 1e-11` | 通过 |
| L1–L3 与独立 oracle(Lean 4 / 单元 / SCF / CLI / Python / PR #46) | 21 条 Lean 4 定理(共 80 条公理检查),8 个单元、6 个 SCF、4 个 CLI、8 个 Python(+1 个可选 ASE)、3 套 oracle(`SubtractiveQMMM |sum F|` = 2.22e-16) | 全部通过,0 个 `sorry` | 通过 |

范围与限制:内部数值验证(中心有限差分、MPI rank 一致性、Lean 4 代数证明以及独立的物理/cube/连接原子 oracle)。尚未与外部 QM/MM 或 DFT-CES 代码或实验进行能量比较。在溶剂化、巨正则、symmetry!=off、应力和 strict-oracle 路径上会被拒绝。见[存储的证据](tests/reference/embedding/validation.json)和 [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md)。

其他已验证的结果:PBE(xcx)与已发表的闭合形式一致到 2e-16 Ha,LDA 路径逐位不变;k 点引擎在 Gamma 点逐位重现之前的密度;通过 `uom` 进行的单位换算和算术输入表达式使真实 Si 密度逐位不变;快速门槛(`scripts/check.sh`)和 Python 回归测试通过。每次实现经过验证后,结果都会添加到这里。

<!-- translated-validation:end -->

## 架构理念

- **物理先于性能。** 在优化之前先确立数值正确性和物理一致性;每一项优化都经过测量和记录。
- **明确的科学约定。** 单位、符号、坐标系、边界条件和数值假设都有文档说明。
- **模块化,但不做不必要的抽象。** 各组件保持可独立测试、可替换。
- **互操作,但不相互依赖。** 外部软件(包括 AI 智能体)通过 DFT 核心之外定义明确的接口接入。
- **可观测、可控制,但绝不悄无声息。** 任何改变运行中计算的操作都是带类型的、经过验证的、在安全点生效并被记录的。
- **可复现性源于设计。** 计算保留理解和复现它们所需的元数据。
- **没有隐含的物理假设。** 不同的电子态、近似和收敛限制都会被明确展示。
- **通用引擎,而不是硅专用代码。** 默认值和算法依据来自多种体系的证据才被采纳,而不是来自单个基准。
- **开放格式优先。** 结果以标准、广泛可读的格式以及已有成熟代码的约定格式写出。

## 实现

BAANDI 用 **Rust** 编写。开发和验证在 Apple Silicon 上进行,与 Quantum ESPRESSO 的比对验证在 Linux 服务器上运行。默认构建是纯 Rust;可选的 Intel MKL 后端在编译时选择,并且不随项目再分发。默认使用 CPU 运行，数值验证也以 CPU 为基准。

本实现是独立开发的。成熟的代码作为验证的科学参考;不复制它们的源代码,赝势文件也不属于本仓库。

新的物理表述还会经过形式化检查:Lean 4 与 Mathlib 为隐式溶剂化、巨正则和多尺度嵌入模型证明精确恒等式(变分导数、算符正定性、动量守恒、符号和极限情形规则),并提供从每个证明的假设到 Rust 代码的映射([形式化验证映射](docs/research/extensible-dft/formal-verification-map.md))。这些证明是对数值有限差分检查和参考代码检查的补充,绝不取代它们。

## AI 辅助开发

BAANDI 通过一个角色明确的 AI 辅助工作流开发:人类设定科学目标、验证标准和架构方向,并给出最终批准;一个 AI 智能体担任架构师和审查者;其他 AI 智能体在隔离的分支中实现工单。每一项完成声明都通过运行门槛(`scripts/check.sh`)并报告真实的退出码和数字来检查。工单、决策(ADR)、验证记录和智能体运行日志都保存在仓库中。

AI 生成的代码与人类编写的代码遵循同样的正确性、可复现性和科学验证标准。使用 AI 本身并不构成数值或物理正确性的证据。

BAANDI 也正被构建为可由智能体驱动,这是另一回事:上面描述的可控运行时为智能体提供了一种安全、可审计的方式来操作计算。

## 名称

**BAANDI** 是 **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces 的缩写。它也受到 *bandi*(반디)的启发,这是韩语中"萤火虫"的意思:一点微光就能照亮原本隐藏的东西。这个名字体现了照亮传统工作流所忽视的电子态和计算行为、并把人、智能体与数值方法连接起来的愿景。

## 路线图

[已合并范围与验证记录](docs/roadmap/README.md) · `6f8811af`. 本版本不含盲测 VDD 试验及完整的 3D Kohn–Sham Poisson–NEGF。

### 平面波 DFT 与结构性质

- **可用:** 模守恒平面波 SCF（LDA/PBE、Γ 点和 k 点网格）；在支持范围内的共线自旋、Fermi–Dirac 占据、力和应力、离子及晶胞弛豫。
- 支持固定晶胞 NVE、NVT-CSVR、流式重启及谐波声子。长时间真实NVT轨迹、NPT及磁性和金属材料的普遍精度仍未验证。

### PW+AO 混合基组

- **可用:** 通过 `[mixed_basis]` 启用联合变分 PW+AO SCF，支持非自旋极化的 Γ 点及 k 点网格、固定或 Fermi–Dirac 占据、LDA/PBE 及 MPI k 点分布。 [#60](https://github.com/chaeeundad/baandi/pull/60).
- **可用:** 解析 Pulay 力和固定占据下的固定晶胞离子弛豫。与 SCF 后的 AO 投影不同，这会改变 SCF 本身的基组。
- **待基准测试:** H₂O 和 MgO 已有基组大小和精度证据；相同精度下的运行时间优势尚未证实。
- 不同 NC 路径分别支持约束 Γ 自旋 SCF、非磁性对称性、应力和晶胞弛豫、检查点 v2 及能带/DOS/NSCF。不含响应与嵌入。 部分多 k 点共线自旋计算也支持自由磁矩和按原子种类标签指定初始磁化。 [#255](https://github.com/chaeeundad/baandi/pull/255) · [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md).

### 电子响应与关联

- **可用:** 纯平面波态上的能带/DOS 和 AO 投影；在已测试条件下可试用 NSCF、介电响应、RPA 和 cRPA。
- 部分条件下可用 Dudarev DFT+U SCF。更广泛的材料验证尚待完成。 [#59](https://github.com/chaeeundad/baandi/pull/59) / [#78](https://github.com/chaeeundad/baandi/issues/78).

### 溶剂化与多尺度耦合

- **可用:** 隐式溶剂化、恒电位 GC-DFT、静电 QM/MM、DFT-CES 耦合和减法式 QM/MLIP，各有文档所述适用范围。
- `baandi ces input.toml` — 实验功能包括 ASE、多进程 LAMMPS、持久会话和内存网格交换。集体 QM MPI 仅用于固定构型非磁性 NC 纯 PW。 [ADR 0068](docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md).
- 氧化物润湿性偏差尚未解决。系统性电子态探索仍在计划中。 [#121](https://github.com/chaeeundad/baandi/issues/121) · [ESLE](docs/roadmap/esle.md).

### 运行时与智能体工具

- **可用:** TOML 输入及预检、可观测参考 SCF、参考检查点 v2、Python/ASE 和宿主嵌入式 MCP。
- 已提供智能体配方、意图评估样例和检查器。更广泛的评估仍待完成。 [#196](https://github.com/chaeeundad/baandi/pull/196).

### 性能与验证

- **可用:** CPU MPI 和可选 MKL、特定条件下的 QE 对比，以及对明确数学恒等式的 Lean 验证。
- **进行中:** 等精度 CPU 基准测试与更广泛的参考验证。 可选的 GPU 加速功能正在开发中。 [#163](https://github.com/chaeeundad/baandi/issues/163) · [Performance](docs/performance/README.md).

此顺序是探索性的,可能随实现和科学需求而变化。详细计划:[docs/roadmap/](docs/roadmap/)。

## 参与贡献

BAANDI 是一个处于早期阶段的研究软件项目。开发是公开的:issue 和 pull request 在 GitHub 上。请从 [AGENTS.md](AGENTS.md) 和 [docs/INDEX.md](docs/INDEX.md) 开始(阅读顺序、归属、工单格式、验证门槛)。贡献必须通过 `scripts/check.sh`,并保持验证证据的真实可信。贡献条款(GPL、贡献者保留版权、DCO 签署):[CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

BAANDI 依据 GNU 通用公共许可证(GNU General Public License)第 3 版或任何更高版本(GPL-3.0-or-later)授权。

BAANDI 是一个开源的计算材料科学项目,旨在支持协作式的科学研究和软件开发。学术和商业用途均可在 GPL 的条款下使用。

此前以 MIT 许可证发布的版本仍可按其原始许可条款使用。第三方组件、赝势和外部库保留各自的许可证。

许可证全文:[LICENSE](LICENSE)。版权声明:[NOTICE](NOTICE)。此前的 MIT 声明:[LICENSES/](LICENSES/)。

---

*BAANDI:连接智能体与数值密度泛函接口,探索单一电子态之外的物质世界。*
