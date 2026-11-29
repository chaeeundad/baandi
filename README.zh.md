<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <a href="README.ko.md">한국어</a> · <a href="README.ja.md">日本語</a> · <b>中文</b> · <a href="README.es.md">Español</a> · <a href="README.pt.md">Português</a></p>

# BAANDI

**面向材料研究的平面波DFT,目标是在同一代码库中实现多尺度模拟。**

*BAANDI* 是 **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces 的缩写。

BAANDI 是一个实验性的开源 Kohn–Sham DFT 引擎,当前求解器使用平面波。多尺度规划包括:平面波/原子轨道联合求解器(计划中)、已在 main 中的自洽implicit solvation与固定电势(grand-canonical)DFT、在研究分支上开发的静电 QM/MM 与 MLIP 耦合,以及与专用工具的显式接口。人、脚本和 AI 智能体可以通过带类型的接口运行、观测、控制和验证计算。

## 为什么是 BAANDI?

传统 DFT 工作流把计算跑到结束,返回某一原子构型的收敛电子结构。这幅图景缺少三件事。

**收敛不是全部。** 收敛的 SCF 不一定是能量最低的电子态。不同的初始条件可能得到不同的自洽解。

**计算是一个过程,而不是一次调用。** SCF 会停滞、振荡或发散,目前通常的做法是终止作业后手动重来。运行中的计算状态很难观测,也无法安全地修改。

**DFT 越来越成为一个组件。** 它为分子动力学、机器学习原子间势、电化学环境、溶剂与连续介质模型提供输入,AI 智能体也开始驱动它。这需要物理一致、机器可读的接口。

开发遵循四项原则。

1. **现代电子结构基础。** 模块化的 Rust 平面波 DFT 引擎,物理模型、数值算法和计算后端清晰分离。正确性与可复现性优先于过早优化,不会为了通过测试而放宽容差。
2. **电子态景观探索。** 超越“一次收敛的 SCF 就足够”的假设,在物理模型允许的范围内发现、比较并追踪不同的自洽电子态(包括亚稳解)。目标不是保证全局最小。
3. **面向多尺度的接口。** [耦合设计](docs/architecture/scientific-coupling.md)规定了如何与其他方法交换结构、密度、势、能量和导数。连续介质溶剂与固定电势 DFT 已率先实现(ADR 0061、0062,位于 main);静电 QM/MM 与 MLIP 耦合在研究分支上开发;平面波-原子轨道联合求解器是另一个研究方向。
4. **可观测、可控制、面向智能体的运行时。** 数值核心不了解语言模型、网络或工具协议。其上叠加带类型的科学状态、运行时控制(分步执行、暂停/恢复、检查点、事件流)、集成(Python/ASE、MLIP、外部求解器)和轻量的 MCP 服务层。分步与批量执行保持相同的数值轨迹,收敛仅由引擎判定,独立的参考验证默认开启。

## 当前实现范围

- 平面波基组、周期边界条件、Monkhorst–Pack k 点、时间反演与可选的空间对称约化
- 模守恒赝势(UPF v2 子集)、LDA 与 PBE
- Davidson 本征值求解、Broyden/简单密度混合、默认开启的不动点验证与能量审计
- 确定性多线程(结果与线程数无关)、与 Quantum ESPRESSO 的比对验证
- 力、应力、离子/晶胞弛豫(BFGS、FIRE、可选的预条件 L-BFGS)、共线自旋与 Fermi–Dirac(验证有限)、DFT-D3、RPA 构件、implicit solvation与固定电势 DFT

## 开发状态

BAANDI 仍处于实验阶段,科学结论需要独立验证。按功能划分的表格、限制和验证结果见英文 [README](README.md#what-baandi-can-do-today)(自动生成)和 [docs/INDEX.md](docs/INDEX.md),翻译版不再复制。

## 使用方法

构建并首次运行(详见 [getting-started](docs/getting-started.md)):

```sh
cargo build --release -p dft-cli   # target/release/baandi
export PSEUDO_DIR=/absolute/path/outside/repository/pseudo
python3 examples/prepare.py 01-si-gamma-lda
input=target/tmp/examples/01-si-gamma-lda/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/si
```

本项目不分发赝势,请从 [QE 库](https://www.quantum-espresso.org/pseudopotentials/)或 [PseudoDojo](https://www.pseudo-dojo.org/)获取。示例 01–14 见 [examples/](examples/README.md)。

## 截至 2026-11-30 的摘要

- **目前可用:** 绝缘体周期体系的总能量、本征值和电子密度,力与应力,固定晶胞的离子弛豫与晶胞弛豫,implicit solvation与固定电势 DFT(受支持的非极化部分),能带/DOS,RPA 构件。
- **开发中:** 静电 QM/MM 与 MLIP 耦合(研究分支,不在 main 中)、平面波-原子轨道联合求解器、电子态探索。
- **尚不可用:** 经过验证的磁性/金属材料精度、DFT+U、杂化泛函、分子动力学、声子、GPU。
- **离子弛豫:** 可选的 `precon_lbfgs`(ADR 0058,Proposed)在 dev08 的少量算例中,以 BFGS 的 0.23–0.67 倍评估次数达到 0.02 eV/Å。这不是普遍加速的结论。
