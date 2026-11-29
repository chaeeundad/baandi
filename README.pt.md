<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <a href="README.ko.md">한국어</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh.md">中文</a> · <a href="README.es.md">Español</a> · <b>Português</b></p>

# BAANDI

**DFT de ondas planas para pesquisa de materiais, voltado à simulação multiescala em um único código.**

*BAANDI* significa **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces.

O BAANDI é um motor Kohn–Sham DFT experimental e de código aberto. O solver atual usa ondas planas. O programa multiescala inclui um solver conjunto de ondas planas e orbitais atômicos (planejado), solvatação implícita autoconsistente e DFT a potencial fixo (grande canônico), já no main, o acoplamento eletrostático QM/MM e MLIP em desenvolvimento em um ramo de pesquisa, e interfaces explícitas com ferramentas especializadas. Pessoas, scripts e agentes de IA podem executar, observar, controlar e verificar cálculos por meio de interfaces tipadas.

## Por que o BAANDI?

Os fluxos de trabalho DFT convencionais executam o cálculo até o fim e devolvem uma estrutura eletrônica convergida para uma configuração atômica. Três coisas faltam nesse quadro.

**A convergência não é toda a história.** Um SCF convergido não é necessariamente o estado eletrônico de menor energia. Condições iniciais diferentes podem levar a soluções autoconsistentes distintas.

**Um cálculo é um processo, não uma chamada única.** Os SCF estagnam, oscilam ou divergem, e hoje o comum é encerrar o job e recomeçar à mão. O estado de um cálculo em andamento mal pode ser observado e não pode ser alterado com segurança.

**O DFT é cada vez mais um componente.** Ele alimenta dinâmica molecular, potenciais interatômicos de aprendizado de máquina, ambientes eletroquímicos e modelos de solvente ou de contínuo, e agentes de IA começam a operá-lo. São necessárias interfaces fisicamente consistentes e legíveis por máquina.

O desenvolvimento segue quatro princípios.

1. **Uma base moderna de estrutura eletrônica.** Motor DFT de ondas planas modular em Rust, com separação clara entre modelos físicos, algoritmos numéricos e backends. Correção e reprodutibilidade vêm antes da otimização prematura, e nenhuma tolerância é relaxada para fazer um teste passar.
2. **Exploração da paisagem de estados eletrônicos.** Ir além da suposição de que um único SCF convergido basta: descobrir, comparar e acompanhar estados autoconsistentes distintos, inclusive soluções metaestáveis, quando o modelo físico permite. Não se garante o mínimo global.
3. **Interfaces científicas prontas para multiescala.** O [projeto de acoplamento](docs/architecture/scientific-coupling.md) define como trocar estruturas, densidades, potenciais, energias e derivadas com outros métodos. A solvatação contínua e o DFT a potencial fixo foram implementados primeiro (ADR 0061 e 0062, no main); o acoplamento QM/MM eletrostático e MLIP está em um ramo de pesquisa; o solver conjunto de ondas planas e orbitais atômicos é outra linha de pesquisa.
4. **Um ambiente de execução observável, controlável e nativo para agentes.** O núcleo numérico não conhece modelos de linguagem, redes nem protocolos de ferramentas. Sobre ele ficam o estado científico tipado, o controle de execução (passo a passo, pausa/retomada, checkpoints, fluxo de eventos), a integração (Python/ASE, MLIP, solvers externos) e uma camada MCP fina. A execução passo a passo e em lote mantêm a mesma trajetória numérica, só o motor decide a convergência e a verificação independente de referência vem ativada por padrão.

## Escopo atual da implementação

- Base de ondas planas, condições periódicas, pontos k de Monkhorst–Pack, inversão temporal e redução opcional por simetria espacial
- Pseudopotenciais de norma conservada (subconjunto de UPF v2), LDA e PBE
- Diagonalização de Davidson, mistura de densidade Broyden/simples, verificação de ponto fixo ativada por padrão e auditoria de energia
- Multithread determinístico (mesmo resultado com qualquer número de threads), validação contra o Quantum ESPRESSO
- Forças, tensões, relaxação iônica e de célula (BFGS, FIRE, L-BFGS precondicionado opcional), spin colinear e Fermi–Dirac (validação limitada), DFT-D3, blocos de RPA, solvatação implícita e DFT a potencial fixo

## Estado do desenvolvimento

O BAANDI continua experimental e conclusões científicas exigem validação independente. As tabelas por funcionalidade, os limites e os resultados de validação estão no [README](README.md#what-baandi-can-do-today) em inglês (gerado automaticamente) e em [docs/INDEX.md](docs/INDEX.md); não são duplicados nas traduções.

## Uso

Compilação e primeira execução (detalhes em [getting-started](docs/getting-started.md)):

```sh
cargo build --release -p dft-cli   # target/release/baandi
export PSEUDO_DIR=/absolute/path/outside/repository/pseudo
python3 examples/prepare.py 01-si-gamma-lda
input=target/tmp/examples/01-si-gamma-lda/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/si
```

Pseudopotenciais não são distribuídos; obtenha-os na [biblioteca do QE](https://www.quantum-espresso.org/pseudopotentials/) ou no [PseudoDojo](https://www.pseudo-dojo.org/). Os exemplos 01–14 estão em [examples/](examples/README.md).

## Resumo em 2026-11-30

- **Disponível hoje:** energia total, autovalores e densidade eletrônica de sistemas periódicos isolantes, forças e tensões, relaxação iônica a célula fixa e relaxação de célula, solvatação implícita e DFT a potencial fixo (setores não polarizados suportados), bandas/DOS, blocos de RPA.
- **Em desenvolvimento:** acoplamento QM/MM eletrostático e MLIP (ramo de pesquisa, não está no main), solver conjunto de ondas planas e orbitais atômicos, exploração de estados eletrônicos.
- **Ainda indisponível:** precisão validada em materiais magnéticos ou metálicos, DFT+U, funcionais híbridos, dinâmica molecular, fônons, GPU.
- **Relaxação iônica:** o `precon_lbfgs` opcional (ADR 0058, Proposed) atingiu 0,02 eV/Å com 0,23–0,67 vezes as avaliações do BFGS em poucos casos do dev08. Não é uma afirmação geral de aceleração.
