<p align="center"><img src="docs/img/development-status.svg" alt="Em desenvolvimento ativo. Ainda não é uma versão estável."></p>

<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <a href="README.ko.md">한국어</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh.md">中文</a> · <a href="README.es.md">Español</a> · <b>Português</b></p>

# BAANDI

![Progresso por categoria](https://raw.githubusercontent.com/chaeeundad/baandi/roadmap-progress/progress-pt.svg)

As barras contam os marcos mesclados do plano atual; não indicam tempo investido nem prontidão para lançamento. [Lista de marcos e evidências](https://github.com/chaeeundad/baandi/blob/roadmap-progress/ROADMAP-SNAPSHOT.md).

**BAANDI (Bridging Agents And Numerical Density-functional Interfaces) é um motor de estrutura eletrônica de código aberto escrito em Rust.** Parte da DFT de Kohn–Sham com ondas planas. Queremos conectar métodos de cálculo em várias escalas e entender como verificar software científico cuja implementação é escrita por agentes de IA.

## Por que BAANDI?

Ferramentas como Quantum ESPRESSO, VASP, ABINIT, CP2K, SIESTA e LAMMPS reúnem décadas de pesquisa. Nossa pergunta é outra: se a IA reduz o custo de implementação, podemos testar ideias científicas antes caras demais para programar? Em uma interface entre eletrodo e eletrólito, DFT descreve a transferência de carga; a dinâmica molecular amostra o movimento do solvente; e um potencial interatômico aprendido (MLIP) pode viabilizar sistemas maiores. Acoplar esses métodos exige compatibilizar formatos, unidades e grandezas físicas. Reutilizamos motores já validados quando faz sentido, com interfaces explícitas.

## Quatro direções de pesquisa

1. **Estrutura eletrônica.** Algoritmos numéricos explícitos calculam o Hamiltoniano, os autovalores e a densidade, e executam o SCF. Uma base mista acrescenta orbitais atômicos localizados às ondas planas da célula inteira, sem dividir o espaço em duas regiões. RPA e cRPA tratam correlação eletrônica e blindagem.
2. **Exploração de estados eletrônicos.** A convergência do SCF não garante o estado de menor energia. Queremos comparar soluções a partir de diferentes densidades, momentos magnéticos e ocupações iniciais, e acompanhá-las quando a estrutura ou as condições mudarem.
3. **Simulação multiescala.** Solvatação implícita, DFT grande-canônica com potencial químico eletrônico fixo, QM/MM e DFT-CES e acoplamento a MLIPs têm papéis distintos. O [projeto de acoplamento](docs/architecture/scientific-coupling.md) descreve quais dados devem ser trocados. Isso não indica suporte a todas as combinações.
4. **Um motor para agentes.** Separamos o núcleo numérico, o estado científico, o controle de execução, as integrações e a interface para agentes. O motor decide quando o SCF converge. O agente recebe dados estruturados e suas intervenções precisam ser permitidas e registradas.

Por exemplo, um agente poderia comparar superfícies e sítios para investigar a adsorção e a ativação do metano sobre TiO<sub>2</sub>, e propor cálculos adicionais com defeitos ou solvente. Essa é uma forma de trabalho que queremos viabilizar, não um fluxo autônomo já disponível.

## Por que Rust?

Escolhemos Rust para trabalhar com agentes de programação. Os tipos ajudam a distinguir grandezas como energia, densidade e carga. As regras de memória do Rust seguro e os diagnósticos do compilador ajudam a detectar certos erros, mas compilar não demonstra que os resultados sejam fisicamente corretos.

## Se a IA implementa, quais evidências precisamos?

Agentes de IA escrevem a implementação desde o início. Pessoas definem as perguntas, hipóteses físicas e tolerâncias, interpretam os resultados e decidem quais mudanças aceitar. Chamamos isso de **AI-native Verification-Driven Development**, ou desenvolvimento orientado por verificação. Como implementação e testes podem compartilhar uma hipótese errada, distinguimos cinco evidências: testes de software, comparação com códigos independentes, [provas em Lean 4](docs/research/extensible-dft/formal-verification-map.md), consistência física (como força e derivada de energia) e medições de tempo com precisão e recursos equivalentes. Um teorema não certifica automaticamente o código Rust, o comportamento em ponto flutuante ou a validade física.

## Como contribuir

BAANDI quer ser mais uma opção para a pesquisa, não substituir ferramentas existentes. Propostas de modelos físicos, dados de referência, comparações independentes, contraexemplos, provas e exemplos reproduzíveis também são contribuições. Mudanças escritas por pessoas ou agentes seguem os mesmos critérios de verificação. [Leia a apresentação completa (em coreano)](docs/baandi-introduction.ko.md).

## Estado do desenvolvimento

O BAANDI continua experimental e precisa de validação independente para conclusões científicas. Além do fluxo de trabalho para silício isolante, ele implementa, com validação limitada, spin colinear, ocupações de Fermi–Dirac, forças/tensões e relaxação com ocupação fixa não polarizada. O PBE com momento livre continua não qualificado e usa o fallback do oráculo estrito.

Trabalho recente, de 2026-11-26 a 2026-12-13 (detalhes nas tabelas abaixo e nos ADRs vinculados):

- **RPA e cRPA.** O NSCF com muitas bandas (R1, [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md)), as matrizes dielétricas (R2, [ADR 0054](docs/decisions/0054-response-chi0-conventions.md)) e a energia de correlação ACFDT–RPA (R3, [ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md)) foram aceitos após execuções reais de Quantum ESPRESSO, Yambo e ABINIT no dev08 (resultados abaixo). A etapa R4 acrescenta `baandi subspace` (projeção em orbitais atômicos, [ADR 0059](docs/decisions/0059-subspace-atomic-projection.md)), `baandi wannier-export` (arquivos Wannier90 e importação de gauge, [ADR 0060](docs/decisions/0060-wannier90-file-interface.md)) e `baandi crpa` (fatia 1 do RPA restrito com uma cabeça q = 0 de Madelung, [ADR 0063](docs/decisions/0063-crpa-conventions.md)); metais com ocupações de Fermi–Dirac são suportados. R4 inclui uma comparação de SrVO3 com RESPACK. Confira separadamente as convenções de projeção e calibre do QE `projwfc.x` e Wannier90.
- **Relaxação.** O critério de parada iônico é a norma das forças atômicas e o FIRE usa unidades do ASE ([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)); o limiar SCF padrão dentro de uma relaxação está vinculado à tolerância de força ([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md)); um L-BFGS precondicionado opt-in, `method = "precon_lbfgs"` ([ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md), Proposed), precisou de menos avaliações do que o BFGS na maioria dos casos de benchmark do dev08 (veja a tabela de estado). A verificação de simetria no início não rejeita mais pontos de partida atômicos simétricos truncados (clipped).
- **Solvatação implícita, DFT grande canônico e embedding QM/MM / DFT-CES(2) (Tracks B e C).** O programa de DFT extensível ([registro de decisões](docs/research/extensible-dft/decision-log.md)) incorporou ao main a solvatação implícita autoconsistente ([ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md), 2026-11-29), o DFT grande canônico a potencial fixo ([ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md), 2026-11-30), e o QM/MM eletrostático periódico, o acoplamento em grade 3D DFT-CES(2) e o QM/MLIP subtrativo ([ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md), 2026-11-30), cada um com provas em Lean 4 em `formal/` (80 enunciados com axiomas verificados no total; [mapa de verificação formal](docs/research/extensible-dft/formal-verification-map.md)). O solver misto opcional de ondas planas/orbitais atômicos (Track A) também está no main. Consulte o roteiro para ver seus limites.
- **Usabilidade.** Um único ponto de entrada: `baandi` executa o job escolhido por `[task]` em `input.toml`, grava um fluxo `progress.jsonl` e `baandi watch` mostra um job em execução ou terminado ([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md), Proposed). As entradas podem usar uma tabela compacta `[structure]` ou diretamente um arquivo POSCAR ou XYZ estendido. A dispersão DFT-D3 ([ADR 0048](docs/decisions/0048-dftd3-dispersion.md)) é uma feature de compilação opcional.
- **Velocidade e generalidade.** O caminho de referência acelerado agora cobre malhas de pontos k, spin e execuções com Fermi–Dirac (pools de pontos k sob MPI, redução de k ponto a ponto com o grupo cristalino completo, forças e tensões mais rápidas, um preditor de verificação ativado por padrão); veja [docs/performance/](docs/performance/) e a tabela de estado para o efeito medido. Uma campanha com o Materials Project comparou 29 estruturas com o Quantum ESPRESSO 7.6 (resultados abaixo).

Instruções de compilação, entradas de exemplo, como executar a CLI e como as comparações com o Quantum ESPRESSO são reproduzidas estão em [docs/getting-started.md](docs/getting-started.md); o mapa completo da documentação é [docs/INDEX.md](docs/INDEX.md).

## Uso

Compile com a toolchain Rust fixada (veja os [pré-requisitos](docs/getting-started.md)):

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

A execução mínima grava `results.json` (energia, autovalores, convergência e
procedência), `density.bin` e `density.json`. Verifique o status de saída e a verificação;
a saída 3 significa esgotamento do orçamento. Saídas existentes de execuções comuns são sobrescritas.
O driver de produção é o Reference; o oráculo estrito é uma ferramenta de validação explícita.

`baandi` é um único programa ([CLI](docs/cli.md#running-and-monitoring), ADR 0053). Em um diretório
com `input.toml`, um `baandi` sem argumentos (ou `baandi FILE.toml` / `baandi -i FILE.toml`) executa o job escolhido pela tabela `[task]` (`scf`, `relax`,
`cell-relax`, `bands`, `dos`, `nscf`, `dielectric`, `rpa`, `subspace`, `wannier-export`, `crpa`, `md`, `phonon`, `transport`, `workflow`, `negf-poisson-3d-model`, `negf`);
os subcomandos acima continuam como aliases. Todo job grava `progress.jsonl`, e
`baandi watch [DIR]` mostra seu estado ao vivo ou final (`--plain` para uma visão em texto).
A estrutura pode ser dada como `[system]`, como uma tabela compacta `[structure]`, ou como um
arquivo POSCAR ou XYZ estendido lido pelo executável (`[structure] file = "POSCAR"`, exemplo 15).

Forneça arquivos NC UPF v2 correspondentes da [biblioteca do QE](https://www.quantum-espresso.org/pseudopotentials/)
ou do [PseudoDojo](https://www.pseudo-dojo.org/); cada tutorial indica seu arquivo e seus limites.
Nenhum pseudopotencial é distribuído. `PSEUDO_DIR` é usado pelo auxiliar de
preparação, não pela CLI: os caminhos no TOML são explícitos e não expandem variáveis de ambiente.
Veja [suporte a UPF](docs/upf-support.md), [MPI](docs/wiki/mpi.md) e [configuração do MKL](docs/howto-mkl.md).

| Exemplo | Fluxo de trabalho |
| --- | --- |
| [01-si-gamma-lda](examples/01-si-gamma-lda/) | Energia e autovalores de Si em Gamma com LDA |
| [02-si-kmesh](examples/02-si-kmesh/) | Malha de Monkhorst–Pack de Si com simetria |
| [03-si-pbe](examples/03-si-pbe/) | Si com PBE e NLCC |
| [04-bands-dos](examples/04-bands-dos/) | Caminho de bandas e densidade de estados |
| [05-al-metal-fd](examples/05-al-metal-fd/) | Al metálico com ocupações de Fermi–Dirac |
| [06-fe-spin](examples/06-fe-spin/) | Fe com spin colinear e momento fixo |
| [07-forces-relax](examples/07-forces-relax/) | Forças, tensões e relaxação iônica de Si8 deslocado |
| [08-cell-relax](examples/08-cell-relax/) | Relaxação de Si com célula variável |
| [09-checkpoint-restart](examples/09-checkpoint-restart/) | Checkpoint em fronteira de mapa e reinício |
| [10-observe](examples/10-observe/) | Observar o fluxo de eventos do SCF |
| [11-python](examples/11-python/) | Lote em Python, forças e API passo a passo |
| [12-mpi](examples/12-mpi/) | MPI com a mesma entrada de Si |
| [13-strict-oracle](examples/13-strict-oracle/) | Oráculo estrito para validação |
| [14-structure-file](examples/14-structure-file/) | De arquivo de estrutura ou id do Materials Project para entrada (`baandi-convert`) |
| [15-poscar-input](examples/15-poscar-input/) | POSCAR lido pelo executável, dinâmica seletiva como restrições de relaxação |
| [16-implicit-solvation](examples/16-implicit-solvation/) | H2O em água implícita (Poisson generalizado / VASPsol, ADR 0061) |
| [17-grand-canonical-dft](examples/17-grand-canonical-dft/) | O2 com DFT grande canônico a potencial químico fixo em água LPB (ADR 0062) |
| [18-qmmm-embedding](examples/18-qmmm-embedding/) | QM/MM eletrostático periódico de H2O com cargas MM suavizadas e pontuais (ADR 0064) |
| [19-dft-ces-and-qmmlip](examples/19-dft-ces-and-qmmlip/) | Acoplamento em grade 3D DFT-CES(2) de H2O, exportação cube de potencial eletrostático e QM/MLIP subtrativo (ADR 0064) |
| [20-workflow-bands-dos](examples/20-workflow-bands-dos/) | Compartilhar um SCF verificado entre bandas e DOS |
| [21-negf-poisson-3d-model](examples/21-negf-poisson-3d-model/) | Modelo autoconsistente de ligação forte de Hartree em 3D sem UPF |

Veja os [exemplos](examples/README.md) para os comandos e as saídas. Verifique a convergência e a precisão de cada material separadamente.
[Python](examples/11-python/) usa o binding `baandi-py`; [MCP](crates/baandi-mcp/README.md)
é um adaptador de ferramentas embutido no host, sem executável independente que carregue entradas.
Leia mais em [primeiros passos](docs/getting-started.md), [CLI](docs/cli.md) e [guias do usuário](docs/user/).

<!-- translated-status:begin -->

<a id="what-baandi-can-do-today"></a>
## O que o BAANDI pode fazer hoje

> Esta seção é uma cópia traduzida da seção em inglês gerada automaticamente em [README.md](README.md) (gerada por `scripts/make_readme_figures.py`), feita em 2026-12-28 a partir do commit base 6f8811af; se os números ou o texto divergirem, o README.md em inglês prevalece.

Estado em 2026-12-28, escrito para quem executa cálculos. Fonte: `docs/feature-status.json` (esta seção é gerada por `scripts/make_readme_figures.py`).

**Você pode usá-lo hoje para:** Energia total, autovalores e densidade eletrônica de sistemas periódicos isolantes com LDA ou PBE, em Gamma ou em uma malha k. Execuções reprodutíveis: os arquivos de resultado trazem hashes, opções e a auditoria de energia. Relaxação iônica a célula fixa de sistemas não polarizados com ocupação fixa, incluindo um otimizador L-BFGS precondicionado opt-in. Execuções com solvente implícito, a potencial fixo (grande canônico), de QM/MM eletrostático e DFT-CES(2) nos setores PBE/LDA não polarizados suportados. Fluxos de trabalho de resposta experimentais: NSCF com muitas bandas, constantes dielétricas e energias de correlação RPA nas configurações testadas, e projeção em orbitais localizados, com troca de arquivos com o Wannier90.

**Ainda não disponível:** Precisão geral em materiais magnéticos e metálicos, parâmetros transferíveis de DFT+U ou cRPA, relaxação com spin ou temperatura finita, funcionais híbridos. A validação de spin, NLCC e Fermi–Dirac é limitada.

**Velocidade:** As afirmações atuais de tempo usam as tabelas datadas do mesmo modelo e o protocolo de condições equiparadas em docs/performance/comparison-rules.md e docs/performance/qe-vs-baandi-current.md. O repasse de 2026-11-05 descreve implementações anteriores e não é o desempenho atual do driver de referência. Os caminhos Real-Gamma e MPI estão implementados. Último instantâneo no dev08 com MPI 8 ranks contra QE MPI 8 ranks, uma execução cada (2026-11-26, [registro de tentativas](docs/performance/attempts-ledger.md)): tempo de parede do BAANDI sobre o do QE 1.06x (si64) e 1.09x (si128) com a verificação desativada, 1.49x e 1.40x com a verificação ativada; a meta é 0.90x com a verificação desativada.

### Funciona hoje

| Área | Funcionalidade | Notas |
|---|---|---|
| Física | DFT de Kohn-Sham com ondas planas | DFT de Kohn–Sham periódico de ondas planas NC; setores não polarizados e colineares suportados, com limites de ocupação/XC documentados. |
| Física | LDA (Perdew-Zunger) e PBE (GGA) | O PBE vem da biblioteca xcx; testado contra o QE com o mesmo pseudopotencial. |
| Física | Isolantes com ocupações fixas | Ocupações fixas exigem um gap de banda amostrado. Use a opção separada de Fermi-Dirac para ocupações parciais. |
| Pontos k | Gamma, grades de Monkhorst-Pack (deslocadas ou não), listas k explícitas | Inversão temporal e redução opt-in por simetria cristalina; somente operações que preservam o modelo, a malha e a grade FFT. [Evidência](tests/reference/symmetry/evidence.json). |
| SCF | Mistura de densidade Broyden/simples e Davidson de referência | Mistura de densidade Broyden/simples e Davidson de referência; beta 0.7/histórico 8, limiar 5e-9 Ha e verificação ativada por padrão. O StrictOracle é uma rota de validação explícita e o fallback temporário G4D. O padrão verificado não tem certificação estrita. Desde 2026-11-29 a etapa de verificação usa por padrão um preditor de resposta (GV1; A/B no dev08: tentativas de verificação falhas 10 -> 2, razão mediana do tempo de parede 0.986). |
| Entrada | Um arquivo TOML; unidades (Ha, Ry, eV, Angstrom, Bohr, ...) e expressões como 1/4 ou 5.43/2 Angstrom | Entradas erradas são rejeitadas com o caminho da chave do problema. |
| Saída | results.json (energias, autovalores, histórico de convergência, procedência) e a densidade eletrônica (binário + metadados) | Toda execução registra os hashes da entrada e dos pseudopotenciais. |
| Velocidade | Orçamento de threads e determinismo | Orçamento de threads via [scf] threads = N (padrão 1); o determinismo no mesmo build/backend é verificado separadamente da precisão por número de ranks MPI. O trabalho de referência com k/spin/FD é distribuído sob MPI. |
| Validação | Concorda com o Quantum ESPRESSO 7.6 em silício (energias, autovalores, grades k, PBE) | Veja os resultados de validação abaixo. Até agora, uma célula e um pseudopotencial. |
| Saída | Estruturas de bandas e densidade de estados (CSV, figura SVG, arquivos no estilo QE/VASP) | Subcomandos `bands` e `dos`: CSV, SVG, arquivos no estilo QE e VASP. Cálculo não autoconsistente com densidade fixa; verificado pelos testes do repositório. |
| Saída | Densidade eletrônica, ELF e potenciais como arquivos cube, XSF, CHGCAR e VTK | Escritores cube, XSF, CHGCAR e VTK; abrem no VESTA, VMD, ParaView e visualizadores semelhantes. Verificados contra as especificações de formato nos testes. |
| Robustez | Convergência de referência e recuperação histórica com bandas de reserva | A convergência de referência usa seu cronograma de variação de Ritz do Davidson, mistura de Broyden e verificação independente. A recuperação histórica com bandas de reserva é evidência do oráculo; não é uma receita de ajuste para produção. |
| Usabilidade | Verificação prévia da entrada: elemento versus pseudopotencial, configurações do SCF, resumo em linguagem simples do que será calculado | `validate` verifica elemento versus pseudopotencial e as configurações do SCF e imprime um resumo em linguagem simples; nenhum SCF é executado. |
| Velocidade | Backend opcional Intel MKL para FFT e produtos de matrizes, escolhido em tempo de compilação | O backend opcional Intel MKL para FFT/matrizes está implementado atrás de uma feature de compilação; o build padrão é Rust puro. Veja as tabelas datadas do mesmo modelo no dev08 para medições de ponta a ponta e seus limites. |
| Velocidade | RMM de referência opt-in, escada de referência e precondicionamento simples/TF | O RMM de referência e a escada de referência continuam como algoritmos opt-in isolados; o precondicionamento de referência é simples ou TF. Os ramos de rollback de referência adotados e os experimentos rejeitados foram retirados sob D3; as escolhas mantidas estão listadas no manifesto atual de chaves. |
| Runtime | Runtime de referência, checkpoint v2, Python/ASE e MCP embutido no host | Stepper/runtime de referência, CLI observada e supervisionada, checkpoint v2, execução passo a passo em Python e MCP embutido no host estão implementados com limites documentados. A evidência de recuperação de orçamento legada continua histórica; a recuperação por extensão de orçamento no caminho de referência não é suportada. O núcleo numérico não tem dependência de LLM/rede. |
| Entrada | Registro offline de pseudopotenciais com verificações de licença e SHA-256 | Subcomandos `pseudo`; arquivos de pseudopotencial nunca são distribuídos no repositório. |
| Física | Ocupações de Fermi-Dirac e potencial químico | Ocupações de Fermi–Dirac e potencial químico para os modelos não polarizados/colineares suportados, com validação limitada e verificações de bandas vazias. Os steppers eletrônicos de referência com cutoff fixo suportam checkpoint v2 exato; importações a quente e o reinício FD legado v1 continuam indisponíveis. O PBE com momento livre usa o fallback do oráculo G4D. Oráculos sintéticos analíticos e uma execução de fumaça com Al; sem comparação de metais com o QE. [Evidência](tests/reference/occupations/summary.json). |
| Física | Spin colinear com números fixos de elétrons up/down | LDA-PW e PBE; oráculos sintéticos analíticos e de momento zero. Nenhum estado fundamental de material magnético validado; não colinear e spin-órbita continuam indisponíveis. [Evidência](crates/dft-engine/tests/collinear-evidence.json). |
| Física | Dispersão Grimme DFT-D3 (amortecimento BJ e zero) | Build opcional (`--features dftd3`) que carrega a biblioteca oficial simple-dftd3 1.7.0 em tempo de execução; somada à energia, forças, tensões e relaxação após o SCF. Concorda com o programa s-dftd3 até 1e-16 Ha e com diferenças finitas até 1e-10 Ha/Bohr; comparação com vdw_corr='dft-d3' do QE pendente. [ADR](docs/decisions/0048-dftd3-dispersion.md). |
| Física | Correção não linear de caroço e suporte a arquivos NC do PseudoDojo | Verificações independentes de cabeçalho e oráculos NLCC sintéticos; testes de fumaça de Si/MgO em bulk, comparação com o QE pendente. Os conjuntos de dados continuam não qualificados; arquivos ultrassuaves e PAW são listados separadamente. [Evidência](tests/reference/datasets/p13c-status.json). |
| Física | Forças atômicas | NC LDA/PBE, NLCC, spin fixo e Fermi-Dirac, a partir de um estado padrão verificado (padrão) ou de um estado estrito certificado; diferenças finitas de energia e verificações escalares independentes. A comparação com o QE está pendente para estes casos. [Evidência](tests/reference/forces/manifest.json). |
| Física | Simetria de grupo espacial (redução de pontos k, simetrização da densidade) | Redução de pontos k e simetrização da densidade opt-in; verificações completa/reduzida, de spin e de temperatura finita. Trocas de spin magnéticas não suportadas; comparação com o QE pendente. [Evidência](tests/reference/symmetry/evidence.json). |
| Resposta | NSCF com muitas bandas, resposta dielétrica e energia de correlação ACFDT–RPA | Fluxos de trabalho experimentais `nscf`, `dielectric` e `rpa`. As [comparações R1–R3](#rpa-building-blocks-many-bands-dielectric-constant-correlation-energy) valem para as configurações e convenções testadas. |
| Orbitais localizados | Projeção em orbitais atômicos e troca de arquivos com Wannier90 | `subspace` projeta estados de ondas planas em orbitais localizados e exporta hoppings no espaço real. `wannier-export` grava entradas para o programa externo Wannier90, cujo gauge pode ser lido por `subspace`. Metais com Fermi-Dirac e spin colinear são suportados; uma janela de bandas que divide um grupo degenerado é rejeitada. A [comparação externa](tests/reference/response/r4/README.md) está pendente. |
| Eletrostática | Solvatação implícita contínua autoconsistente (Poisson generalizado, Poisson-Boltzmann linearizado) | Entrada opcional `[solvation]`, aceita no [ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md) e incorporada ao main em 2026-11-29. Energia, forças e tensões incluem os termos de solvatação; sem `[solvation]` os resultados são bit a bit idênticos aos do caminho puro de ondas planas. Rejeitada nos caminhos do oráculo estrito e nos caminhos legados de spin/T finita. Verificada em uma molécula de água PBE do PseudoDojo contra diferenças finitas (erro de força 2.8e-8 Ha/Bohr) e com 24 provas em Lean 4 das identidades exatas; ainda sem comparação com outro código de solvatação nem com experimentos. [Relatório](docs/research/extensible-dft/gate4-scf-report.md). |
| Eletrostática | DFT grande canônico (potencial de eletrodo fixo) em solvente implícito | Potencial químico fixo opcional em `[occupations]` para células carregadas em um solvente de Poisson-Boltzmann linearizado (kappa > 0 obrigatório), [ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md), incorporado ao main em 2026-11-30. Verificado com uma varredura de O2 com pseudopotencial real em água LPB (varredura monotônica em mu, erro da relação de Maxwell 1.4e-9 e) e 59 enunciados em Lean 4 com axiomas verificados. Não validado contra experimentos nem contra outro código; os caminhos de momento livre e do oráculo estrito são rejeitados. [Relatório](docs/research/extensible-dft/gate4-gcdft-report.md). |
| Velocidade | Caminho de referência distribuído com MPI | O MPI está implementado atrás de uma feature de compilação; seu caminho de referência distribuído é validado sob gates documentados. Os pools de pontos k vêm ativados por padrão (`auto`, 2026-11-27; dev08 MPI 8 ranks: tempo de parede GeTe -11 %, B12 -6 %, IrI3 neutro; pico de memória -17 a -25 %). |
| SCF | Perfil de convergência padrão com verificação de ponto fixo | O driver de referência é o único caminho padrão de produção, com verificação independente (ADR 0047). O StrictOracle permanece para validação explícita e para a exceção G4D. Os números do P17A continuam como evidência histórica, não verificada, do perfil legado. |
| Física | Tensões e pressão | Derivadas de deformação NC com base congelada a partir de um estado padrão verificado (padrão; as entradas de tensão usam por padrão 5e-11 Ha, provisório) ou de um estado estrito; verificação de deformação com o ASE e estimativa de Pulay separada; tensões reais de materiais Si/MgO inconclusivas; comparação com o QE pendente. [Evidência](tests/reference/stress/validation.json). |
| Física | Relaxação iônica a célula fixa | BFGS (padrão), FIRE e restrições cartesianas com SCF de referência e sementes a quente ao vivo; o critério de parada é a norma das forças atômicas ([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)) e o limiar SCF padrão está vinculado à tolerância de força ([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md)). `method = "precon_lbfgs"` opt-in (L-BFGS precondicionado com uma hessiana-modelo baseada no grafo de ligações, [ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md), estado Proposed): nas execuções no dev08 de 2026-11-29 precisou de 0.23-0.67x as avaliações do BFGS nativo para chegar a 0.02 eV/A nas variantes de Si8, Si8AlP, uma molécula de água e células de 63 átomos de Si:Al/P com vacância, e da mesma contagem em MgO8 perturbado (rattled); o tempo de parede acompanhou a contagem de avaliações, exceto em MgO8 (um núcleo por execução; 4 threads por execução para as células de 63 átomos). É um conjunto pequeno de casos e não é uma afirmação geral de aceleração. A retomada do otimizador restaura o estado do otimizador, mas não tem a semente de orbitais de referência e registra um fallback para um novo início atômico. A relaxação com spin/FD na CLI continua indisponível. MgO apenas em Gamma não é qualificação de bulk; comparação com o QE pendente. [Evidência](tests/reference/relaxation/manifest.json); [execuções do L-BFGS precondicionado](tests/reference/relax-precon/dev08-2026-11-29/). |
| Física | Relaxação de célula | A relaxação com célula variável usa o driver de referência com suporte Miller/FFT congelado e uma reconstrução final no cutoff nominal. A evidência histórica sintética/isotrópica de Si/MgO com reconstrução e polimento mantém seu driver original; o gen19 relata diferença de rede referência/legado de 6.3e-8 Bohr e diferença de pressão de 2.3e-9 Ha/Bohr^3. A simetria de tensor completo em malha deslocada e a convergência em cutoff continuam não estabelecidas. Comparação com o QE pendente. [Evidência histórica](tests/reference/relaxation/cell/validation.json); [repasse do gen19 e limites](docs/decisions/0047-reference-driver-single-path.md#evidence-gen14gen28). |
| Física | Pseudopotenciais ultrassuaves (USPP) e PAW: SCF, forças, tensão e relaxação | O SCF aceita LDA/PBE, spin colinear, ocupações de Fermi–Dirac, malhas k e MPI. As 16 comparações de forças e tensões com o QE 7.6 abaixo usaram simetria desativada. As energias absolutas PBE PAW continuam sem validação. Com simetria cristalina, as forças e a tensão com índices de Miller fixos exigem spin não polarizado, ocupações fixas e uma única malha de densidade. [Evidência](tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md) |
| Multiescala | QM/MM eletrostático, acoplamento em grade 3D DFT-CES(2) e QM/MLIP subtrativo (Track C) | Entrada opcional `[embedding]` (cargas MM pontuais e suavizadas por gaussiana com soma cruzada de Ewald QM-MM periódica exata, ou grades 3D `rho_mm_cube` / `v_pauli_cube` do DFT-CES(2) mais exportação `.cube` de `electrostatic_potential` com média zero), `SubtractiveQMMM` em Python com projeção afim de átomos de ligação compatível com PBC e `DftCesDriver`, aceitos no [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md) e incorporados ao main em 2026-11-30. Sem `[embedding]` os resultados são bit a bit idênticos aos de execuções puras de ondas planas (PseudoDojo PBE H2O |dE|=0, max|dF|=0). Verificado em H2O PBE real do PseudoDojo contra diferenças finitas centrais (erro de força QM 7.0e-7 Ha/Bohr, erros de força MM suavizada/pontual 7.2e-9 e 5.7e-9 Ha/Bohr, erro de força QM do DFT-CES(2) 6.3e-7 Ha/Bohr, MPI 1 vs 4 ranks dentro de 6.6e-13 Ha) e com 21 provas em Lean 4 (80 enunciados com axiomas verificados no total entre solvatação, grande canônico, cRPA e embedding). Rejeitado nos caminhos de solvatação, grande canônico, symmetry!=off, tensão e oráculo estrito; ainda sem comparação com outro código de QM/MM ou DFT-CES. |
| Conjuntos de base | Solver misto de ondas planas e orbitais atômicos (PW+AO) | SCF variacional conjunto PW+AO via `[mixed_basis]`: ponto Γ e malhas k sem polarização de spin, ocupações fixas ou de Fermi–Dirac, LDA/PBE e distribuição de pontos k via MPI. Forças analíticas de Pulay e relaxação iônica com célula e ocupações fixas. Ao contrário da projeção AO após o SCF, altera a própria base do SCF. [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md). |
| Dinâmica | BOMD NVE/NVT-CSVR de célula fixa e fônons harmônicos | PW puro NC sem simetria; reinício v3 limitado e CSV de 19 colunas somente de anexação. v1/v2 exigem executáveis originais. Diferenças centrais por padrão e DFPT opcional em um rank para LDA com gap sem NLCC. [Escopo](docs/reference/agent-capabilities.md#phonons-and-md). |
| SCF | Dudarev DFT+U | SCF de referência com spin ou Fermi–Dirac. Caminho separado PW+AO NC não magnético com Fermi–Dirac. Forças com U ativo e tensão com base de Miller fixa: NC de ondas planas puras em série com ocupações fixas, projetores atomic e ortho-atomic. Sem relaxação com U ativo, avaliação de Pulay nem derivadas com PW+AO ou múltiplos ranks. [Forças](https://github.com/chaeeundad/baandi/pull/208) · [Tensão](https://github.com/chaeeundad/baandi/pull/261). NC PW+AO com spin colinear também admite certos cálculos SCF e bandas, DOS e NSCF com V_U fixo. [Evidência](https://github.com/chaeeundad/baandi/pull/255) |
| Física | USPP/PAW · Bandas, DOS e NSCF com densidade fixa | Para isolantes use spin não polarizado, ocupações fixas e Davidson sem simetria. Aceitam-se malhas simples e duplas. O PAW fixa a matriz de ocupação dos pares de projetores do SCF. Não há pontos de controle de bandas. [Evidência](tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md) |
| Transporte | `baandi negf-bulk` | Transmissão experimental no sólido sem tensão aplicada em base ortonormal. [Evidência](docs/validation/negf-phase2-p2a.md) · [Junção (`baandi negf-device`)](docs/validation/negf-phase2-p2b.md) · [Corrente com hamiltoniano fixo (`baandi negf-iv`)](docs/validation/negf-phase3-iv.md) |
| Transporte | Fluxo NEGF ortonormal de H fixo | Cálculos nomeados de transmissão e I–V: `baandi transport-gnr.toml` (`[task] type = "negf"`); reutilização de cache do mesmo produtor sem DFT em faer Rust puro de um rank. H fixo não ortogonal e spin colinear/TMR somente na biblioteca, não opções TOML; sem SOC, inversão de spin ou SCF DFT do dispositivo completo. [Fluxo](docs/reference/negf-workflow.md) · [Biblioteca](docs/validation/negf-phase4ab-nonortho-spin.md) |
| Transporte | `baandi negf-poisson-3d-model` | Modelo autoconsistente de ligação forte de Hartree em base ortonormal com um único processo. A DFT do dispositivo completo está fora do escopo. [Entrada do modelo](examples/21-negf-poisson-3d-model/README.md) |
| Física | `baandi kkr` | ASA esférica não magnética e CPA de sítio único experimentais. Para Ag50Pd50 use pontos de controle convergidos de Ag e Pd puros. O início atômico pode falhar. [Evidência](docs/validation/kkr-cpa-threeway-report.md) |
| Transporte | `baandi transport` | CRTA de volume NC em série para os casos testados de Na e MgO tipo n. O caso de MgO tipo p a 300 K requer uma via separada com subespaço de Wannier. [CRTA](docs/validation/transport-t1-crta.md) · [MgO](docs/research/transport-t2-wannier-subspace.md) |
| CLI | TOML compartilhado | PW puro não magnético de ocupação fixa em um rank compartilha o SCF entre bandas e DOS. [Escopo](docs/architecture/shared-toml-workflows.md). |
| CES | DFT-CES/CES2 | ASE, LAMMPS multirrank, sessões persistentes e malhas em memória experimentais. QM MPI coletivo apenas para PW puro NC não magnético de geometria fixa. |

### Em construção agora

| Área | Funcionalidade | Notas |
|---|---|---|
| Usabilidade | Importadores de estrutura e de entrada, consulta ao Materials Project, download de pseudopotenciais com verificações de licença e hash, uma CLI guiada ou em estilo de linguagem natural | `baandi-convert` (lado da estação de trabalho, verificado com ASE) transforma um arquivo de estrutura ou um id do Materials Project em uma entrada ([exemplo 14](examples/14-structure-file/)); um único ponto de entrada `baandi` executa o job escolhido por `[task]` em `input.toml` ([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md), Proposed). O executável lê nativamente uma tabela compacta `[structure]` e arquivos POSCAR ou XYZ estendido, com dinâmica seletiva como restrições de relaxação ([exemplo 15](examples/15-poscar-input/)); todo job grava um fluxo `progress.jsonl` que `baandi watch` mostra ao vivo. O download de pseudopotenciais e uma CLI guiada ou em linguagem natural ainda estão em projeto. |
| Infraestrutura | Suíte geral de benchmark e robustez (não apenas silício) | Usada para julgar velocidade e valores padrão em muitas formas de célula, números de bandas e pseudopotenciais. |
| Resposta | Parâmetros de interação blindada do cRPA | Fluxo de trabalho experimental `crpa`, fatia 1 ([ADR 0063](docs/decisions/0063-crpa-conventions.md)): chi0 restrito (ponderado, por bandas ou nenhum), cabeça de Madelung em q = 0 por padrão, tensores U/V nus e blindados com reduções de Kanamori e de Hubbard, em subespaços de orbitais atômicos ou do Wannier90 tanto para isolantes como para metais com Fermi-Dirac. Comparação experimental de SrVO3 com RESPACK. Persiste diferença em U nu. Sem validação geral de U/J. [Evidência](tests/reference/response/crpa/dev08-2026-12-01/README.md) · [RPA/cRPA](docs/roadmap/rpa-crpa-plan.md). |
| Velocidade | Aceleração opcional por GPU | O primeiro objetivo é realizar um cálculo SCF PBE com pseudopotenciais de norma conservada (NC) em FP64 em uma única NVIDIA H200, incluindo a verificação do ponto fixo. Ainda não há ambiente de execução em GPU com suporte nem resultados de benchmarks em GPU. [#163](https://github.com/chaeeundad/baandi/issues/163) |

### Planejado, ainda não disponível

| Área | Funcionalidade | Notas |
|---|---|---|
| Física | meta-GGA, funcionais híbridos | O roteiro e os oráculos de validação estão em docs/research/xc-and-manybody-roadmap.md. |
| Método | Exploração da paisagem de estados eletrônicos: várias soluções autoconsistentes, comparação de estados, acompanhamento de ramos | Projeto em docs/roadmap/esle.md; começa depois que a base estiver completa. |

<!-- translated-status:end -->

<!-- translated-validation:begin -->

## Resultados de validação

> Esta seção é uma cópia traduzida da seção em inglês gerada automaticamente em [README.md](README.md) (gerada por `scripts/make_readme_figures.py`), feita em 2026-12-28 a partir do commit base 6f8811af; se os números ou o texto divergirem, o README.md em inglês prevalece.

Gerado por `scripts/make_readme_figures.py` a partir da evidência armazenada em `tests/reference` e do relatório colinear vinculado (não editar à mão). Referência: Quantum ESPRESSO 7.6 executado em um servidor remoto (veja o [registro de validação](docs/validation.md)). A tabela do QE armazenada e a varredura de cutoff foram produzidas pelo driver legado histórico, não pelo driver de referência atual. A comparação com o QE abaixo cobre uma célula (Si diamante) e um pseudopotencial de procedência não verificada; não é uma afirmação sobre a precisão geral para materiais.

![Energia total versus cutoff](docs/img/cutoff-scan.svg)

| Verificação (Si, 30 Ry, mesmo pseudopotencial nos dois códigos) | pontos k | iterações do QE | diferença de energia (Ha/átomo) | maior diferença de autovalor (Ha) | tolerância (energia / autovalor) | estado |
|---|---|---|---|---|---|---|
| LDA somente Gamma | 1 | 11 | 1.28e-06 | 1.27e-06 | 1e-4 / 1e-3 | aprovado |
| LDA 2x2x2 | 8 | 9 | 1.28e-06 | 1.99e-06 | 1e-4 / 1e-3 | aprovado |
| LDA 2x2x2, deslocada | 4 | 9 | 1.28e-06 | 1.77e-06 | 1e-4 / 1e-3 | aprovado |
| LDA 4x4x4, deslocada | 32 | 8 | 1.28e-06 | 2.10e-06 | 1e-4 / 1e-3 | aprovado |
| PBE Gamma (override) | 1 | 12 | 1.70e-06 | 1.27e-06 | 1e-4 / 1e-3 | aprovado |
| PBE 2x2x2, deslocada (override) | 4 | 9 | 1.69e-06 | 1.82e-06 | 1e-4 / 1e-3 | aprovado |

![Comparação de pontos k](docs/img/kpoint-comparison.svg)

Varredura de cutoff: 7 cutoffs de 20 a 80 Ry; a diferença de energia em relação ao QE é a mesma em todos os cutoffs (2.54 a 2.57 micro-Ha por célula), um deslocamento constante explicado pela convenção da integral do potencial local em G=0 (registro de validação R4). As evidências 4x4x4 e PBE são resumos em texto repassados; as demais execuções LDA são saídas completas com hash verificado. As linhas PBE usam o override `input_dft = 'pbe'` do QE sobre o pseudopotencial LDA: um teste de consistência entre códigos da implementação PBE, não um resultado PBE fisicamente significativo para esse pseudopotencial.

### Spin colinear: números fixos de elétrons up/down

Verificações sintéticas LDA-PW e PBE: 23 cálculos com momento zero reproduzem o motor não polarizado com diferença máxima de energia de 6.66e-15 Ha e distância de densidade de 6.04e-14 Bohr^-3/2. O 1 caso restante dá a mesma rejeição por não ser isolante. Fórmulas analíticas independentes de troca/PW92 dão erro máximo de energia de 7.08e-15 Ha/elétron; os potenciais por diferenças finitas diferem no máximo em 1.39e-11 Ha. Isso testa populações de spin fixas, não o estado fundamental de um material magnético nem a concordância com o QE. [`crates/dft-engine/tests/collinear-evidence.json`](crates/dft-engine/tests/collinear-evidence.json).

### Correção não linear de caroço e arquivos do PseudoDojo

Leitores de cabeçalho em Rust e em Python independentes concordam para 5 arquivos (O, Ni, Al, Mg, Si). Identidade de cabeçalho não é qualificação do conjunto de dados. [`tests/reference/datasets/pseudodojo-headers.json`](tests/reference/datasets/pseudodojo-headers.json).

Transformadas sintéticas de caroço gaussiano concordam com a fórmula analítica com erro relativo de 8.33e-16; potenciais XC localizados concordam com diferenças finitas até 7.25e-12 Ha. A verificação posterior da derivada com piso de densidade tem erro máximo de 2.23e-10 Ha Bohr^3. [`tests/reference/datasets/p13c-status.json`](tests/reference/datasets/p13c-status.json); [`tests/reference/materials/verification.json`](tests/reference/materials/verification.json).

Limites: transladar a célula PBE sintética muda a energia em 3.08e-06 Ha na grade grossa (falha no limite de 1e-07 Ha), caindo para 5.17e-09 Ha com refinamento da grade. As execuções de átomos isolados armazenadas incluem falhas; todos os conjuntos de dados continuam não qualificados quanto a transferibilidade, estados fantasmas e convergência em cutoff. A persistência de checkpoint com NLCC não está disponível no escopo legado histórico v1; isso não é uma restrição geral ao caminho de referência v2. As derivadas validadas de força/tensão NC são relatadas abaixo.

### Execuções de materiais reais em bulk: Si e MgO

Cálculos PBE com arquivos externos do PseudoDojo, densidade inicial uniforme positiva. São verificações de cálculos bem-sucedidos, não uma referência independente de precisão; comparação com o QE pendente para Si e MgO. [`tests/reference/materials/results.json`](tests/reference/materials/results.json).

| Caso | Cutoff (Ha) | Iterações SCF | Energia total (Ha/célula) | Erro no número de elétrons | Gap indireto (Ha) |
|---|---:|---:|---:|---:|---:|
| si-20 | 20 | 15 | -8.462317836906 | 5.86e-14 | 0.043357 |
| si-30 | 30 | 15 | -8.462329006518 | 3.91e-14 | 0.043356 |
| si-40 | 40 | 15 | -8.462336822427 | 1.07e-14 | 0.043357 |
| mgo-40 | 40 | 18 | -76.050880851711 | 1.60e-13 | 0.234595 |
| mgo-50 | 50 | 19 | -76.050969240430 | 2.84e-14 | 0.234593 |
| mgo-60 | 60 | 19 | -76.050977170773 | 1.81e-13 | 0.234592 |

Esses cutoffs amostrados não estabelecem uma energia ou um gap convergidos para o material. A inicialização por superposição atômica continua indisponível; veja o [registro de escopo e verificação](tests/reference/materials/verification.json).

### Os estados eletrônicos mais baixos são realmente encontrados?

A diagonalização densa independente de matriz completa no hamiltoniano fixo final verifica 6 casos de Si/MgO nos pontos k amostrados armazenados. Erro máximo dos estados ocupados: 3.60e-14 Ha; erro máximo dos estados de reserva: 2.84e-11 Ha. Isso verifica o autossolver, não a concordância com outro código DFT. [`tests/reference/spectral/summary.json`](tests/reference/spectral/summary.json).

Uma célula sintética oblíqua (skew) expõe um falso sucesso após 6 iterações: erro dos estados ocupados de 1.514952 Ha e excesso da soma de bandas com H fixo de 27.958044 Ha. A auditoria final opcional o detecta; a execução corrigida esgota 100 iterações em vez de declarar convergência. O excesso da soma de bandas não é uma energia total SCF corrigida. A auditoria vem `off` por padrão; buscas com operadores grandes não são uma prova universal de completude. [`tests/reference/spectral/final/summary.json`](tests/reference/spectral/final/summary.json); [`tests/reference/spectral/final/verification.json`](tests/reference/spectral/final/verification.json).

### Perfil de convergência padrão: trabalho versus estrito

Limiar padrão: 5e-09 Ha. Desde 2026-11-16 o caminho padrão com uma verificação de ponto fixo após a convergência é o padrão (ADR 0043); as linhas abaixo são a medição histórica P17A, com o driver legado, do perfil padrão não verificado. **Os resultados padrão não são certificados.** A tabela compara o BAANDI com sua própria execução estrita, não com o QE. As diferenças de energia são por célula; indisponível significa que não há par bem-sucedido. As execuções que falharam mantêm suas contagens de trabalho. [`tests/reference/perf/p17a/final-report.json`](tests/reference/perf/p17a/final-report.json).

| Caso | Estado estrito / padrão | Iterações SCF estrito / padrão | Passos de Davidson estrito / padrão | E padrão - E estrito (Ha) |
|---|---|---:|---:|---:|
| si8 | ok / ok | 15 / 14 | 345 / 69 | +1.00e-09 |
| k444s | ok / ok | 10 / 9 | 1827 / 866 | +1.33e-10 |
| si-20 | ok / ok | 15 / 11 | 2865 / 1042 | +2.59e-10 |
| mgo-40 | ok / ok | 18 / 13 | 1306 / 609 | +1.50e-10 |
| syn20-skew | ok / falhou | 6 / 100 | 15 / 212 | indisponível |
| syn4-elongated | ok / ok | 9 / 9 | 31 / 28 | +9.03e-10 |
| syn4-slab | falhou / falhou | 100 / 13 | 539 / 57 | indisponível |
| syn16-gamma | ok / ok | 10 / 7 | 69 / 24 | +3.66e-10 |
| syn16-k211 | falhou / falhou | 100 / 100 | 622 / 442 | indisponível |

O sucesso estrito sozinho não prova completude espectral (veja o resultado da célula oblíqua acima). A calibração do limiar usa erros estimados do QE repassados, não medições de precisão igual reproduzidas de forma independente. Tempos no Mac são observações, não uma afirmação de aceleração no servidor. [`tests/reference/perf/p17a/default-freeze.json`](tests/reference/perf/p17a/default-freeze.json).

### Ocupações de Fermi-Dirac a temperatura finita

Referência: fórmulas analíticas independentes de ocupação/entropia, diferenças finitas da energia livre e o limite de baixa temperatura com ocupação fixa do mesmo motor; sem comparação com o QE. [`tests/reference/occupations/summary.json`](tests/reference/occupations/summary.json); [`tests/reference/occupations/verification.json`](tests/reference/occupations/verification.json).

SCF sintético: E = -0.461893304214 Ha, F = -0.475756247825 Ha, S/kB = 1.386294361120, em 11 iterações. O erro da derivada da entropia cai de 5.67e-06 para 3.46e-07 (adimensional) à medida que o passo de temperatura-energia diminui de 0.004 para 0.001 Ha. O refinamento de bandas vazias muda F no máximo em 1.55e-14 Ha. Em kB T = 0.001 Ha, a energia difere da de ocupações fixas em 4.44e-16 Ha.

Teste de fumaça com Al de arquivo externo: kB T = 0.01 Ha, cutoff 20 Ha, 20 bandas, malha 2x2x2, E = -2.308957374807 Ha em 8 iterações. Isso não é precisão validada para materiais metálicos. A convergência das bandas vazias deve ser verificada em cada cálculo; a persistência de checkpoint a temperatura finita não está disponível no escopo legado histórico v1; a evidência de continuação eletrônica do v2 de referência é relatada separadamente abaixo.

### Simetria cristalina: menos pontos k para o mesmo cálculo

A malha deslocada de Si passa de 32 representantes por inversão temporal para 10 com simetria cristalina. Tempo de parede mediano no Mac (3 amostras cada): de 3.328 para 1.106 s; é uma observação, não um benchmark de servidor nem uma comparação com o QE. [`tests/reference/symmetry/mac-k444s.json`](tests/reference/symmetry/mac-k444s.json).

Malha completa versus malha reduzida no mesmo motor (não um código DFT independente): 7 casos de Si, MgO e sintéticos têm diferença máxima de energia de 5.68e-14 Ha e distância de densidade de 1.58e-12 Bohr^-3/2. Diferenças com spin fixo: 5.55e-17 Ha, 5.36e-17 Bohr^-3/2 e 4.44e-16 mu_B. Diferenças a temperatura finita: E 1.11e-15 Ha, F 1.11e-15 Ha, densidade 7.88e-16 Bohr^-3/2. [`tests/reference/symmetry/evidence.json`](tests/reference/symmetry/evidence.json).

Somente as operações que preservam o modelo, a malha k e a grade FFT são mantidas; trocas de spin magnéticas e operações antiunitárias magnéticas estão desativadas. Veja o [escopo de simetria](docs/validation/symmetry.md); comparação com o QE pendente.

### Forças atômicas: verificadas contra variações de energia

Diferenças finitas centrais por deslocamento verificam termos individuais e combinações convergidas. Passos de deslocamento armazenados: 0.01, 0.005, 0.0025 Bohr. [`tests/reference/forces/manifest.json`](tests/reference/forces/manifest.json).

| Verificação de força | Diferença máxima (Ha/Bohr) | Referência |
|---|---:|---|
| Ewald | 8.06e-08 | Diferenças finitas de energia |
| Local congelado | 8.16e-09 | Diferenças finitas de energia |
| Não local congelado | 5.36e-07 | Diferenças finitas de energia |
| Local + não local convergido | 3.05e-08 | Diferenças finitas da energia total |
| Combinação com NLCC | 5.77e-08 | Diferenças finitas da energia total |
| Combinação PBE + NLCC | 5.73e-08 | Diferenças finitas da energia total |
| Temperatura finita | 2.70e-08 | Diferenças finitas da energia livre |
| Local + Ewald independente | 5.44e-08 | Segunda reimplementação escalar da energia, diferenças finitas |
| Redução de spin com momento zero | 9.92e-16 | Motor não polarizado |

Componente máxima resolvida da força líquida no MgO: 3.40e-09 Ha/Bohr (limite 1e-08). Resultados com arquivos reais do mesmo manifesto:

| Material | Força vs diferença finita (Ha/Bohr) | Incerteza numérica somada (Ha/Bohr) |
|---|---:|---:|
| Si | 5.43e-09 | 5.55e-07 |
| MgO | 2.81e-08 | 3.11e-05 |

A incerteza cobre as verificações de SCF, cutoff e grade FFT; não é o erro da derivada. Ambas as somas ficam abaixo de um terço do limite de força real de 1e-04 Ha/Bohr. Esses resultados não estabelecem a transferibilidade dos pseudopotenciais. As execuções armazenadas usaram estados estritos certificados; desde o ADR 0043 as forças também vêm de um estado padrão com verificação de ponto fixo aprovada (o caminho padrão), sempre com derivadas NC completas. Estes casos não verificam forças com U ativo. Forças com spin e a temperatura finita existem no motor/CLI; o adaptador ASE continua apenas Gamma/não polarizado. [Escopo das forças](docs/validation/forces.md); comparação com o QE pendente.

Observações de custo no Mac (uma amostra por caso, sem aceitação de desempenho): [`tests/reference/forces/cost.json`](tests/reference/forces/cost.json).

| Caso | SCF (s) | Passo de forças (s) | Forças / (SCF + forças) |
|---|---:|---:|---:|
| si8 | 2.554 | 1.008 | 28.30% |
| k444s | 2.439 | 0.298 | 10.88% |

### Relaxação iônica: mover átomos com a célula fixa

BFGS/FIRE estão disponíveis com restrições cartesianas. Contra uma varredura escalar independente da energia, pontos de partida sintéticos comprimidos/esticados chegam ao mínimo periódico dentro de 6.04e-10 Bohr. É um modelo periódico, não uma molécula isolada nem uma prova de mínimo global. A energia SCF a quente versus nova difere no máximo em 5.55e-16 Ha. O BFGS do ASE versus o BFGS da CLI difere em 3.62e-07 Bohr e 7.77e-16 Ha; o ASE é um otimizador independente que usa as forças do BAANDI, não outro código DFT. [`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json).

O Si apenas em Gamma volta à ligação ideal do diamante: coordenadas fracionárias finais do átomo (0.249999999984, 0.249999999987, 0.249999999983), após 5 passos, força livre máxima de 5.57e-11 Ha/Bohr. O reinício com o driver legado histórico após uma fronteira aceita produz arquivos de saída completos idênticos byte a byte no fixture de 4 passos. [`tests/reference/relaxation/logs/cli-all.log`](tests/reference/relaxation/logs/cli-all.log); [`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json).

Ressalva sobre o MgO: o modelo apenas em Gamma relaxa para longe do sal-gema ideal. Uma varredura escalar de energia com SCF novo encontra curvatura negativa de -0.08178 Ha/Bohr^2 na posição ideal; isso não é qualificação estrutural de bulk. [`tests/reference/relaxation/mgo-curvature.json`](tests/reference/relaxation/mgo-curvature.json). A relaxação com spin polarizado ou a temperatura finita na CLI não é suportada; apenas ocupações fixas não polarizadas (execuções armazenadas estritas; as execuções padrão verificam cada passo no caminho padrão, ADR 0043). [Escopo da relaxação](docs/validation/relaxation.md); comparação com o QE pendente.

![Histórico de forças da relaxação de Si](docs/img/relaxation-forces.svg)

### Tensões: verificadas contra deformações da célula

A tensão com sinal positivo para tração diferencia a energia (a energia livre a temperatura finita) com átomos fracionários fixos e um conjunto congelado de índices de ondas planas. Isso verifica uma derivada em base finita, não a convergência em cutoff. Passos de deformação: 0.002, 0.001, 0.0005. [`tests/reference/stress/validation.json`](tests/reference/stress/validation.json).

Termos isolados contra diferenças finitas da energia de deformação (máximo no menor passo armazenado): [`tests/reference/stress/physics-terms.log`](tests/reference/stress/physics-terms.log).

| Termo | Diferença (Ha/Bohr^3) |
|---|---:|
| Cinético | 4.37e-10 |
| Ewald (incluindo o fundo) | 5.32e-11 |
| Não local | 2.34e-08 |
| Local | 2.45e-10 |
| Hartree | 1.20e-11 |
| Caroço NLCC | 5.78e-10 |
| Métrica XC (LDA/PBE/spin) | 3.33e-10 |

Em 10 casos sintéticos de tensão total (oblíqua/slab, local/não local, NLCC, PBE, spin e temperatura finita), o erro máximo final de deformação é 1.30e-09 Ha/Bohr^3; a norma antissimétrica bruta máxima é 8.57e-20 Ha/Bohr^3. O oráculo numérico de deformação independente do ASE 3.26.0 difere em 3.67e-10 eV/Angstrom^3, usando energias do BAANDI. [`tests/reference/stress/validation.json`](tests/reference/stress/validation.json).

Os resultados com arquivos reais continuam **inconclusivos** como tensões convergidas de materiais; erros de deformação pequenos não eliminam a incerteza de cutoff/k/grade. Mesmo arquivo de evidência:

| Caso | Erro de deformação (Ha/Bohr^3) | Incerteza numérica (Ha/Bohr^3) | Estado |
|---|---:|---:|---|
| Si-a10.2612 | 1.06e-09 | 1.14e-03 | inconclusivo |
| Si-a10.6 | 7.45e-10 | 9.24e-04 | inconclusivo |
| MgO-a7.96 | 5.93e-09 | 2.22e-03 | inconclusivo |

A estimativa isotrópica separada de Pulay mede a sensibilidade ao cutoff; sua dispersão em dois passos não é um limite de erro, não estabelece convergência anisotrópica e não é somada silenciosamente ao tensor analítico. As execuções armazenadas usaram estados estritos certificados; desde o ADR 0043 a tensão também vem de um estado padrão com verificação de ponto fixo aprovada (o caminho padrão; as entradas de tensão usam por padrão 5e-11 Ha, provisório). [Escopo das tensões](docs/validation/stress.md); comparação com o QE pendente.

Observações de custo no Mac, um par ligado/desligado por caso. O tempo analítico inclui a verificação de precondição baseada em forças; as varreduras de Pulay são extras. [`tests/reference/stress/cost.json`](tests/reference/stress/cost.json).

| Caso | SCF (s) | Tensão analítica (s) | Passo / (SCF + passo) | Varreduras de Pulay (s) | SCFs extras |
|---|---:|---:|---:|---:|---:|
| si8 | 2.553 | 3.585 | 58.41% | 8.745 | 3 |
| k444s | 2.460 | 1.982 | 44.61% | 8.533 | 3 |

### Relaxação de célula

Procedência do driver: os resultados sintéticos e isotrópicos de Si/MgO com reconstrução e polimento armazenados abaixo usam o driver legado histórico; não são novas medições do driver de referência.

As verificações sintéticas comparam a constante de rede relaxada com uma varredura fina independente da energia versus a constante de rede e um ajuste de parábola (entalpia à pressão aplicada). Diferença relativa máxima: 9.24e-07. Retorno de tetragonal a cúbico: diferença relativa entre eixos de 1.46e-07. O gradiente combinado força/tensão é verificado contra uma diferença finita direcional da entalpia SCF (conjugação): erro relativo de 5.85e-10. Reinício: arquivos de saída do mesmo build idênticos byte a byte; continuação do otimizador de célula, não continuação eletrônica exata. [`tests/reference/relaxation/cell/validation.json`](tests/reference/relaxation/cell/validation.json).

As execuções com materiais reais usam Si e MgO PBE do PseudoDojo. As execuções com base congelada a seguir mantêm os índices de ondas planas selecionados em cada início; a pressão final é avaliada novamente com uma base reconstruída no cutoff nominal. As constantes de rede são comprimentos cúbicos convencionais. [`tests/reference/relaxation/cell/real-followup/real-validation.json`](tests/reference/relaxation/cell/real-followup/real-validation.json).

| Material | Cutoff (Ha) | Malha deslocada | Início (Bohr) | Rede relaxada (Bohr) | Pressão final reconstruída (Ha/Bohr^3) |
|---|---:|---|---:|---:|---:|
| Si | 30 | 4x4x4 | 10.054800 | 10.33446059930 | 3.715e-08 |
| Si | 30 | 4x4x4 | 10.465200 | 10.33451495242 | -1.028e-08 |
| Si | 40 | 4x4x4 | 10.054800 | 10.33435486116 | -1.130e-08 |
| Si | 40 | 4x4x4 | 10.465200 | 10.33435263854 | -9.360e-09 |
| MgO | 50 | 3x3x3 | 7.791000 | 8.03684243825 | 1.758e-07 |
| MgO | 50 | 3x3x3 | 8.109000 | 8.03699649487 | -1.158e-07 |
| MgO | 60 | 3x3x3 | 7.791000 | 8.03704564414 | -2.224e-07 |
| MgO | 60 | 3x3x3 | 8.109000 | 8.03691490880 | 2.479e-08 |

Dependência em cutoff desses mínimos com base congelada (cutoff maior menos menor):

| Material | Rede inicial / nominal | Variação da rede (Bohr) |
|---|---:|---:|
| Si | 0.98 | -1.057e-04 |
| Si | 1.02 | -1.623e-04 |
| MgO | 0.98 | 2.032e-04 |
| MgO | 1.02 | -8.159e-05 |

Células iniciais diferentes selecionam conjuntos congelados de ondas planas e grades FFT diferentes. Sob deformação da célula elas fixam cutoffs efetivos diferentes e, portanto, minimizam energias de base finita diferentes. As comparações de início do MgO apenas com base congelada falharam nas tolerâncias de rede estimadas originais nos dois cutoffs; pequenos resíduos do otimizador, sozinhos, não resolvem isso. O acompanhamento reconstrói a base periodicamente e depois inicia ciclos de polimento com base nova a partir da geometria aceita. Ele mantém as tolerâncias originais e o padrão apenas com base congelada. N abaixo é o intervalo de reconstrução solicitado, em movimentos iônicos. [`tests/reference/relaxation/cell/rebuild-followup/validation.json`](tests/reference/relaxation/cell/rebuild-followup/validation.json).

| Material | Cutoff (Ha) | Diferença entre inícios com base congelada (Bohr, absoluta) |
|---|---:|---:|
| Si | 30 | 5.435e-05 |
| Si | 40 | 2.223e-06 |
| MgO | 50 | 1.541e-04 |
| MgO | 60 | 1.307e-04 |

| Material | Cutoff (Ha) | N | Rede inicial / nominal | Ciclos de polimento | Rede relaxada (Bohr) | Pressão final reconstruída (Ha/Bohr^3) |
|---|---:|---:|---:|---:|---:|---:|
| MgO | 50 | 3 | 0.98 | 2 | 8.03693534348 | -3.300e-11 |
| MgO | 50 | 3 | 1.02 | 2 | 8.03693533091 | -9.214e-12 |
| MgO | 50 | 5 | 0.98 | 2 | 8.03693534985 | -4.507e-11 |
| MgO | 50 | 5 | 1.02 | 2 | 8.03693535277 | -5.059e-11 |
| Si | 30 | 3 | 0.98 | 2 | 10.33450308919 | 7.043e-11 |
| Si | 30 | 3 | 1.02 | 2 | 10.33450315744 | 1.087e-11 |
| Si | 30 | 5 | 0.98 | 2 | 10.33450310470 | 5.690e-11 |
| Si | 30 | 5 | 1.02 | 2 | 10.33450306434 | 9.212e-11 |

| Material | Cutoff (Ha) | N | Diferença entre inícios com reconstrução + polimento (Bohr, absoluta) |
|---|---:|---:|---:|
| MgO | 50 | 3 | 1.257e-08 |
| MgO | 50 | 5 | 2.919e-09 |
| Si | 30 | 3 | 6.825e-08 |
| Si | 30 | 5 | 4.036e-08 |

Maior módulo da pressão final reconstruída após o polimento: 9.212e-11 Ha/Bohr^3 (tolerância inalterada de 1e-07 Ha/Bohr^3). Isso verifica a relaxação isotrópica nas malhas deslocadas indicadas, não a relaxação de tensor completo com preservação total da simetria em malhas deslocadas. Não se afirma convergência em cutoff. Não há comparação com experimentos nem com outros códigos; comparação com o QE pendente. Veja [uso](docs/user/cell-relaxation.md) e [escopo de validação](docs/validation/cell-relaxation.md).

### Ultrassuaves (USPP) e PAW: forças e tensão contra o QE 7.6

O QE 7.6 e o BAANDI rodam com os mesmos arquivos UPF (GBRV USPP, PSlibrary 1.0.0 PAW; PBE), com a mesma célula, posições, cutoffs, grades FFT, número de bandas e smearing, e a mesma malha k subjacente com a simetria cristalina desligada nos dois lados: o QE avaliou a malha completa e o BAANDI usou o pareamento por inversão temporal quando aplicável. Cada material é executado com um átomo deslocado (d) e com o deslocamento mais uma deformação fixa que inclui cisalhamento (ds): 16 execuções. Os sinais de força e tensão do QE foram verificados contra diferenças finitas da própria energia do QE; a tensão do QE, positiva em compressão, é comparada com o sinal invertido. Limiares: forças 1e-04 Ha/Bohr, tensão 1e-05 Ha/Bohr^3. [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json); [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md).

| Pseudopotencial | Material | diferença máxima de força d / ds (Ha/Bohr) | idem, sem a força média do BAANDI | diferença máxima de tensão d / ds (Ha/Bohr^3) | estado |
|---|---|---|---|---|---|
| USPP (GBRV) | Si | 2.6e-07 / 1.0e-07 | 2.4e-07 / 4.9e-08 | 2.2e-09 / 1.2e-09 | aprovado |
| USPP (GBRV) | MgO | 8.3e-07 / 4.6e-07 | 2.6e-07 / 2.0e-07 | 1.1e-07 / 8.7e-08 | aprovado |
| USPP (GBRV) | GaN | 1.7e-06 / 2.4e-06 | 2.0e-07 / 1.1e-06 | 1.8e-08 / 6.2e-08 | aprovado |
| USPP (GBRV) | Fe (spin, Fermi-Dirac) | 1.9e-06 / 3.8e-06 | 1.8e-08 / 3.6e-08 | 3.1e-08 / 2.3e-08 | aprovado |
| PAW (PSL 1.0.0) | Si | 1.4e-06 / 1.9e-06 | 2.0e-07 / 1.4e-07 | 4.1e-08 / 4.0e-08 | aprovado |
| PAW (PSL 1.0.0) | MgO | 1.5e-07 / 1.3e-07 | 8.0e-08 / 8.6e-08 | 2.3e-08 / 3.2e-08 | aprovado |
| PAW (PSL 1.0.0) | GaN | 1.0e-06 / 7.8e-07 | 1.7e-07 / 2.1e-07 | 8.0e-08 / 1.3e-07 | aprovado |
| PAW (PSL 1.0.0) | Fe (spin, Fermi-Dirac) | 2.2e-05 / 2.3e-05 | 4.6e-07 / 4.5e-07 | 6.0e-08 / 4.8e-08 | aprovado |

O limiar de força se aplica à diferença bruta. As forças do QE somam zero (maior |sum F| 3e-18 Ha/Bohr), enquanto o BAANDI relata as forças analíticas brutas, cuja soma é a força líquida da grade (egg-box); a coluna sem a força média mostra que essa é a maior parte da diferença. Fe: o mesmo estado ferromagnético nos dois códigos, momentos totais dentro de 5.6e-05 mu_B. Escopo: uma célula por material, sem simetria cristalina, sem curva pressão-volume.

O ABINIT 10.8.3 (instalado no mesmo servidor) foi testado como segundo código e não pôde ser usado: ele rejeita arquivos UPF ultrassuaves e aceita apenas arquivos UPF2 de norma conservada, portanto não consegue ler os arquivos que o QE e o BAANDI usam. Não há nenhum número do ABINIT nem conjunto de dados substituto. [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit).

Energias absolutas PBE PAW não são validadas contra o QE: elas diferem de +5.7e-04 a +3.4e-03 Ha por célula. Uma explicação provável é a discretização da malha radial do termo de um centro PBE PAW do QE (DEF-BAANDI-003); essa causa não está estabelecida, e não se mostrou que nenhum dos dois códigos esteja convergido na malha. A diferença é a mesma nas duas geometrias até 2e-07 Ha e, nos casos testados, forças e tensão concordam dentro dos limiares acima. [`tests/reference/uspp-paw/def-baandi-003-2026-12-07`](tests/reference/uspp-paw/def-baandi-003-2026-12-07).

A relaxação USPP/PAW requer spin não polarizado, ocupações fixas e simetria desativada. Por padrão cada etapa começa do zero. É possível reutilizar os orbitais da etapa anterior. Excluem-se DFT+U, dispersão, solvatação, incorporação, base mista, resposta, RPA e cRPA. Apenas com arquivos NC, tensão e relaxação com malha dupla continuam indisponíveis. [`augmented_warm_start`](tests/reference/uspp-paw/relax-warm-2026-12-13/README.md) [`docs/decisions/0067-uspp-paw.md`](docs/decisions/0067-uspp-paw.md).

### Equivalência de checkpoint/reinício legado v1 (fixtures sintéticos)

Driver: caminho legado/oráculo histórico, checkpoint v1. Referência: o motor BAANDI sem interrupção no mesmo build. 162 comparações de reinício em memória e 18 comparações de reinício por arquivo binário preservam energia, densidade, orbitais, histórico científico de iterações e certificados bit a bit (tempos de parede excluídos). Os fixtures cobrem Gamma cúbico, quatro pontos k e uma célula oblíqua de duas espécies; Linear/Pulay/KerkerPulay; threads solicitadas [1, 4]. Inícios a quente com misturadores diferentes têm diferença máxima de energia de 8.22e-15 Ha (aceitação: 1e-10 Ha). A restauração de runtime/auditoria pausados e o reinício da CLI entre processos também passam. Esses são resultados do v1 legado e não evidência da restauração da auditoria v2 do runtime. São verificações de autoequivalência, não comparações com o QE nem uma promessa de reinício entre builds. Veja [formato, comandos e limites](docs/checkpoint-format.md) e a [evidência armazenada](tests/reference/checkpoint/results.json).

### SCF legado com autorrecuperação: recuperação offline de orçamento

Driver: runtime legado/oráculo histórico (P11). Fixture sintético Gamma com dois íons; a referência é uma execução BAANDI nova e certificada com orçamento de 1000 iterações no mesmo build (não o QE). As quatro execuções foram repetidas duas vezes; os resultados numéricos normalizados e todos os arrays finais de densidade/orbitais coincidem bit a bit na repetição. A recuperação por regras e por agente gravado também coincide bit a bit com a referência. Não é necessária rede nem LLM.

| Braço | Convergiu | Iterações | Energia certificada (Ha) | Erro vs referência (Ha) | Aplicadas / rejeitadas |
|---|---|---|---|---|---|
| referência | True | 30 | -4.684561184277879 | 0.0e+00 | 0 / 0 |
| linha de base | False | 1 | — | — | 0 / 0 |
| regras | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 0 |
| agente | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 1 |

A aceitação é 1e-10 Ha; a solicitação inválida beta=1.1 é rejeitada sem mudar o estado. Isso prova o reparo do orçamento inicial e o controle determinístico, não a cura de instabilidades numéricas, aceleração, valores padrão gerais de recuperação nem um estado fundamental global. Não estabelece a recuperação de orçamento no caminho de referência; o runtime de referência rejeita a extensão de orçamento. [Reproduza e inspecione a procedência](docs/demos/self-healing-scf.md#executed-p11e-demo) com `scripts/demo_self_healing.sh`.

### Checkpoint v2 de referência: evidência separada de continuação

Estado do relatório R8B armazenado: **BLOCKED** (2026-11-25T07:24:14.618837+00:00); estado da fonte: implementação não commitada; extensão de propriedade do wrapper explain do v2 pendente. Referência: trajetória BAANDI independente e sem interrupção com o mesmo fixture, build, chaves e número de ranks. Nenhuma afirmação sobre o QE; nenhuma afirmação de identidade bit a bit entre números de ranks. [`tests/reference/checkpoint/reference-v2-results.json`](tests/reference/checkpoint/reference-v2-results.json).

| Verificação de continuação | Comparações idênticas bit a bit / comparações armazenadas | Casos convergidos da matriz | Casos adicionais |
|---|---:|---:|---:|
| Memória | 32 / 32 | 27 | 5 |
| Arquivo binário | 32 / 32 | 27 | 5 |

Fixtures sintéticos Gamma, malha k deslocada e oblíquo de duas espécies; ranks [1, 3, 8], threads 1; simulador coletivo determinístico; nenhuma execução MPI física. Suplemento eletrônico: 4 casos FermiDirac, FixedSpin aprovados com 3 ranks simulados, orçamento de 2 mapas. Apenas esgotamento em dois mapas. O fixture FD de um elétron herdado, mais longo, rejeita densidade XC mista negativa antes de qualquer checkpoint; sem mudanças de tolerância/padrão. Identidade de reinício entre processos: True; verificação explain aprovada: False. O gate do workspace armazenado tem 1 falha: o explain entre processos do checkpoint_v2 invoca o decodificador legado em inspect.rs após a bem-sucedida decodificação v2 da evidência.

O `restart` de referência grava um contêiner ResultExport e um companheiro de roteamento, não arquivos de resultado normais nem outra continuação exata. O v2 não restaura o estado de auditoria do runtime; checkpoint após mutação de política não é suportado. Importações v2 a quente, continuação com escada grossa/semente externa e captura exata terminal continuam indisponíveis. Essas verificações não estabelecem transporte MPI físico, identidade bit a bit entre ranks nem compatibilidade entre builds. Veja [formato e limites atuais](docs/checkpoint-format.md).

### Runtime de referência: evidência de observação e controle

Referência: driver de referência simples do mesmo build; fixtures sintéticos, sem referência do QE. Escopo de ranks: os testes do motor usam ranks simulados 1/3; os testes da CLI em subprocesso usam um rank. 16 / 16 registros de observação preservam a identidade, incluindo pausa/retomada e verificação desativada/ativada; as contagens incluem registros por rank. O relatório também registra 8 registros de repetição de política e 4 registros de cancelamento. [`tests/reference/runtime/generated/reference-results.json`](tests/reference/runtime/generated/reference-results.json).

Comparações com a linha de base armazenada (driver de referência, não o QE):

| Caso | Iterações | Diferença de energia (Ha) | Densidade |
|---|---:|---:|---|
| gamma | 7 | 0.00e+00 | idêntica |
| k222s | 7 | 0.00e+00 | idêntica |
| k222 | 7 | 0.00e+00 | idêntica |

Linha de base: `docs/performance/baseline-reference.json`, 3 repetições, 1 thread. Os registros de política complexa mantêm rejeições numéricas coincidentes, além de resultados de identidade convergidos. Estado do endpoint de agente da CLI: indisponível (Operation not permitted (os error 1)); os testes com par de sockets são separados. A recuperação por extensão de orçamento no caminho de referência não é suportada; os registros de autorrecuperação armazenados rejeitam a política de orçamento legada e não fazem afirmação de recuperação. Nenhum tempo de MPI nativo nem cura de instabilidade numérica é estabelecido. Esta evidência de runtime não estabelece a restauração v2 da auditoria de runtime. Veja o [contrato de runtime](docs/design/reference-scf.md#runtime-control).

### Estruturas do Materials Project contra o Quantum ESPRESSO 7.6

Campanha: MPQE gen66 (estruturas do Materials Project vs Quantum ESPRESSO 7.6); commit do BAANDI `fb419f49`, 2026-11-27. Referência: Quantum ESPRESSO 7.6 executado no dev08, QE com MPI 8 ranks; pseudopotenciais PseudoDojo de norma conservada, PBE; uma estrutura por entrada do Materials Project (MPQE 01-30, 09 omitida). O BAANDI rodou com verificação, forças e tensões ativadas; execuções únicas. Procedência: repassado de dev08 /data/sig-dft/mpqe/RESULT-gen66.md; o dev08 não estava acessível a partir do Mac quando este arquivo foi escrito. Evidência [`tests/reference/mpqe/gen66-summary.json`](tests/reference/mpqe/gen66-summary.json).

29 entradas, 40 linhas comparadas, 40 verificadas, 0 sinalizadas, 0 falhas.

| Maior diferença absoluta entre todas as linhas | Valor | Entrada |
|---|---:|---|
| Energia livre por átomo (Ha) | 7.2e-06 | Au |
| Componente de força (Ha/Bohr) | 5.5e-05 | Na4IrO4 |
| Componente de tensão (Ha/Bohr^3) | 2.8e-07 | |
| Energia de Fermi (eV) | 5.0e-05 | |
| Gap de banda (eV) | 5.5e-05 | |

![Razão do tempo de parede por entrada](docs/img/mpqe-wall-ratio.svg)

Os tempos de parede são informativos e comparam apenas entradas com conjuntos k iguais (26 de 29; 13 Ti2MnIr, 23 NaCl, 26 LiAlGe excluídas porque o QE detecta um grupo de simetria menor com sua própria tolerância, então os conjuntos k diferem). Totais: BAANDI 2335.2 s contra QE 2004.8 s (x1.165). Divisão do BAANDI: verificação 179.1 s (o QE não tem), apenas SCF cerca de 1995.7 s contra electrons do QE 1875.4 s, forças 48.1 s mais tensões 98.5 s contra forças mais tensões do QE 74.6 s. As razões por entrada vão de 0.82 a 1.95; o BAANDI é mais rápido para Si, B, Na4IrO4. As entradas 02, 16, 17, 20, 21, 22, 27, 29 usaram tolerância de simetria 1e-7 para reproduzir o conjunto k do QE. Limites: execuções únicas, execuções completas do BAANDI incluindo a verificação contra a disposição padrão do QE, não a melhor configuração do QE; a meta de velocidade é julgada separadamente em execuções com verificação desativada contra a melhor disposição do QE. As estruturas e os pseudopotenciais são um conjunto de entradas do Materials Project, não uma garantia geral de precisão.

<a id="rpa-building-blocks-many-bands-dielectric-constant-correlation-energy"></a>
### Blocos de RPA: muitas bandas, constante dielétrica, energia de correlação

Etapas R1 a R3 do [plano de RPA/cRPA](docs/roadmap/rpa-crpa-plan.md), cada uma contra uma execução real de um código independente no dev08 em condições idênticas (célula, arquivo de pseudopotencial, cutoff, grade FFT, malha k, bandas). As malhas e os cutoffs são configurações de comparação com oráculos, não valores convergidos para materiais. Protocolos: [R1](tests/reference/response/r1/README.md), [R2](tests/reference/response/r2/README.md), [R3](tests/reference/response/r3/README.md).

**R1, autovalores NSCF com muitas bandas contra o Quantum ESPRESSO (PWSCF v.7.6)** (`pw.x` nscf, cg, `nbnd` = N_b + 8, as primeiras N_b comparadas; um deslocamento constante removido no VBM do primeiro k). Gate 2e-5 Ha. [`tests/reference/response/r1/dev08-2026-11-27/summary.json`](tests/reference/response/r1/dev08-2026-11-27/summary.json).

| Caso | pontos k | Bandas | Diferença alinhada máxima (Ha) | Deslocamento (Ha) | Números de ondas planas | Estado |
|---|---:|---:|---:|---:|---|---|
| si2-444 | 64 | 400 | 2.32e-06 | -2.07e-06 | iguais em todo k | aprovado |
| si2-888 | 512 | 400 | 2.32e-06 | -2.07e-06 | iguais em todo k | aprovado |
| lif-222 | 8 | 40 | 8.05e-06 | +6.33e-06 | iguais em todo k | aprovado |
| aln-222 | 8 | 80 | 7.84e-06 | +7.25e-06 | iguais em todo k | aprovado |
| si2-skewed-222 | 8 | 60 | 2.34e-06 | +8.38e-08 | iguais em todo k | aprovado |

**R2, constante dielétrica estática eps_inf (omega = 0, q -> 0, RPA) contra o Yambo 5.3.0 e o ABINIT 10.8.3**. O Yambo e o ABINIT descartam o termo de velocidade não local em k+G = 0 em Gamma (o Yambo, a onda plana k+G = 0 inteira de [V_NL, r]; o ABINIT, seu gradiente l = 1); o BAANDI o mantém, porque ele faz parte do dH/dk exato (prova por diferenças finitas em k = 0, R2-GAMMA-VEL), então a comparação equiparada usa a chave de velocidade de diagnóstico do BAANDI `no-g0-all` para o Yambo e `no-g0` para o ABINIT, e os valores padrão `full` são listados como o resultado do BAANDI. Gate 0.5 % relativo, com e sem campos locais (LF), em toda componente diagonal. [`tests/reference/response/r2/dev08-2026-11-28/summary.json`](tests/reference/response/r2/dev08-2026-11-28/summary.json); primeira execução com `full` contra o Yambo: [`tests/reference/response/r2/dev08-2026-11-27/summary.json`](tests/reference/response/r2/dev08-2026-11-27/summary.json).

| Caso | N_G | Bandas | eps_inf padrão do BAANDI com LF / sem LF | `full` vs Yambo (rel. máx.) | `no-g0-all` vs Yambo (rel. máx.) | `no-g0` vs ABINIT (rel. máx.) | Gate equiparado |
|---|---:|---:|---|---:|---:|---:|---|
| si2-444 | 65 | 100 | 22.6813 / 24.8945 | 1.1e-05 | 8.0e-06 | não executado | aprovado |
| c2-444 | 27 | 100 | 7.1525 / 7.4393 | 4.3e-05 | 6.9e-06 | não executado | aprovado |
| lif-444 | 27 | 60 | 1.9988 / 2.0893 | 3.2e-03 | 1.9e-05 | 5.0e-05 | aprovado |
| aln-444 | 67 | 120 | 4.5744 / 4.5431 ; 4.9347 / 4.9010 | 5.2e-03 | 1.3e-05 | 1.4e-05 | aprovado |
| si2-888 | 65 | 100 | 13.4268 / 14.8668 | 1.8e-05 | não executado | não executado | aprovado (apenas `full`) |

AlN: com LF xx = yy / zz ; sem LF xx = yy / zz. O ABINIT não consegue ler Si.pz-vbc.UPF e foi executado apenas em LiF e AlN (seu eps impresso ao longo de um q pequeno, 4 a 5 dígitos; o tensor do BAANDI projetado nessa direção). As diferenças de `full` (LiF 3.2e-03, AlN 5.2e-03) vêm do tratamento de Gamma dos oráculos nessas malhas grossas (peso de Gamma 1/64, 1/48), não de um erro do BAANDI; nada foi ajustado em direção aos oráculos. Apenas BAANDI: MPI com ranks 2/4/8 contra 1 difere no máximo em 6.2e-14 relativo, Chebyshev contra bandas densas em 7.0e-10.

**R3, energia de correlação RPA (ACFDT) contra o ABINIT 10.8.3** (`gwrpacorr`, nfreqim 32; BAANDI `[rpa] response_sphere = "G"`, uma esfera |G| para todo q com v = 4 pi/|q+G|^2, cada q da malha em sua imagem na primeira zona, a convenção do ABINIT). O termo q = 0 é relatado separadamente: os dois códigos tratam a singularidade de Coulomb de forma diferente (BAANDI: cabeça e asas k.p com média sobre as direções; ABINIT: função auxiliar, `gw_icutcoul` 6; suas outras opções 3/7/16 mudam o termo q = 0 do Si no máximo em 0.5 %). Gate: soma em q finito dentro de 1 meV/átomo em cada cutoff equiparado. O Si usa aqui arquivos do PseudoDojo (o ABINIT não consegue ler Si.pz-vbc). [`tests/reference/response/r3/dev08-2026-11-28/summary.json`](tests/reference/response/r3/dev08-2026-11-28/summary.json).

| Caso | E_cut^chi (Ha) | Bandas | E_c do BAANDI (Ha/célula) | E_c do ABINIT (Ha/célula) | Dif. da soma em q finito (meV/átomo) | Maior dif. em um único q (meV/átomo) | Dif. termo q = 0 com peso 1/N_q (meV/átomo) | Gate em q finito |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| si2-dojo-444 | 6 | 181 | -0.437579 | -0.429884 | -0.004 | 0.003 | -104.69 | aprovado |
| si2-dojo-444 | 8 | 283 | -0.445863 | -0.438168 | -0.006 | 0.003 | -104.69 | aprovado |
| si2-dojo-444 | 10 | 411 | -0.450043 | -0.442348 | -0.010 | 0.003 | -104.69 | aprovado |
| si2-dojo-444 | 12 | 537 | -0.452143 | -0.444447 | -0.014 | 0.004 | -104.69 | aprovado |
| lif-444 | 4 | 51 | -0.224771 | -0.224094 | -0.065 | 0.021 | -9.15 | aprovado |
| lif-444 | 5 | 59 | -0.251487 | -0.250803 | -0.062 | 0.025 | -9.25 | aprovado |
| lif-444 | 6 | 65 | -0.265058 | -0.264370 | -0.063 | 0.023 | -9.30 | aprovado |
| lif-444 | 8 | 113 | -0.340970 | -0.340265 | -0.063 | 0.021 | -9.53 | aprovado |
| c2-444 | 4 | 27 | -0.354100 | -0.349503 | +0.273 | 0.112 | -62.82 | aprovado |
| c2-444 | 5 | 51 | -0.430747 | -0.426086 | -0.005 | 0.011 | -63.42 | aprovado |
| c2-444 | 6 | 59 | -0.448918 | -0.444247 | +0.037 | 0.055 | -63.59 | aprovado |
| c2-444 | 8 | 65 | -0.456849 | -0.452174 | +0.010 | 0.004 | -63.61 | aprovado |

Portanto, o E_c total difere apenas pelo termo q = 0 isoladamente. É uma convenção que desaparece com a malha: Si (PseudoDojo, 6 Ha, SCF em 4x4x4 nos dois códigos) em malhas q mais finas:

| Malha q | N_q | E_c do BAANDI (Ha/célula) | E_c do ABINIT (Ha/célula) | Diferença (meV/átomo) | Diferença x N_q (Ha/célula) |
|---|---:|---:|---:|---:|---:|
| 4x4x4 | 64 | -0.437579 | -0.429884 | -104.7 | -0.492 |
| 6x6x6 | 216 | -0.436348 | -0.434740 | -21.9 | -0.347 |
| 8x8x8 | 512 | -0.436708 | -0.436060 | -8.8 | -0.332 |

![Convergência do termo q=0 do RPA](docs/img/rpa-q0-convergence.svg)

A diferença x N_q tende a cerca de -0.33 Ha/célula, então a diferença restante cai como 1/N_q: uma convenção pura de q = 0 (os termos q = 0 do ABINIT em 6x6x6 e 8x8x8 são inferidos como o total menos a parte em q finito do BAANDI). A grade de frequências do ABINIT (nfreqim 16/32/64) muda seu E_c em menos de 0.001 meV/átomo (Si, 6 Ha). Apenas BAANDI: MPI com ranks 2/4/8 contra 1 dá E_c dentro de 1.0e-13 Ha (gate 1e-09 Ha; Si.pz-vbc, 4 Ha, 4x4x4). Ainda não verificado: valores com cutoff extrapolado, moléculas e casos com spin (itens posteriores do R3). Convenções: [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md), [ADR 0054](docs/decisions/0054-response-chi0-conventions.md), [ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md).

### Embedding eletrostático QM/MM e DFT-CES(2) (Track C, ADR 0064)

Driver: de referência (build de produção release mpi+mkl) (PR #39 incorporado, commit `eed057fd`, mais oráculos independentes de física/cube/átomo de ligação no PR #46). Benchmark com pseudopotencial real: `H2O` em uma caixa cúbica de 12 Bohr, PBE (PseudoDojo NC-SR v0.4 PBE padrão (O.upf, H.upf; externos, não commitados)), 80 Ry, grade FFT 72x72x72, Gamma, `standard_threshold_ha = 1e-11`, MPI `np=1` e `np=4`, passo de diferenças finitas centrais `dh = 2e-03` Bohr.

![Erros de validação de QM/MM e DFT-CES(2)](docs/img/qmmm-validation.svg)

| Suíte / verificação | Resultado medido | Gate de aceitação | Estado |
|---|---|---|---|
| Suíte A: `H2O` PBE puro fora do caminho vs `main` (`|dE|` / `max|dF|`) | 0.0e+00 Ha / 0.0e+00 Ha/Bohr; chaves extras `False` | `< 1e-12` / `False` | aprovado |
| Suíte B: energia de embedding QM/MM de água estilo TIP3P (`el_mm` / `ion_mm` / `total`) | +0.135185 / -0.147509 / -0.012325 Ha | finito, balanço aditivo | aprovado |
| Suíte B: QM/MM MPI `np=1` vs `np=4` (`|dE|` / `max|dF_qm|` / `max|dF_mm|`) | 6.18e-13 Ha / 1.30e-13 / 3.25e-15 Ha/Bohr | `< 1e-11` | aprovado |
| Suíte B: forças por DF centrais QM/MM (QM `O_x` / MM suavizada `O_x` / MM pontual `H1_x`) | 7.04e-07 / 7.22e-09 / 5.72e-09 Ha/Bohr | `< 1e-6` Ha/Bohr | aprovado |
| Suíte B: conservação global de momento `|sum F_qm + sum F_mm|` | 3.60e-05 Ha/Bohr (egg-box de `main` PBE puro 3.36e-05; cancelamento >99.97% do acoplamento de 0.1377 Ha/Bohr) | coincide com a linha de base egg-box | aprovado |
| Suíte C: grade 3D DFT-CES(2) (`rho_mm.cube` + `v_pauli.cube`), deslocamento Pauli / total | `pauli_ha` = +0.004488 Ha (> 0) / total = -0.008383 Ha | `pauli_ha > 0` | aprovado |
| Suíte C: DFT-CES(2) MPI `np=1` vs `np=4` (`|dE|` / `max|dF_qm|` / `max|dPhi_cube|`) | 6.64e-13 Ha / 2.12e-13 Ha/Bohr / 3.18e-13 | `< 1e-11` / `< 1e-10` | aprovado |
| Suíte C: força QM `O_x` por DF centrais do DFT-CES(2) e média de `electrostatic_potential.cube` | 6.33e-07 Ha/Bohr; `|mean(phi_QM)|` = 2.42e-15 Ha/e | `< 1e-6` / `< 1e-11` | aprovado |
| L1–L3 e oráculos independentes (Lean 4 / unitários / SCF / CLI / Python / PR #46) | 21 teoremas em Lean 4 (80 axiomas no total), 8 unitários, 6 SCF, 4 CLI, 8 Python (+1 ASE opcional), 3 suítes de oráculos (`SubtractiveQMMM |sum F|` = 2.22e-16) | todos aprovados, 0 `sorry` | aprovado |

Escopo e limites: verificação numérica interna (diferenças finitas centrais, paridade entre ranks MPI, provas algébricas em Lean 4 e oráculos independentes de física/cube/átomo de ligação). Ainda sem comparação de energia contra outro código de QM/MM ou DFT-CES nem contra experimentos. Rejeitado nos caminhos de solvatação, grande canônico, symmetry!=off, tensão e oráculo estrito. Veja a [evidência armazenada](tests/reference/embedding/validation.json) e o [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md).

Outros resultados verificados: o PBE (xcx) concorda com as formas fechadas publicadas até 2e-16 Ha e o caminho LDA permanece inalterado bit a bit; o motor de pontos k em Gamma reproduz bit a bit a densidade anterior; a conversão de unidades via `uom` e as expressões aritméticas na entrada deixam a densidade do Si real idêntica bit a bit; os gates rápidos (`scripts/check.sh`) e os testes de regressão em Python passam. Os resultados são acrescentados aqui após cada implementação verificada.

<!-- translated-validation:end -->

## Filosofia de arquitetura

- **Física antes de desempenho.** A correção numérica e a consistência física são estabelecidas antes da otimização; toda otimização é medida e registrada.
- **Convenções científicas explícitas.** Unidades, sinais, sistemas de coordenadas, condições de contorno e hipóteses numéricas são documentados.
- **Modularidade sem abstração desnecessária.** Os componentes continuam testáveis e substituíveis de forma independente.
- **Interoperabilidade sem dependência.** Software externo, incluindo agentes de IA, se conecta por interfaces bem definidas fora do núcleo DFT.
- **Observável e controlável, mas nunca em silêncio.** Tudo o que altera um cálculo em execução é tipado, validado, aplicado em um ponto seguro e registrado.
- **Reprodutibilidade por projeto.** Os cálculos preservam os metadados necessários para entendê-los e reproduzi-los.
- **Nenhuma hipótese física silenciosa.** Estados eletrônicos distintos, aproximações e limites de convergência são tornados visíveis.
- **De uso geral, não um código de silício.** Valores padrão e algoritmos são aceitos com base em evidências de sistemas variados, não de um único benchmark.
- **Formatos abertos primeiro.** Os resultados são gravados em formatos padrão, amplamente legíveis, e nas convenções de códigos estabelecidos quando elas existem.

## Implementação

O BAANDI é escrito em **Rust**. O desenvolvimento e a validação rodam em Apple Silicon, e a validação contra o Quantum ESPRESSO roda em um servidor Linux. O build padrão é Rust puro; um backend opcional Intel MKL é selecionado em tempo de compilação e não é redistribuído. A CPU continua sendo a opção padrão e a referência numérica.

A implementação é desenvolvida de forma independente. Códigos estabelecidos servem como referências científicas para validação; seu código-fonte não é copiado, e arquivos de pseudopotencial não fazem parte do repositório.

Novas formulações físicas também são verificadas formalmente: Lean 4 com Mathlib prova identidades exatas (derivadas variacionais, positividade de operadores, conservação de momento, regras de sinal e de casos-limite) para os modelos de solvatação implícita, grande canônico e de embedding multiescala, com um mapa das hipóteses de cada prova para o código Rust ([mapa de verificação formal](docs/research/extensible-dft/formal-verification-map.md)). As provas complementam, e nunca substituem, as verificações numéricas por diferenças finitas e com códigos de referência.

## Desenvolvimento assistido por IA

O BAANDI é desenvolvido por meio de um fluxo de trabalho assistido por IA com papéis definidos: pessoas definem os objetivos científicos, os critérios de validação e a direção arquitetural e dão a aprovação final; um agente de IA atua como arquiteto e revisor; outros agentes de IA implementam tickets em ramos isolados. Toda afirmação de conclusão é verificada executando os gates (`scripts/check.sh`) e relatando códigos de saída e números reais. Tickets, decisões (ADRs), registros de validação e logs de execução dos agentes são mantidos no repositório.

O código gerado por IA é submetido ao mesmo padrão de correção, reprodutibilidade e validação científica que o código escrito por pessoas. O uso de IA não constitui evidência de correção numérica ou física.

O BAANDI também está sendo construído para ser conduzido por agentes, o que é uma questão separada: o runtime controlável descrito acima dá aos agentes uma forma segura e auditável de operar cálculos.

## O nome

**BAANDI** significa **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces. O nome também se inspira em *bandi* (반디), a palavra coreana para vaga-lume: uma pequena luz pode revelar algo que, de outra forma, ficaria oculto. O nome reflete a ambição de iluminar estados eletrônicos e comportamentos de cálculo que os fluxos de trabalho convencionais deixam passar, e de conectar pessoas, agentes e métodos numéricos.

## Roteiro

[Escopo integrado e evidências](docs/roadmap/README.md) · `6f8811af`. O ensaio cego VDD e Poisson–NEGF 3D completo de Kohn–Sham ficam fora desta versão.

### DFT de ondas planas e propriedades estruturais

- **Disponível:** SCF de ondas planas com pseudopotenciais de norma conservada, LDA/PBE, ponto Γ e malhas k; spin colinear, ocupações de Fermi–Dirac, forças, tensões e relaxações iônica e de célula nos casos documentados.
- NVE e NVT-CSVR de célula fixa, reinício em fluxo e fônons harmônicos disponíveis. Trajetórias físicas NVT longas, NPT e precisão magnética e metálica geral ainda não qualificadas.

### Base mista PW+AO

- **Disponível:** SCF variacional conjunto PW+AO via `[mixed_basis]`: ponto Γ e malhas k sem polarização de spin, ocupações fixas ou de Fermi–Dirac, LDA/PBE e distribuição de pontos k via MPI. [#60](https://github.com/chaeeundad/baandi/pull/60).
- **Disponível:** Forças analíticas de Pulay e relaxação iônica com célula e ocupações fixas. Ao contrário da projeção AO após o SCF, altera a própria base do SCF.
- **Desempenho a medir:** Há evidência de tamanho da base e precisão para H₂O e MgO. Não se estabeleceu redução do tempo a precisão equivalente.
- Caminhos NC separados admitem SCF de spin restrito em Γ, simetria não magnética, tensão e relaxação de célula, checkpoint v2 e bandas/DOS/NSCF. Excluem-se resposta e embedding. Alguns cálculos colineares com vários pontos k aceitam momento livre e magnetização inicial por rótulo de espécie. [#255](https://github.com/chaeeundad/baandi/pull/255) · [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md).

### Resposta e correlação eletrônicas

- **Disponível:** Bandas/DOS e projeção AO de estados de ondas planas; NSCF, resposta dielétrica, RPA e cRPA experimentais nas condições testadas.
- SCF DFT+U de Dudarev disponível em setores restritos. Uma validação mais ampla em materiais continua pendente. [#59](https://github.com/chaeeundad/baandi/pull/59) / [#78](https://github.com/chaeeundad/baandi/issues/78).

### Solvatação e acoplamento multiescala

- **Disponível:** Solvatação implícita, GC-DFT a potencial fixo, QM/MM eletrostático, acoplamento DFT-CES e QM/MLIP subtrativo, cada qual dentro dos limites documentados.
- `baandi ces input.toml` — ASE, LAMMPS multirrank, sessões persistentes e malhas em memória experimentais. QM MPI coletivo apenas para PW puro NC não magnético de geometria fixa. [ADR 0068](docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md).
- Persiste a discrepância na molhabilidade de óxidos. Planeja-se exploração sistemática dos estados eletrônicos. [#121](https://github.com/chaeeundad/baandi/issues/121) · [ESLE](docs/roadmap/esle.md).

### Runtime e ferramentas para agentes

- **Disponível:** Entrada TOML com pré-verificação, SCF de referência observável, checkpoint de referência v2, Python/ASE e MCP incorporado ao host.
- Há receitas para agentes, casos de avaliação de intenções e um verificador. Falta uma avaliação mais ampla. [#196](https://github.com/chaeeundad/baandi/pull/196).

### Desempenho e verificação

- **Disponível:** MPI em CPU e MKL opcional, comparações específicas com QE e verificação em Lean de identidades matemáticas declaradas.
- **Em andamento:** Benchmarks de CPU com precisão equivalente e ampliação da validação de referência. A aceleração opcional por GPU está em desenvolvimento. [#163](https://github.com/chaeeundad/baandi/issues/163) · [Performance](docs/performance/README.md).

A ordem é exploratória e pode mudar conforme a implementação e as necessidades científicas. Planos detalhados: [docs/roadmap/](docs/roadmap/).

## Como contribuir

O BAANDI é um projeto de software de pesquisa em estágio inicial. O desenvolvimento é público: issues e pull requests ficam no GitHub. Comece por [AGENTS.md](AGENTS.md) e [docs/INDEX.md](docs/INDEX.md) (ordem de leitura, propriedade, formato dos tickets, gates de verificação). As contribuições devem passar em `scripts/check.sh` e manter honesta a evidência de validação. Condições de contribuição (GPL, os contribuidores mantêm seus direitos autorais, assinatura DCO): [CONTRIBUTING.md](CONTRIBUTING.md).

## Licença

O BAANDI é licenciado sob a Licença Pública Geral GNU, versão 3 ou qualquer versão posterior (GPL-3.0-or-later).

O BAANDI é um projeto de código aberto de ciência computacional de materiais destinado a apoiar a pesquisa científica e o desenvolvimento de software colaborativos. O uso acadêmico e o uso comercial são permitidos nos termos da GPL.

As versões anteriores distribuídas sob a Licença MIT continuam disponíveis sob seus termos de licença originais. Componentes de terceiros, pseudopotenciais e bibliotecas externas mantêm suas respectivas licenças.

Texto completo da licença: [LICENSE](LICENSE). Aviso de direitos autorais: [NOTICE](NOTICE). Aviso MIT anterior: [LICENSES/](LICENSES/).

---

*BAANDI: conectando agentes e interfaces numéricas de funcional da densidade, para explorar a matéria além de um único estado eletrônico.*
