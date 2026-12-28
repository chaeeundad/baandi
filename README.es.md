<p align="center"><img src="docs/img/development-status.svg" alt="En desarrollo activo. Todavía no es una versión estable."></p>

<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <a href="README.ko.md">한국어</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh.md">中文</a> · <b>Español</b> · <a href="README.pt.md">Português</a></p>

# BAANDI

![Progreso por categoría](https://raw.githubusercontent.com/chaeeundad/baandi/roadmap-progress/progress-es.svg)

Las barras cuentan los hitos fusionados de la hoja de ruta actual; no indican tiempo invertido ni preparación para el lanzamiento. [Lista de hitos y evidencias](https://github.com/chaeeundad/baandi/blob/roadmap-progress/ROADMAP-SNAPSHOT.md).

**BAANDI (Bridging Agents And Numerical Density-functional Interfaces) es un motor abierto de estructura electrónica escrito en Rust.** Parte de la DFT de Kohn–Sham con ondas planas. Queremos conectar métodos de varias escalas y explorar cómo verificar software científico cuando su implementación la escriben agentes de IA.

## ¿Por qué BAANDI?

Herramientas como Quantum ESPRESSO, VASP, ABINIT, CP2K, SIESTA y LAMMPS reúnen décadas de trabajo. Nuestra pregunta es otra: si la IA reduce el coste de implementación, ¿podemos poner a prueba ideas que antes eran demasiado caras de programar? En una interfaz electrodo–electrolito, la DFT permite estudiar la transferencia de carga, la dinámica molecular permite muestrear el movimiento del disolvente y un potencial interatómico aprendido (MLIP) puede facilitar el estudio de sistemas mayores. Acoplarlos exige reconciliar formatos, unidades y magnitudes físicas. Reutilizamos motores ya verificados cuando resulta razonable y definimos una interfaz clara para conectarlos.

## Cuatro direcciones de investigación

1. **Estructura electrónica.** El Hamiltoniano, el problema de autovalores, la densidad y el SCF se calculan mediante algoritmos numéricos explícitos. Una base mixta añade orbitales atómicos localizados a las ondas planas de toda la celda; no divide el espacio en dos regiones. RPA y cRPA sirven para estudiar correlación y apantallamiento.
2. **Exploración de estados electrónicos.** Un SCF convergido no garantiza el estado de menor energía. Queremos comparar soluciones a partir de distintas densidades, momentos magnéticos y ocupaciones iniciales, y seguirlas al cambiar la estructura o las condiciones.
3. **Simulación multiescala.** La solvatación implícita, la DFT gran canónica a potencial químico electrónico fijo, QM/MM y DFT-CES y el acoplamiento a MLIP cumplen papeles distintos. El [diseño de acoplamiento](docs/architecture/scientific-coupling.md) describe qué deben intercambiar. No todas las combinaciones están disponibles.
4. **Un motor para agentes.** Separamos el núcleo numérico, el estado científico, el control de ejecución, la integración y la interfaz para agentes. El motor decide si ha convergido el SCF; el agente trabaja con datos estructurados y sus intervenciones deben estar permitidas y registradas.

Por ejemplo, un agente podría comparar superficies y sitios para estudiar la adsorción y activación del metano sobre TiO<sub>2</sub>, y proponer cálculos con defectos o disolvente. Es una forma de trabajar que queremos facilitar, no una función autónoma ya disponible.

## ¿Por qué Rust?

Elegimos Rust para trabajar con agentes de programación. Los tipos ayudan a distinguir energía, densidad y carga, y las reglas de memoria del Rust seguro y los diagnósticos del compilador ayudan a detectar ciertos errores. Compilar no basta para demostrar que los resultados sean físicamente correctos.

## Si la IA escribe el código, ¿qué evidencia pedimos?

Los agentes de IA escriben la implementación desde el inicio. Las personas definen la pregunta, los supuestos físicos y las tolerancias, interpretan los resultados y deciden qué cambios aceptar. Lo llamamos **AI-native Verification-Driven Development**, o desarrollo guiado por la verificación. Como la implementación y las pruebas pueden compartir errores, distinguimos cinco tipos de evidencia: pruebas de software; comparación con códigos independientes; [demostraciones en Lean 4](docs/research/extensible-dft/formal-verification-map.md); coherencia física, como comparar fuerzas con derivadas de energía; y tiempos medidos con precisión y recursos equivalentes. Una demostración matemática no certifica Rust, la aritmética de coma flotante ni la validez física.

## Cómo contribuir

Queremos ofrecer otra opción de investigación, no sustituir las herramientas existentes. Una propuesta física, un conjunto de referencia, una comparación independiente, un contraejemplo, una demostración o un ejemplo reproducible también son contribuciones. Aplicamos los mismos criterios de verificación al código humano y al escrito por agentes. [Lee la presentación completa (en coreano)](docs/baandi-introduction.ko.md).

## Estado del desarrollo

BAANDI sigue siendo experimental y necesita validación independiente para conclusiones científicas. Además del flujo de trabajo para silicio aislante, implementa, con validación limitada, espín colineal, ocupaciones de Fermi–Dirac, fuerzas/tensiones y relajación con ocupaciones fijas no polarizada. El PBE de momento libre sigue sin calificar y usa el respaldo del oráculo estricto.

Trabajo reciente, 2026-11-26 a 2026-12-13 (detalles en las tablas de abajo y en los ADR enlazados):

- **RPA y cRPA.** El NSCF con muchas bandas (R1, [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md)), las matrices dieléctricas (R2, [ADR 0054](docs/decisions/0054-response-chi0-conventions.md)) y la energía de correlación ACFDT–RPA (R3, [ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md)) están aceptados tras ejecuciones reales de Quantum ESPRESSO, Yambo y ABINIT en dev08 (resultados más abajo). La etapa R4 añade `baandi subspace` (proyección sobre orbitales atómicos, [ADR 0059](docs/decisions/0059-subspace-atomic-projection.md)), `baandi wannier-export` (archivos de Wannier90 e importación del gauge, [ADR 0060](docs/decisions/0060-wannier90-file-interface.md)) y `baandi crpa` (slice 1 del RPA restringido con una cabeza q = 0 de Madelung, [ADR 0063](docs/decisions/0063-crpa-conventions.md)); se admiten metales con ocupaciones de Fermi–Dirac. R4 incluye una comparación de SrVO3 con RESPACK. Compruebe por separado las convenciones de proyección y gauge de QE `projwfc.x` y Wannier90.
- **Relajación.** El criterio de parada iónico es la norma de la fuerza atómica y FIRE usa unidades de ASE ([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)); el umbral SCF por defecto dentro de una relajación está ligado a la tolerancia de fuerza ([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md)); un L-BFGS precondicionado opcional, `method = "precon_lbfgs"` ([ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md), Proposed), necesitó menos evaluaciones que BFGS en la mayoría de los casos de referencia de dev08 (véase la tabla de estado). La comprobación de simetría al inicio ya no rechaza los puntos de partida atómicos simétricos recortados.
- **Solvatación implícita, DFT gran canónico y embedding QM/MM / DFT-CES(2) (Tracks B y C).** El programa de DFT extensible ([registro de decisiones](docs/research/extensible-dft/decision-log.md)) integró en main la solvatación implícita autoconsistente ([ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md), 2026-11-29), el DFT gran canónico a potencial fijo ([ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md), 2026-11-30), y el QM/MM electrostático periódico, el acoplamiento en rejilla 3D DFT-CES(2) y el QM/MLIP sustractivo ([ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md), 2026-11-30), cada uno con demostraciones en Lean 4 bajo `formal/` (80 enunciados con axiomas comprobados en total; [mapa de verificación formal](docs/research/extensible-dft/formal-verification-map.md)). El solver mixto opcional de ondas planas y orbitales atómicos (Track A) también está en main. Sus límites están en la hoja de ruta.
- **Usabilidad.** Un único punto de entrada: `baandi` ejecuta el trabajo elegido por `[task]` en `input.toml`, escribe un flujo `progress.jsonl` y `baandi watch` muestra un trabajo en curso o terminado ([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md), Proposed). Las entradas pueden usar una tabla compacta `[structure]` o directamente un archivo POSCAR o XYZ extendido. La dispersión DFT-D3 ([ADR 0048](docs/decisions/0048-dftd3-dispersion.md)) es una feature de compilación opcional.
- **Velocidad y generalidad.** La ruta de referencia acelerada cubre ahora mallas de puntos k, espín y ejecuciones de Fermi–Dirac (pools de puntos k bajo MPI, reducción de k punto a punto con el grupo cristalino completo, fuerzas y tensiones más rápidas, un predictor de verificación activado por defecto); véase [docs/performance/](docs/performance/) y la tabla de estado para el efecto medido. Una campaña con Materials Project comparó 29 estructuras con Quantum ESPRESSO 7.6 (resultados más abajo).

Las instrucciones de compilación, las entradas de ejemplo, cómo ejecutar la CLI y cómo se reproducen las comparaciones con Quantum ESPRESSO están en [docs/getting-started.md](docs/getting-started.md); el mapa completo de la documentación es [docs/INDEX.md](docs/INDEX.md).

## Uso

Compile con la toolchain de Rust fijada (véanse los [requisitos previos](docs/getting-started.md)):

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

La ejecución más pequeña escribe `results.json` (energía, autovalores, convergencia y
procedencia), `density.bin` y `density.json`. Compruebe el código de salida y la verificación;
la salida 3 significa agotamiento del presupuesto. Las salidas existentes de ejecuciones ordinarias se sobrescriben.
El driver de producción es Reference; el oráculo estricto es una herramienta explícita de validación.

`baandi` es un único programa ([CLI](docs/cli.md#running-and-monitoring), ADR 0053). En un directorio
con `input.toml`, un `baandi` sin argumentos (o `baandi FILE.toml` / `baandi -i FILE.toml`) ejecuta el trabajo elegido por la tabla `[task]` (`scf`, `relax`,
`cell-relax`, `bands`, `dos`, `nscf`, `dielectric`, `rpa`, `subspace`, `wannier-export`, `crpa`, `md`, `phonon`, `transport`, `workflow`, `negf-poisson-3d-model`, `negf`);
los subcomandos anteriores se mantienen como alias. Cada trabajo escribe `progress.jsonl`, y
`baandi watch [DIR]` muestra su estado en vivo o final (`--plain` para una vista de texto).
La estructura puede darse como `[system]`, como una tabla compacta `[structure]`, o como un
archivo POSCAR o XYZ extendido leído por el ejecutable (`[structure] file = "POSCAR"`, ejemplo 15).

Proporcione archivos NC UPF v2 adecuados de la [biblioteca de QE](https://www.quantum-espresso.org/pseudopotentials/)
o de [PseudoDojo](https://www.pseudo-dojo.org/); cada tutorial indica su archivo y sus límites.
No se distribuyen pseudopotenciales. `PSEUDO_DIR` lo usa el script auxiliar de preparación,
no la CLI: las rutas TOML son explícitas y no expanden variables de entorno.
Véase [soporte de UPF](docs/upf-support.md), [MPI](docs/wiki/mpi.md) y [configuración de MKL](docs/howto-mkl.md).

| Ejemplo | Flujo de trabajo |
| --- | --- |
| [01-si-gamma-lda](examples/01-si-gamma-lda/) | Energía y autovalores de Si en Gamma con LDA |
| [02-si-kmesh](examples/02-si-kmesh/) | Malla Monkhorst–Pack de Si con simetría |
| [03-si-pbe](examples/03-si-pbe/) | Si con PBE y NLCC |
| [04-bands-dos](examples/04-bands-dos/) | Camino de bandas y densidad de estados |
| [05-al-metal-fd](examples/05-al-metal-fd/) | Al metálico con ocupaciones de Fermi–Dirac |
| [06-fe-spin](examples/06-fe-spin/) | Fe con espín colineal y momento fijo |
| [07-forces-relax](examples/07-forces-relax/) | Fuerzas, tensiones y relajación iónica de Si8 desplazado |
| [08-cell-relax](examples/08-cell-relax/) | Relajación de celda variable de Si |
| [09-checkpoint-restart](examples/09-checkpoint-restart/) | Checkpoint en límite de mapa y reinicio |
| [10-observe](examples/10-observe/) | Observar el flujo de eventos del SCF |
| [11-python](examples/11-python/) | API de Python por lotes, de fuerzas y paso a paso |
| [12-mpi](examples/12-mpi/) | MPI con la misma entrada de Si |
| [13-strict-oracle](examples/13-strict-oracle/) | Oráculo estricto para la validación |
| [14-structure-file](examples/14-structure-file/) | De archivo de estructura o id de Materials Project a entrada (`baandi-convert`) |
| [15-poscar-input](examples/15-poscar-input/) | POSCAR leído por el ejecutable, dinámica selectiva como restricciones de relajación |
| [16-implicit-solvation](examples/16-implicit-solvation/) | H2O en agua implícita (Poisson generalizada / VASPsol, ADR 0061) |
| [17-grand-canonical-dft](examples/17-grand-canonical-dft/) | O2 con DFT gran canónico a potencial químico fijo en agua LPB (ADR 0062) |
| [18-qmmm-embedding](examples/18-qmmm-embedding/) | QM/MM electrostático periódico de H2O con cargas MM difuminadas y puntuales (ADR 0064) |
| [19-dft-ces-and-qmmlip](examples/19-dft-ces-and-qmmlip/) | Acoplamiento en rejilla 3D DFT-CES(2) de H2O, exportación cube del potencial electrostático y QM/MLIP sustractivo (ADR 0064) |
| [20-workflow-bands-dos](examples/20-workflow-bands-dos/) | Compartir un SCF verificado entre bandas y DOS |
| [21-negf-poisson-3d-model](examples/21-negf-poisson-3d-model/) | Modelo autoconsistente de enlace fuerte de Hartree en 3D sin UPF |

Consulte los [ejemplos](examples/README.md) para ver los comandos y las salidas. Compruebe por separado la convergencia y la precisión para cada material.
[Python](examples/11-python/) usa el binding `baandi-py`; [MCP](crates/baandi-mcp/README.md)
es un adaptador de herramientas integrado en el host, sin ejecutable independiente que cargue entradas.
Más información en [primeros pasos](docs/getting-started.md), [CLI](docs/cli.md) y [guías de usuario](docs/user/).

<!-- translated-status:begin -->

<a id="what-baandi-can-do-today"></a>
## Lo que BAANDI puede hacer hoy

> Esta sección es una copia traducida de la sección en inglés generada automáticamente en [README.md](README.md) (generada por `scripts/make_readme_figures.py`), hecha el 2026-12-28 a partir del commit base 6f8811af; si los números o la redacción difieren, el README.md en inglés es la referencia.

Estado a 2026-12-28, escrito para quienes ejecutan cálculos. Fuente: `docs/feature-status.json` (esta sección la genera `scripts/make_readme_figures.py`).

**Puede usarlo hoy para:** Energía total, autovalores y densidad electrónica de sistemas periódicos aislantes con LDA o PBE, en Gamma o en una malla k. Ejecuciones reproducibles: los archivos de resultados llevan hashes, opciones y la auditoría de energía. Relajación iónica a celda fija de sistemas no polarizados con ocupaciones fijas, incluido un optimizador L-BFGS precondicionado opcional. Ejecuciones con solvente implícito, a potencial fijo (gran canónico), de QM/MM electrostático y de DFT-CES(2) para los sectores PBE/LDA no polarizados admitidos. Flujos de respuesta experimentales: NSCF con muchas bandas, constantes dieléctricas y energías de correlación RPA en los parámetros probados, y proyección sobre orbitales localizados con Wannier90 como formato de intercambio de archivos.

**Aún no disponible:** Precisión general en materiales magnéticos y metálicos, parámetros transferibles de DFT+U o cRPA, relajación con espín o temperatura finita, funcionales híbridos. La validación de espín, NLCC y Fermi–Dirac es limitada.

**Velocidad:** Las afirmaciones de tiempos actuales usan las tablas fechadas del mismo modelo paralelo y el protocolo de condiciones equivalentes de docs/performance/comparison-rules.md y docs/performance/qe-vs-baandi-current.md. El relevo del 2026-11-05 describe implementaciones anteriores y no es el rendimiento actual del driver de referencia. Las rutas Gamma real y MPI están implementadas. Última instantánea en dev08 con MPI de 8 ranks frente a QE MPI de 8 ranks, una ejecución cada uno (2026-11-26, [registro de intentos](docs/performance/attempts-ledger.md)): tiempo de reloj de BAANDI sobre el de QE 1.06x (si64) y 1.09x (si128) con la verificación desactivada, 1.49x y 1.40x con la verificación activada; el objetivo es 0.90x con la verificación desactivada.

### Funciona hoy

| Área | Función | Notas |
|---|---|---|
| Física | DFT de Kohn-Sham con ondas planas | DFT de Kohn–Sham periódico NC con ondas planas; sectores no polarizados y colineales admitidos, con límites de ocupación/XC documentados. |
| Física | LDA (Perdew-Zunger) y PBE (GGA) | PBE procede de la biblioteca xcx; probado frente a QE con el mismo pseudopotencial. |
| Física | Aislantes con ocupaciones fijas | Las ocupaciones fijas requieren un gap de banda muestreado. Use la opción aparte de Fermi-Dirac para ocupaciones parciales. |
| Puntos k | Gamma, mallas Monkhorst-Pack (desplazadas o no), listas explícitas de k | Inversión temporal y reducción opcional por simetría cristalina; solo operaciones que preservan el modelo, la malla y la rejilla FFT. [Evidencia](tests/reference/symmetry/evidence.json). |
| SCF | Mezcla de densidad Broyden/simple y Davidson de referencia | Mezcla de densidad Broyden/simple y Davidson de referencia; beta 0.7/historial 8, umbral 5e-9 Ha y verificación activada por defecto. StrictOracle es una ruta de validación explícita y el respaldo temporal G4D. El estándar verificado no está certificado como estricto. Desde el 2026-11-29 el paso de verificación usa por defecto un predictor de respuesta (GV1; A/B en dev08: intentos de verificación fallidos 10 -> 2, cociente de la mediana del tiempo de reloj 0.986). |
| Entrada | Un único archivo TOML; unidades (Ha, Ry, eV, Angstrom, Bohr, ...) y expresiones como 1/4 o 5.43/2 Angstrom | Las entradas erróneas se rechazan indicando la ruta de clave del problema. |
| Salida | results.json (energías, autovalores, historial de convergencia, procedencia) y la densidad electrónica (binario + metadatos) | Cada ejecución registra los hashes de la entrada y del pseudopotencial. |
| Velocidad | Presupuesto de hilos y determinismo | Presupuesto de hilos mediante [scf] threads = N (por defecto 1); el determinismo con el mismo build/backend se comprueba por separado de la precisión según el número de ranks MPI. El trabajo de referencia con k/espín/FD se distribuye bajo MPI. |
| Validación | Concuerda con Quantum ESPRESSO 7.6 en silicio (energías, autovalores, mallas k, PBE) | Véanse los resultados de validación más abajo. Hasta ahora, una celda y un pseudopotencial. |
| Salida | Estructuras de bandas y densidad de estados (CSV, figura SVG, archivos al estilo QE/VASP) | Subcomandos `bands` y `dos`: CSV, SVG, archivos al estilo QE y VASP. Cálculo no autoconsistente con densidad fija; comprobado por los tests del repositorio. |
| Salida | Densidad electrónica, ELF y potenciales como archivos cube, XSF, CHGCAR y VTK | Escritores de cube, XSF, CHGCAR y VTK; se abren en VESTA, VMD, ParaView y visores similares. Comprobados frente a las especificaciones de formato en los tests. |
| Robustez | Convergencia de referencia y recuperación histórica con bandas de reserva | La convergencia de referencia usa su programa Davidson basado en el cambio de Ritz, mezcla Broyden y verificación independiente. La recuperación histórica con bandas de reserva es evidencia del oráculo; no es una receta de ajuste para producción. |
| Usabilidad | Comprobación previa de la entrada: elemento frente a pseudopotencial, parámetros SCF, resumen en lenguaje llano de lo que se va a calcular | `validate` comprueba el elemento frente al pseudopotencial y los parámetros SCF e imprime un resumen en lenguaje llano; no se ejecuta ningún SCF. |
| Velocidad | Backend opcional Intel MKL para FFT y productos de matrices, elegido en tiempo de compilación | El backend opcional Intel MKL de FFT/matrices está implementado tras una feature de compilación; el build por defecto es Rust puro. Véanse las tablas fechadas de dev08 con el mismo modelo para mediciones de extremo a extremo y sus límites. |
| Velocidad | RMM de referencia, escalera de referencia y precondicionamiento simple/TF opcionales | El RMM de referencia y la escalera de referencia siguen siendo algoritmos aislados y opcionales; el precondicionamiento de referencia es simple o TF. Las ramas de vuelta atrás de referencia adoptadas y los experimentos rechazados se retiraron según D3; las opciones conservadas figuran en el manifiesto de conmutadores actual. |
| Entorno de ejecución | Entorno de ejecución de referencia, checkpoint v2, Python/ASE y MCP integrado en el host | El stepper/entorno de ejecución de referencia, la CLI observada y supervisada, el checkpoint v2, la ejecución paso a paso en Python y MCP integrado en el host están implementados con límites documentados. La evidencia heredada de recuperación de presupuesto sigue siendo histórica; la recuperación por ampliación de presupuesto en referencia no está soportada. El núcleo numérico no depende de LLM ni de la red. |
| Entrada | Registro de pseudopotenciales sin conexión con comprobaciones de licencia y SHA-256 | Subcomandos `pseudo`; los archivos de pseudopotenciales nunca se incluyen en el repositorio. |
| Física | Ocupaciones de Fermi-Dirac y potencial químico | Ocupaciones de Fermi–Dirac y potencial químico para los modelos no polarizados/colineales admitidos, con validación limitada y comprobaciones de bandas vacías. Los steppers electrónicos de referencia con corte fijo admiten checkpoint v2 exacto; las importaciones en caliente y el reinicio FD heredado v1 siguen sin estar disponibles. El PBE de momento libre usa el respaldo del oráculo G4D. Oráculos sintéticos analíticos y una ejecución de prueba de Al; sin comparación con QE para metales. [Evidencia](tests/reference/occupations/summary.json). |
| Física | Espín colineal con número fijo de electrones arriba/abajo | LDA-PW y PBE; oráculos sintéticos analíticos y de momento cero. Ningún estado fundamental de material magnético validado; el no colineal y el espín-órbita siguen sin estar disponibles. [Evidencia](crates/dft-engine/tests/collinear-evidence.json). |
| Física | Dispersión Grimme DFT-D3 (amortiguamiento BJ y cero) | Build opcional (`--features dftd3`) que carga en tiempo de ejecución la biblioteca oficial simple-dftd3 1.7.0; se suma a la energía, las fuerzas, las tensiones y la relajación después del SCF. Coincide con el programa s-dftd3 a 1e-16 Ha y con diferencias finitas a 1e-10 Ha/Bohr; comparación con QE vdw_corr='dft-d3' pendiente. [ADR](docs/decisions/0048-dftd3-dispersion.md). |
| Física | Corrección no lineal del core y soporte de archivos NC de PseudoDojo | Comprobaciones independientes de cabeceras y oráculos NLCC sintéticos; pruebas de Si/MgO en volumen, comparación con QE pendiente. Los conjuntos de datos siguen sin calificar; los archivos ultrasuaves y PAW se listan por separado. [Evidencia](tests/reference/datasets/p13c-status.json). |
| Física | Fuerzas atómicas | NC LDA/PBE, NLCC, espín fijo y Fermi-Dirac, a partir de un estado estándar verificado (por defecto) o de uno estricto certificado; diferencias finitas de energía y comprobaciones escalares independientes. Está pendiente la comparación con QE para estos casos. [Evidencia](tests/reference/forces/manifest.json). |
| Física | Simetría de grupo espacial (reducción de puntos k, simetrización de la densidad) | Reducción de puntos k y simetrización de la densidad opcionales; comprobaciones completo/reducido, de espín y de temperatura finita. Intercambios magnéticos de espín no soportados; comparación con QE pendiente. [Evidencia](tests/reference/symmetry/evidence.json). |
| Respuesta | NSCF con muchas bandas, respuesta dieléctrica y energía de correlación ACFDT–RPA | Flujos experimentales `nscf`, `dielectric` y `rpa`. Las [comparaciones R1–R3](#rpa-building-blocks-many-bands-dielectric-constant-correlation-energy) se aplican a los parámetros y convenios probados. |
| Orbitales localizados | Proyección sobre orbitales atómicos e intercambio de archivos con Wannier90 | `subspace` proyecta estados de ondas planas sobre orbitales localizados y exporta hoppings en espacio real. `wannier-export` escribe entradas para Wannier90 externo, cuyo gauge puede leer `subspace`. Se admiten metales con Fermi-Dirac y espín colineal; se rechaza una ventana de bandas que divide un grupo degenerado. La [comparación externa](tests/reference/response/r4/README.md) está pendiente. |
| Electrostática | Solvatación implícita continua autoconsistente (Poisson generalizada, Poisson-Boltzmann linealizada) | Entrada opcional `[solvation]`, aceptada en el [ADR 0061](docs/decisions/0061-typed-electrostatics-and-solvation-seam.md) e integrada en main el 2026-11-29. La energía, las fuerzas y las tensiones incluyen los términos de solvatación; sin `[solvation]` los resultados son idénticos bit a bit a la ruta pura de ondas planas. Se rechaza en las rutas del oráculo estricto y en las heredadas de espín/T finita. Comprobado en una molécula de agua PBE con PseudoDojo frente a diferencias finitas (error de fuerza 2.8e-8 Ha/Bohr) y con 24 demostraciones en Lean 4 de las identidades exactas; aún sin comparación con otro código de solvatación ni con experimentos. [Informe](docs/research/extensible-dft/gate4-scf-report.md). |
| Electrostática | DFT gran canónico (potencial de electrodo fijo) en solvente implícito | Potencial químico fijo opcional en `[occupations]` para celdas cargadas en un solvente de Poisson-Boltzmann linealizada (se requiere kappa > 0), [ADR 0062](docs/decisions/0062-grand-canonical-dft-seam.md), integrado en main el 2026-11-30. Comprobado con un barrido de O2 con pseudopotencial real en agua LPB (barrido monótono de mu, error de la relación de Maxwell 1.4e-9 e) y 59 enunciados en Lean 4 con axiomas comprobados. No validado frente a experimentos ni a otro código; se rechazan las rutas de momento libre y de oráculo estricto. [Informe](docs/research/extensible-dft/gate4-gcdft-report.md). |
| Velocidad | Ruta de referencia distribuida con MPI | MPI está implementado tras una feature de compilación; su ruta de referencia distribuida está validada según criterios documentados. Los pools de puntos k están activados por defecto (`auto`, 2026-11-27; dev08 MPI con 8 ranks: tiempo de reloj GeTe -11 %, B12 -6 %, IrI3 neutro; memoria pico -17 a -25 %). |
| SCF | Perfil de convergencia estándar con verificación de punto fijo | El driver de referencia es la única ruta estándar de producción, con verificación independiente (ADR 0047). StrictOracle se mantiene para la validación explícita y la excepción G4D. Los números de P17A siguen siendo evidencia histórica, no verificada, del perfil heredado. |
| Física | Tensión y presión | Derivadas de deformación NC con base congelada a partir de un estado estándar verificado (por defecto; las entradas de tensión usan por defecto 5e-11 Ha, provisional) o de uno estricto; comprobación de deformación con ASE y estimación de Pulay aparte; tensiones reales de Si/MgO no concluyentes; comparación con QE pendiente. [Evidencia](tests/reference/stress/validation.json). |
| Física | Relajación iónica a celda fija | BFGS (por defecto), FIRE y restricciones cartesianas con SCF de referencia y semillas en caliente en vivo; el criterio de parada es la norma de la fuerza atómica ([ADR 0056](docs/decisions/0056-relax-stop-rule-and-fire-units.md)) y el umbral SCF por defecto está ligado a la tolerancia de fuerza ([ADR 0057](docs/decisions/0057-relax-force-tied-scf-threshold.md)). `method = "precon_lbfgs"` opcional (L-BFGS precondicionado con un hessiano modelo basado en el grafo de enlaces, [ADR 0058](docs/decisions/0058-precon-lbfgs-ionic-optimizer.md), estado Proposed): en las ejecuciones de dev08 del 2026-11-29 necesitó 0.23-0.67x las evaluaciones del BFGS nativo para alcanzar 0.02 eV/A en variantes de Si8 y en Si8AlP, una molécula de agua y celdas de vacante Si:Al/P de 63 átomos, y el mismo número en MgO8 perturbado; el tiempo de reloj siguió al número de evaluaciones salvo en MgO8 (un núcleo por ejecución; 4 hilos por ejecución para las celdas de 63 átomos). Es un conjunto pequeño de casos y no una afirmación general de aceleración. La reanudación del optimizador restaura su estado pero carece de la semilla orbital de referencia y registra un respaldo con arranque atómico nuevo. La relajación con espín/FD en la CLI sigue sin estar disponible. MgO solo en Gamma no es una calificación en volumen; comparación con QE pendiente. [Evidencia](tests/reference/relaxation/manifest.json); [ejecuciones de L-BFGS precondicionado](tests/reference/relax-precon/dev08-2026-11-29/). |
| Física | Relajación de celda | La relajación de celda variable usa el driver de referencia con soporte Miller/FFT congelado y una reconstrucción final al corte nominal. La evidencia histórica sintética/isótropa de Si/MgO con reconstrucción más pulido conserva su driver original; gen19 informa una diferencia de red referencia/heredado de 6.3e-8 Bohr y una diferencia de presión de 2.3e-9 Ha/Bohr^3. La simetría de tensor completo en mallas desplazadas y la convergencia con el corte siguen sin establecerse. Comparación con QE pendiente. [Evidencia histórica](tests/reference/relaxation/cell/validation.json); [relevo de gen19 y límites](docs/decisions/0047-reference-driver-single-path.md#evidence-gen14gen28). |
| Física | Pseudopotenciales ultrasuaves (USPP) y PAW: SCF, fuerzas, tensión y relajación | SCF admite LDA/PBE, espín colineal, ocupaciones de Fermi–Dirac, mallas k y MPI. Las 16 comparaciones de fuerzas y tensiones con QE 7.6 de abajo desactivaron la simetría. Las energías absolutas PBE PAW siguen sin validar. Con simetría cristalina, las fuerzas y la tensión con índices de Miller fijos requieren espín no polarizado, ocupaciones fijas y una sola malla de densidad. [Evidencia](tests/reference/uspp-paw/sym-derivs-2026-12-13/README.md) |
| Multiescala | QM/MM electrostático, acoplamiento en rejilla 3D DFT-CES(2) y QM/MLIP sustractivo (Track C) | Entrada opcional `[embedding]` (cargas MM puntuales y difuminadas gaussianas con suma cruzada de Ewald QM-MM periódica exacta, o rejillas 3D `rho_mm_cube` / `v_pauli_cube` de DFT-CES(2) más exportación `.cube` de `electrostatic_potential` de media cero), `SubtractiveQMMM` en Python con proyección afín de átomos enlace compatible con PBC y `DftCesDriver`, aceptado en el [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md) e integrado en main el 2026-11-30. Sin `[embedding]` los resultados son idénticos bit a bit a las ejecuciones puras de ondas planas (H2O PBE con PseudoDojo |dE|=0, max|dF|=0). Comprobado en H2O PBE real con PseudoDojo frente a diferencias finitas centrales (error de fuerza QM 7.0e-7 Ha/Bohr, errores de fuerza MM difuminada/puntual 7.2e-9 y 5.7e-9 Ha/Bohr, error de fuerza QM en DFT-CES(2) 6.3e-7 Ha/Bohr, MPI 1 frente a 4 ranks dentro de 6.6e-13 Ha) y con 21 demostraciones en Lean 4 (80 enunciados con axiomas comprobados en total entre solvatación, gran canónico, cRPA y embedding). Se rechaza en las rutas de solvatación, gran canónico, symmetry!=off, tensión y oráculo estricto; aún sin comparación con otro código de QM/MM o DFT-CES. |
| Bases | Solver mixto de ondas planas y orbitales atómicos (PW+AO) | SCF variacional conjunto PW+AO con `[mixed_basis]`: punto Γ y mallas k sin polarización de espín, ocupaciones fijas o de Fermi–Dirac, LDA/PBE y distribución de puntos k por MPI. Fuerzas analíticas de Pulay y relajación iónica a celda fija con ocupaciones fijas. A diferencia de la proyección AO posterior al SCF, cambia la base del SCF. [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md). |
| Dinámica | BOMD NVE/NVT-CSVR de celda fija y fonones armónicos | PW puro NC sin simetría; reinicio v3 acotado y CSV de 19 columnas solo de anexado. v1/v2 requieren ejecutables originales. Diferencias centrales por defecto y DFPT opcional de un rango para LDA con brecha sin NLCC. [Alcance](docs/reference/agent-capabilities.md#phonons-and-md). |
| SCF | Dudarev DFT+U | SCF de referencia con espín o Fermi–Dirac. Ruta separada PW+AO NC no magnética con Fermi–Dirac. Fuerzas con U activa y tensión con base de Miller fija: NC de ondas planas puras en serie con ocupaciones fijas, proyectores atomic y ortho-atomic. Sin relajación con U activa, evaluación de Pulay ni derivadas con PW+AO o varios rangos. [Fuerzas](https://github.com/chaeeundad/baandi/pull/208) · [Tensión](https://github.com/chaeeundad/baandi/pull/261). NC PW+AO con espín colineal también admite ciertos cálculos SCF y bandas, DOS y NSCF con V_U fijo. [Evidencia](https://github.com/chaeeundad/baandi/pull/255) |
| Física | USPP/PAW · Bandas, DOS y NSCF a densidad fija | Para aislantes use espín no polarizado, ocupaciones fijas y Davidson sin simetría. Se admiten mallas simples y dobles. PAW fija la matriz de ocupación de pares de proyectores del SCF. No se guardan puntos de control de bandas. [Evidencia](tests/reference/uspp-paw/nscf-bands-2026-12-13/README.md) |
| Transporte | `baandi negf-bulk` | Transmisión experimental en el sólido a sesgo cero en una base ortonormal. [Evidencia](docs/validation/negf-phase2-p2a.md) · [Unión (`baandi negf-device`)](docs/validation/negf-phase2-p2b.md) · [Corriente con hamiltoniano fijo (`baandi negf-iv`)](docs/validation/negf-phase3-iv.md) |
| Transporte | Flujo NEGF de H fijo ortonormal | Cálculos nombrados de transmisión e I–V: `baandi transport-gnr.toml` (`[task] type = "negf"`); reutilización de caché del mismo productor sin DFT en faer Rust puro de un rango. H fijo no ortogonal y espín colineal/TMR solo en biblioteca, no opciones TOML; sin SOC, inversión de espín ni SCF DFT del dispositivo completo. [Flujo](docs/reference/negf-workflow.md) · [Biblioteca](docs/validation/negf-phase4ab-nonortho-spin.md) |
| Transporte | `baandi negf-poisson-3d-model` | Modelo autoconsistente de enlace fuerte de Hartree en base ortonormal con un solo rango. La DFT del dispositivo completo queda fuera del alcance. [Entrada del modelo](examples/21-negf-poisson-3d-model/README.md) |
| Física | `baandi kkr` | ASA esférica no magnética y CPA de sitio único experimentales. Para Ag50Pd50 use puntos de control convergidos de Ag y Pd puros. El inicio atómico puede fallar. [Evidencia](docs/validation/kkr-cpa-threeway-report.md) |
| Transporte | `baandi transport` | CRTA de volumen NC en serie para los casos probados de Na y MgO de tipo n. El MgO de tipo p a 300 K requiere una vía aparte con subespacio de Wannier. [CRTA](docs/validation/transport-t1-crta.md) · [MgO](docs/research/transport-t2-wannier-subspace.md) |
| CLI | TOML compartido | PW puro no magnético de ocupación fija en un rango comparte el SCF entre bandas y DOS. [Alcance](docs/architecture/shared-toml-workflows.md). |
| CES | DFT-CES/CES2 | ASE, LAMMPS multirrango, sesiones persistentes y mallas en memoria experimentales. QM MPI colectivo solo para PW puro NC no magnético de geometría fija. |

### En construcción

| Área | Función | Notas |
|---|---|---|
| Usabilidad | Importadores de estructuras y entradas, consulta a Materials Project, descarga de pseudopotenciales con comprobación de licencia y hash, una CLI guiada o de estilo en lenguaje natural | `baandi-convert` (lado de la estación de trabajo, verificado con ASE) convierte un archivo de estructura o un id de Materials Project en una entrada ([ejemplo 14](examples/14-structure-file/)); un único punto de entrada `baandi` ejecuta el trabajo elegido por `[task]` en `input.toml` ([ADR 0053](docs/decisions/0053-single-entry-and-progress-stream.md), Proposed). El ejecutable lee de forma nativa una tabla compacta `[structure]` y archivos POSCAR o XYZ extendido, con dinámica selectiva como restricciones de relajación ([ejemplo 15](examples/15-poscar-input/)); cada trabajo escribe un flujo `progress.jsonl` que `baandi watch` muestra en vivo. La descarga de pseudopotenciales y una CLI guiada o en lenguaje natural siguen en diseño. |
| Infraestructura | Suite general de benchmarks y robustez (no solo silicio) | Se usa para juzgar la velocidad y los valores por defecto en muchas formas de celda, números de bandas y pseudopotenciales. |
| Respuesta | Parámetros de interacción apantallada cRPA | Flujo experimental `crpa`, slice 1 ([ADR 0063](docs/decisions/0063-crpa-conventions.md)): chi0 restringido (ponderado, por bandas o ninguno), cabeza de Madelung en q = 0 por defecto, tensores U/V desnudos y apantallados con reducciones de Kanamori y Hubbard, sobre subespacios de orbitales atómicos o de Wannier90, para aislantes y metales con Fermi-Dirac. Comparación experimental de SrVO3 con RESPACK. Persiste una diferencia en U desnuda. Sin validación general de U/J. [Evidencia](tests/reference/response/crpa/dev08-2026-12-01/README.md) · [RPA/cRPA](docs/roadmap/rpa-crpa-plan.md). |
| Velocidad | Aceleración opcional por GPU | El primer objetivo es realizar un cálculo SCF PBE con pseudopotenciales de norma conservada (NC) en FP64 en una sola NVIDIA H200, incluida la verificación del punto fijo. Aún no hay un entorno de ejecución GPU compatible ni resultados de pruebas de rendimiento en GPU. [#163](https://github.com/chaeeundad/baandi/issues/163) |

### Planificado, aún no disponible

| Área | Función | Notas |
|---|---|---|
| Física | meta-GGA, funcionales híbridos | La hoja de ruta y los oráculos de validación están en docs/research/xc-and-manybody-roadmap.md. |
| Método | Exploración del paisaje de estados electrónicos: varias soluciones autoconsistentes, comparación de estados, seguimiento de ramas | Diseño en docs/roadmap/esle.md; empieza cuando la base esté completa. |

<!-- translated-status:end -->

<!-- translated-validation:begin -->

## Resultados de validación

> Esta sección es una copia traducida de la sección en inglés generada automáticamente en [README.md](README.md) (generada por `scripts/make_readme_figures.py`), hecha el 2026-12-28 a partir del commit base 6f8811af; si los números o la redacción difieren, el README.md en inglés es la referencia.

Generado por `scripts/make_readme_figures.py` a partir de la evidencia almacenada en `tests/reference` y del informe colineal enlazado (no editar a mano). Referencia: Quantum ESPRESSO 7.6 ejecutado en un servidor remoto (véase el [registro de validación](docs/validation.md)). La tabla de QE almacenada y el barrido de corte los produjo el driver heredado histórico, no el driver de referencia actual. La comparación con QE de abajo cubre una celda (Si diamante) y un pseudopotencial de procedencia no verificada; no es una afirmación sobre la precisión general para materiales.

![Total energy versus cutoff](docs/img/cutoff-scan.svg)

| Comprobación (Si, 30 Ry, mismo pseudopotencial en ambos códigos) | puntos k | iteraciones de QE | diferencia de energía (Ha/átomo) | mayor diferencia de autovalores (Ha) | tolerancia (energía / autovalor) | estado |
|---|---|---|---|---|---|---|
| LDA solo Gamma | 1 | 11 | 1.28e-06 | 1.27e-06 | 1e-4 / 1e-3 | aprobado |
| LDA 2x2x2 | 8 | 9 | 1.28e-06 | 1.99e-06 | 1e-4 / 1e-3 | aprobado |
| LDA 2x2x2, desplazada | 4 | 9 | 1.28e-06 | 1.77e-06 | 1e-4 / 1e-3 | aprobado |
| LDA 4x4x4, desplazada | 32 | 8 | 1.28e-06 | 2.10e-06 | 1e-4 / 1e-3 | aprobado |
| PBE Gamma (override) | 1 | 12 | 1.70e-06 | 1.27e-06 | 1e-4 / 1e-3 | aprobado |
| PBE 2x2x2, desplazada (override) | 4 | 9 | 1.69e-06 | 1.82e-06 | 1e-4 / 1e-3 | aprobado |

![k-point comparison](docs/img/kpoint-comparison.svg)

Barrido de corte: 7 cortes de 20 a 80 Ry; la diferencia de energía con QE es la misma en todos los cortes (2.54 a 2.57 micro-Ha por celda), un desplazamiento constante explicado por el convenio de la integral del potencial local en G=0 (registro de validación R4). La evidencia de 4x4x4 y de PBE son resúmenes de texto retransmitidos; las demás ejecuciones LDA son salidas completas verificadas por hash. Las filas PBE usan el override `input_dft = 'pbe'` de QE sobre el pseudopotencial LDA: es una prueba de coherencia entre códigos de la implementación de PBE, no un resultado PBE físicamente significativo para este pseudopotencial.

### Espín colineal: número fijo de electrones arriba/abajo

Comprobaciones sintéticas LDA-PW y PBE: 23 cálculos de momento cero reproducen el motor no polarizado con una diferencia de energía máxima de 6.66e-15 Ha y una distancia de densidad de 6.04e-14 Bohr^-3/2. El 1 caso restante da el mismo rechazo por no aislante. Fórmulas analíticas independientes de intercambio/PW92 dan un error de energía máximo de 7.08e-15 Ha/electrón; los potenciales por diferencias finitas difieren como máximo en 1.39e-11 Ha. Esto prueba poblaciones de espín fijas, no el estado fundamental de un material magnético ni la concordancia con QE. [`crates/dft-engine/tests/collinear-evidence.json`](crates/dft-engine/tests/collinear-evidence.json).

### Corrección no lineal del core y archivos de PseudoDojo

Los lectores de cabeceras en Rust y en Python independiente coinciden para 5 archivos (O, Ni, Al, Mg, Si). La identidad de cabeceras no es calificación del conjunto de datos. [`tests/reference/datasets/pseudodojo-headers.json`](tests/reference/datasets/pseudodojo-headers.json).

Las transformadas sintéticas de core gaussiano coinciden con la fórmula analítica con un error relativo de 8.33e-16; los potenciales XC localizados coinciden con diferencias finitas a 7.25e-12 Ha. La comprobación posterior de la derivada con suelo de densidad tiene un error máximo de 2.23e-10 Ha Bohr^3. [`tests/reference/datasets/p13c-status.json`](tests/reference/datasets/p13c-status.json); [`tests/reference/materials/verification.json`](tests/reference/materials/verification.json).

Límites: trasladar la celda PBE sintética cambia la energía en 3.08e-06 Ha en la rejilla gruesa (no cumple el límite de 1e-07 Ha), y baja a 5.17e-09 Ha al refinar la rejilla. Las ejecuciones de átomo aislado almacenadas incluyen fallos; todos los conjuntos de datos siguen sin calificar en transferibilidad, estados fantasma y convergencia con el corte. La persistencia de NLCC en checkpoints no está disponible en el alcance histórico heredado v1; no es una restricción general de la referencia v2. Las derivadas validadas de fuerza/tensión NC se presentan más abajo.

### Ejecuciones en volumen de materiales reales: Si y MgO

Cálculos PBE con archivos externos de PseudoDojo y densidad inicial uniforme positiva. Son comprobaciones de que el cálculo se completa, no una referencia de precisión independiente; comparación con QE pendiente para Si y MgO. [`tests/reference/materials/results.json`](tests/reference/materials/results.json).

| Caso | Corte (Ha) | Iteraciones SCF | Energía total (Ha/celda) | Error en el número de electrones | Gap indirecto (Ha) |
|---|---:|---:|---:|---:|---:|
| si-20 | 20 | 15 | -8.462317836906 | 5.86e-14 | 0.043357 |
| si-30 | 30 | 15 | -8.462329006518 | 3.91e-14 | 0.043356 |
| si-40 | 40 | 15 | -8.462336822427 | 1.07e-14 | 0.043357 |
| mgo-40 | 40 | 18 | -76.050880851711 | 1.60e-13 | 0.234595 |
| mgo-50 | 50 | 19 | -76.050969240430 | 2.84e-14 | 0.234593 |
| mgo-60 | 60 | 19 | -76.050977170773 | 1.81e-13 | 0.234592 |

Estos cortes muestreados no establecen una energía ni un gap del material convergidos. La inicialización por superposición atómica sigue sin estar disponible; véase el [registro de alcance y verificación](tests/reference/materials/verification.json).

### ¿Se encuentran realmente los estados electrónicos más bajos?

La diagonalización densa independiente de la matriz completa con el hamiltoniano final fijo comprueba 6 casos de Si/MgO en los puntos k muestreados almacenados. Error máximo de los estados ocupados: 3.60e-14 Ha; error máximo de los estados de reserva: 2.84e-11 Ha. Esto comprueba el eigensolver, no la concordancia con otro código DFT. [`tests/reference/spectral/summary.json`](tests/reference/spectral/summary.json).

Una celda sintética oblicua revela un falso éxito tras 6 iteraciones: error de los estados ocupados 1.514952 Ha y exceso de la suma de bandas con H fijo de 27.958044 Ha. La auditoría final opcional lo detecta; la ejecución corregida agota 100 iteraciones en lugar de declarar convergencia. El exceso de la suma de bandas no es una energía total SCF corregida. La auditoría está en `off` por defecto; las búsquedas con operadores grandes no son una prueba universal de completitud. [`tests/reference/spectral/final/summary.json`](tests/reference/spectral/final/summary.json); [`tests/reference/spectral/final/verification.json`](tests/reference/spectral/final/verification.json).

### Perfil de convergencia estándar: trabajo frente a estricto

Umbral estándar: 5e-09 Ha. Desde el 2026-11-16 la ruta estándar con una verificación de punto fijo tras la convergencia es la opción por defecto (ADR 0043); las filas de abajo son la medición histórica P17A con el driver heredado del perfil estándar no verificado. **Los resultados estándar no están certificados.** La tabla compara BAANDI con su propia ejecución estricta, no con QE. Las diferencias de energía son por celda; no disponible significa que no hay un par exitoso. Las ejecuciones fallidas conservan sus recuentos de trabajo. [`tests/reference/perf/p17a/final-report.json`](tests/reference/perf/p17a/final-report.json).

| Caso | Estado estricto / estándar | Iteraciones SCF estricto / estándar | Pasos de Davidson estricto / estándar | E estándar - E estricto (Ha) |
|---|---|---:|---:|---:|
| si8 | ok / ok | 15 / 14 | 345 / 69 | +1.00e-09 |
| k444s | ok / ok | 10 / 9 | 1827 / 866 | +1.33e-10 |
| si-20 | ok / ok | 15 / 11 | 2865 / 1042 | +2.59e-10 |
| mgo-40 | ok / ok | 18 / 13 | 1306 / 609 | +1.50e-10 |
| syn20-skew | ok / fallido | 6 / 100 | 15 / 212 | no disponible |
| syn4-elongated | ok / ok | 9 / 9 | 31 / 28 | +9.03e-10 |
| syn4-slab | fallido / fallido | 100 / 13 | 539 / 57 | no disponible |
| syn16-gamma | ok / ok | 10 / 7 | 69 / 24 | +3.66e-10 |
| syn16-k211 | fallido / fallido | 100 / 100 | 622 / 442 | no disponible |

El éxito estricto por sí solo no prueba la completitud espectral (véase el resultado de la celda oblicua más arriba). La calibración del umbral usa errores estimados de QE retransmitidos, no mediciones de igual precisión reproducidas de forma independiente. Los tiempos en Mac son observaciones, no una afirmación de aceleración en servidor. [`tests/reference/perf/p17a/default-freeze.json`](tests/reference/perf/p17a/default-freeze.json).

### Ocupaciones de Fermi-Dirac a temperatura finita

Referencia: fórmulas analíticas independientes de ocupación/entropía, diferencias finitas de la energía libre y el límite de baja temperatura con ocupaciones fijas del mismo motor; sin comparación con QE. [`tests/reference/occupations/summary.json`](tests/reference/occupations/summary.json); [`tests/reference/occupations/verification.json`](tests/reference/occupations/verification.json).

SCF sintético: E = -0.461893304214 Ha, F = -0.475756247825 Ha, S/kB = 1.386294361120, en 11 iteraciones. El error de la derivada de la entropía baja de 5.67e-06 a 3.46e-07 (adimensional) cuando el paso de energía térmica disminuye de 0.004 a 0.001 Ha. El refinamiento de bandas vacías cambia F como máximo en 1.55e-14 Ha. Con kB T = 0.001 Ha, la energía difiere de la de ocupaciones fijas en 4.44e-16 Ha.

Prueba de Al con archivo externo: kB T = 0.01 Ha, corte 20 Ha, 20 bandas, malla 2x2x2, E = -2.308957374807 Ha en 8 iteraciones. No es una precisión validada para materiales metálicos. La convergencia de las bandas vacías debe comprobarse en cada cálculo; la persistencia en checkpoints a temperatura finita no está disponible en el alcance histórico heredado v1; la evidencia de continuación electrónica con la referencia v2 se presenta aparte más abajo.

### Simetría cristalina: menos puntos k para el mismo cálculo

La malla desplazada de Si pasa de 32 representantes por inversión temporal a 10 con simetría cristalina. Mediana del tiempo de reloj en Mac (3 muestras cada uno): 3.328 a 1.106 s; es una observación, no un benchmark de servidor ni una comparación con QE. [`tests/reference/symmetry/mac-k444s.json`](tests/reference/symmetry/mac-k444s.json).

Malla completa frente a malla reducida en el mismo motor (no un código DFT independiente): 7 casos de Si, MgO y sintéticos tienen una diferencia de energía máxima de 5.68e-14 Ha y una distancia de densidad de 1.58e-12 Bohr^-3/2. Diferencias con espín fijo: 5.55e-17 Ha, 5.36e-17 Bohr^-3/2 y 4.44e-16 mu_B. Diferencias a temperatura finita: E 1.11e-15 Ha, F 1.11e-15 Ha, densidad 7.88e-16 Bohr^-3/2. [`tests/reference/symmetry/evidence.json`](tests/reference/symmetry/evidence.json).

Solo se conservan las operaciones que preservan el modelo, la malla k y la rejilla FFT; los intercambios magnéticos de espín y las operaciones magnéticas antiunitarias están desactivados. Véase el [alcance de la simetría](docs/validation/symmetry.md); comparación con QE pendiente.

### Fuerzas atómicas: comprobadas frente a cambios de energía

Las diferencias finitas centradas por desplazamiento comprueban términos individuales y combinaciones convergidas. Pasos de desplazamiento almacenados: 0.01, 0.005, 0.0025 Bohr. [`tests/reference/forces/manifest.json`](tests/reference/forces/manifest.json).

| Comprobación de fuerza | Diferencia máxima (Ha/Bohr) | Referencia |
|---|---:|---|
| Ewald | 8.06e-08 | Diferencias finitas de energía |
| Local congelado | 8.16e-09 | Diferencias finitas de energía |
| No local congelado | 5.36e-07 | Diferencias finitas de energía |
| Local + no local convergido | 3.05e-08 | Diferencias finitas de la energía total |
| Combinación con NLCC | 5.77e-08 | Diferencias finitas de la energía total |
| Combinación PBE + NLCC | 5.73e-08 | Diferencias finitas de la energía total |
| Temperatura finita | 2.70e-08 | Diferencias finitas de la energía libre |
| Local + Ewald independiente | 5.44e-08 | Segunda reimplementación escalar de la energía, diferencias finitas |
| Reducción de espín con momento cero | 9.92e-16 | Motor no polarizado |

Componente máxima de la fuerza neta resuelta en MgO: 3.40e-09 Ha/Bohr (límite 1e-08). Resultados con archivos reales del mismo manifiesto:

| Material | Fuerza frente a diferencia finita (Ha/Bohr) | Incertidumbre numérica sumada (Ha/Bohr) |
|---|---:|---:|
| Si | 5.43e-09 | 5.55e-07 |
| MgO | 2.81e-08 | 3.11e-05 |

La incertidumbre cubre las comprobaciones de SCF, corte y rejilla FFT; no es el error de la derivada. Ambas sumas están por debajo de un tercio del límite de fuerza real de 1e-04 Ha/Bohr. Estos resultados no establecen la transferibilidad de los pseudopotenciales. Las ejecuciones almacenadas usaron estados estrictos certificados; desde el ADR 0043 las fuerzas también provienen de un estado estándar con una verificación de punto fijo superada (la ruta por defecto), siempre con derivadas NC completas. Estos casos no comprueban fuerzas con U activa. Las fuerzas con espín y a temperatura finita existen en el motor/CLI; el adaptador de ASE sigue siendo solo Gamma/no polarizado. [Alcance de las fuerzas](docs/validation/forces.md); comparación con QE pendiente.

Observaciones de coste en Mac (una muestra por caso, sin aceptación de rendimiento): [`tests/reference/forces/cost.json`](tests/reference/forces/cost.json).

| Caso | SCF (s) | Paso de fuerzas (s) | Fuerzas / (SCF + fuerzas) |
|---|---:|---:|---:|
| si8 | 2.554 | 1.008 | 28.30% |
| k444s | 2.439 | 0.298 | 10.88% |

### Relajación iónica: mover átomos a celda fija

BFGS/FIRE están disponibles con restricciones cartesianas. Frente a un barrido escalar independiente de la energía, puntos de partida sintéticos comprimidos/estirados alcanzan el mínimo periódico con un margen de 6.04e-10 Bohr. Es un modelo periódico, no una molécula aislada ni una prueba de mínimo global. La energía SCF en caliente frente a la nueva difiere como máximo en 5.55e-16 Ha. BFGS de ASE frente a BFGS de la CLI difieren en 3.62e-07 Bohr y 7.77e-16 Ha; ASE es un optimizador independiente que usa las fuerzas de BAANDI, no otro código DFT. [`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json).

El Si solo en Gamma vuelve al enlace ideal del diamante: coordenadas fraccionarias finales del átomo (0.249999999984, 0.249999999987, 0.249999999983), tras 5 pasos, fuerza libre máxima 5.57e-11 Ha/Bohr. El reinicio con el driver heredado histórico tras un límite aceptado produce archivos de salida completos idénticos byte a byte en el fixture de 4 pasos. [`tests/reference/relaxation/logs/cli-all.log`](tests/reference/relaxation/logs/cli-all.log); [`tests/reference/relaxation/manifest.json`](tests/reference/relaxation/manifest.json).

Advertencia sobre MgO: el modelo solo en Gamma se relaja alejándose de la sal gema ideal. Un barrido escalar de energía con SCF nuevo encuentra una curvatura negativa de -0.08178 Ha/Bohr^2 en la posición ideal; no es una calificación estructural en volumen. [`tests/reference/relaxation/mgo-curvature.json`](tests/reference/relaxation/mgo-curvature.json). La relajación con espín polarizado o a temperatura finita en la CLI no está soportada; solo ocupaciones fijas no polarizadas (ejecuciones almacenadas estrictas; las ejecuciones por defecto verifican cada paso en la ruta estándar, ADR 0043). [Alcance de la relajación](docs/validation/relaxation.md); comparación con QE pendiente.

![Si relaxation force history](docs/img/relaxation-forces.svg)

### Tensión: comprobada frente a deformaciones de la celda

La tensión, positiva en tracción, deriva la energía (la energía libre a temperatura finita) con átomos en coordenadas fraccionarias fijas y un conjunto congelado de índices de ondas planas. Esto comprueba una derivada en base finita, no la convergencia con el corte. Pasos de deformación: 0.002, 0.001, 0.0005. [`tests/reference/stress/validation.json`](tests/reference/stress/validation.json).

Términos aislados frente a diferencias finitas de la energía de deformación (máximo en el paso almacenado más pequeño): [`tests/reference/stress/physics-terms.log`](tests/reference/stress/physics-terms.log).

| Término | Diferencia (Ha/Bohr^3) |
|---|---:|
| Cinético | 4.37e-10 |
| Ewald (incluido el fondo) | 5.32e-11 |
| No local | 2.34e-08 |
| Local | 2.45e-10 |
| Hartree | 1.20e-11 |
| Core NLCC | 5.78e-10 |
| Métrica XC (LDA/PBE/espín) | 3.33e-10 |

En 10 casos sintéticos de tensión total (oblicuo/slab, local/no local, NLCC, PBE, espín y temperatura finita), el error de deformación final máximo es 1.30e-09 Ha/Bohr^3; la norma antisimétrica bruta máxima es 8.57e-20 Ha/Bohr^3. El oráculo numérico de deformación independiente de ASE 3.26.0 difiere en 3.67e-10 eV/Angstrom^3, usando energías de BAANDI. [`tests/reference/stress/validation.json`](tests/reference/stress/validation.json).

Los resultados con archivos reales siguen siendo **no concluyentes** como tensiones convergidas del material; los errores de deformación pequeños no eliminan la incertidumbre por corte/k/rejilla. Mismo archivo de evidencia:

| Caso | Error de deformación (Ha/Bohr^3) | Incertidumbre numérica (Ha/Bohr^3) | Estado |
|---|---:|---:|---|
| Si-a10.2612 | 1.06e-09 | 1.14e-03 | no concluyente |
| Si-a10.6 | 7.45e-10 | 9.24e-04 | no concluyente |
| MgO-a7.96 | 5.93e-09 | 2.22e-03 | no concluyente |

La estimación de Pulay isótropa aparte mide la sensibilidad al corte; su dispersión en dos pasos no es una cota del error, no establece la convergencia anisótropa y no se suma en silencio al tensor analítico. Las ejecuciones almacenadas usaron estados estrictos certificados; desde el ADR 0043 la tensión también proviene de un estado estándar con una verificación de punto fijo superada (la ruta por defecto; las entradas de tensión usan por defecto 5e-11 Ha, provisional). [Alcance de la tensión](docs/validation/stress.md); comparación con QE pendiente.

Observaciones de coste en Mac, un par activado/desactivado por caso. El tiempo analítico incluye la comprobación de precondiciones basada en fuerzas; los barridos de Pulay son adicionales. [`tests/reference/stress/cost.json`](tests/reference/stress/cost.json).

| Caso | SCF (s) | Tensión analítica (s) | Paso / (SCF + paso) | Barridos de Pulay (s) | SCF adicionales |
|---|---:|---:|---:|---:|---:|
| si8 | 2.553 | 3.585 | 58.41% | 8.745 | 3 |
| k444s | 2.460 | 1.982 | 44.61% | 8.533 | 3 |

### Relajación de celda

Procedencia del driver: los resultados almacenados sintéticos e isótropos de Si/MgO con reconstrucción más pulido que siguen usan el driver heredado histórico; no son mediciones nuevas con el driver de referencia.

Las comprobaciones sintéticas comparan la constante de red relajada con un barrido fino independiente de la energía frente a la constante de red y un ajuste parabólico (entalpía a la presión aplicada). Diferencia relativa máxima: 9.24e-07. Retorno de tetragonal a cúbico: diferencia relativa entre ejes 1.46e-07. El gradiente combinado fuerza/tensión se comprueba frente a una diferencia finita direccional de la entalpía SCF (conjugación): error relativo 5.85e-10. Reinicio: archivos de salida del mismo build idénticos byte a byte; continuación del optimizador de celda, no continuación electrónica exacta. [`tests/reference/relaxation/cell/validation.json`](tests/reference/relaxation/cell/validation.json).

Las ejecuciones con materiales reales usan Si y MgO PBE de PseudoDojo. Las siguientes ejecuciones con base congelada mantienen los índices de ondas planas seleccionados en cada inicio; la presión final se evalúa de nuevo con una base reconstruida al corte nominal. Las constantes de red son longitudes cúbicas convencionales. [`tests/reference/relaxation/cell/real-followup/real-validation.json`](tests/reference/relaxation/cell/real-followup/real-validation.json).

| Material | Corte (Ha) | Malla desplazada | Inicio (Bohr) | Red relajada (Bohr) | Presión final reconstruida (Ha/Bohr^3) |
|---|---:|---|---:|---:|---:|
| Si | 30 | 4x4x4 | 10.054800 | 10.33446059930 | 3.715e-08 |
| Si | 30 | 4x4x4 | 10.465200 | 10.33451495242 | -1.028e-08 |
| Si | 40 | 4x4x4 | 10.054800 | 10.33435486116 | -1.130e-08 |
| Si | 40 | 4x4x4 | 10.465200 | 10.33435263854 | -9.360e-09 |
| MgO | 50 | 3x3x3 | 7.791000 | 8.03684243825 | 1.758e-07 |
| MgO | 50 | 3x3x3 | 8.109000 | 8.03699649487 | -1.158e-07 |
| MgO | 60 | 3x3x3 | 7.791000 | 8.03704564414 | -2.224e-07 |
| MgO | 60 | 3x3x3 | 8.109000 | 8.03691490880 | 2.479e-08 |

Dependencia con el corte de estos mínimos con base congelada (corte mayor menos corte menor):

| Material | Red inicial / nominal | Cambio de red (Bohr) |
|---|---:|---:|
| Si | 0.98 | -1.057e-04 |
| Si | 1.02 | -1.623e-04 |
| MgO | 0.98 | 2.032e-04 |
| MgO | 1.02 | -8.159e-05 |

Distintas celdas iniciales seleccionan distintos conjuntos congelados de ondas planas y rejillas FFT. Bajo deformación de la celda fijan cortes efectivos distintos, por lo que minimizan energías de base finita distintas. Las comparaciones de inicio de MgO solo con base congelada no cumplieron sus tolerancias de red estimadas originales en ambos cortes; los pequeños residuos del optimizador por sí solos no lo resuelven. El seguimiento reconstruye la base periódicamente y luego inicia ciclos de pulido con base nueva desde la geometría aceptada. Conserva las tolerancias originales y la opción por defecto solo con base congelada. N abajo es el intervalo de reconstrucción solicitado, en movimientos iónicos. [`tests/reference/relaxation/cell/rebuild-followup/validation.json`](tests/reference/relaxation/cell/rebuild-followup/validation.json).

| Material | Corte (Ha) | Diferencia entre inicios con base congelada (Bohr, absoluta) |
|---|---:|---:|
| Si | 30 | 5.435e-05 |
| Si | 40 | 2.223e-06 |
| MgO | 50 | 1.541e-04 |
| MgO | 60 | 1.307e-04 |

| Material | Corte (Ha) | N | Red inicial / nominal | Ciclos de pulido | Red relajada (Bohr) | Presión final reconstruida (Ha/Bohr^3) |
|---|---:|---:|---:|---:|---:|---:|
| MgO | 50 | 3 | 0.98 | 2 | 8.03693534348 | -3.300e-11 |
| MgO | 50 | 3 | 1.02 | 2 | 8.03693533091 | -9.214e-12 |
| MgO | 50 | 5 | 0.98 | 2 | 8.03693534985 | -4.507e-11 |
| MgO | 50 | 5 | 1.02 | 2 | 8.03693535277 | -5.059e-11 |
| Si | 30 | 3 | 0.98 | 2 | 10.33450308919 | 7.043e-11 |
| Si | 30 | 3 | 1.02 | 2 | 10.33450315744 | 1.087e-11 |
| Si | 30 | 5 | 0.98 | 2 | 10.33450310470 | 5.690e-11 |
| Si | 30 | 5 | 1.02 | 2 | 10.33450306434 | 9.212e-11 |

| Material | Corte (Ha) | N | Diferencia entre inicios con reconstrucción + pulido (Bohr, absoluta) |
|---|---:|---:|---:|
| MgO | 50 | 3 | 1.257e-08 |
| MgO | 50 | 5 | 2.919e-09 |
| Si | 30 | 3 | 6.825e-08 |
| Si | 30 | 5 | 4.036e-08 |

Mayor magnitud de la presión final reconstruida tras el pulido: 9.212e-11 Ha/Bohr^3 (tolerancia sin cambios 1e-07 Ha/Bohr^3). Esto verifica la relajación isótropa en las mallas desplazadas indicadas, no la relajación de tensor completo con preservación de toda la simetría en mallas desplazadas. No se afirma convergencia con el corte. No hay comparación con experimentos ni con otros códigos; comparación con QE pendiente. Véase [uso](docs/user/cell-relaxation.md) y [alcance de la validación](docs/validation/cell-relaxation.md).

### Ultrasuaves (USPP) y PAW: fuerzas y tensión frente a QE 7.6

QE 7.6 y BAANDI se ejecutan con los mismos archivos UPF (GBRV USPP, PSlibrary 1.0.0 PAW; PBE), con la misma celda, posiciones, cortes, rejillas FFT, número de bandas y smearing, y la misma malla k subyacente con la simetría cristalina desactivada en ambos lados: QE evaluó la malla completa y BAANDI usó el emparejamiento por inversión temporal cuando correspondía. Cada material se ejecuta con un átomo desplazado (d) y con el desplazamiento más una deformación fija que incluye cizalla (ds): 16 ejecuciones. Los signos de fuerza y tensión de QE se comprobaron con diferencias finitas de la propia energía de QE; la tensión de QE, positiva en compresión, se compara con el signo invertido. Umbrales: fuerzas 1e-04 Ha/Bohr, tensión 1e-05 Ha/Bohr^3. [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/summary.json); [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/README.md).

| Pseudopotencial | Material | diferencia máxima de fuerza d / ds (Ha/Bohr) | ídem, sin la fuerza media de BAANDI | diferencia máxima de tensión d / ds (Ha/Bohr^3) | estado |
|---|---|---|---|---|---|
| USPP (GBRV) | Si | 2.6e-07 / 1.0e-07 | 2.4e-07 / 4.9e-08 | 2.2e-09 / 1.2e-09 | aprobado |
| USPP (GBRV) | MgO | 8.3e-07 / 4.6e-07 | 2.6e-07 / 2.0e-07 | 1.1e-07 / 8.7e-08 | aprobado |
| USPP (GBRV) | GaN | 1.7e-06 / 2.4e-06 | 2.0e-07 / 1.1e-06 | 1.8e-08 / 6.2e-08 | aprobado |
| USPP (GBRV) | Fe (espín, Fermi-Dirac) | 1.9e-06 / 3.8e-06 | 1.8e-08 / 3.6e-08 | 3.1e-08 / 2.3e-08 | aprobado |
| PAW (PSL 1.0.0) | Si | 1.4e-06 / 1.9e-06 | 2.0e-07 / 1.4e-07 | 4.1e-08 / 4.0e-08 | aprobado |
| PAW (PSL 1.0.0) | MgO | 1.5e-07 / 1.3e-07 | 8.0e-08 / 8.6e-08 | 2.3e-08 / 3.2e-08 | aprobado |
| PAW (PSL 1.0.0) | GaN | 1.0e-06 / 7.8e-07 | 1.7e-07 / 2.1e-07 | 8.0e-08 / 1.3e-07 | aprobado |
| PAW (PSL 1.0.0) | Fe (espín, Fermi-Dirac) | 2.2e-05 / 2.3e-05 | 4.6e-07 / 4.5e-07 | 6.0e-08 / 4.8e-08 | aprobado |

El umbral de fuerza se aplica a la diferencia bruta. Las fuerzas de QE suman cero (mayor |sum F| 3e-18 Ha/Bohr), mientras que BAANDI informa las fuerzas analíticas brutas, cuya suma es la fuerza neta de la rejilla (egg-box); la columna sin la fuerza media muestra que esta es la mayor parte de la diferencia. Fe: el mismo estado ferromagnético en ambos códigos, momentos totales dentro de 5.6e-05 mu_B. Alcance: una celda por material, sin simetría cristalina, sin curva presión-volumen.

Se probó ABINIT 10.8.3 (instalado en el mismo servidor) como segundo código y no se pudo usar: rechaza los archivos UPF ultrasuaves y solo acepta archivos UPF2 de norma conservada, así que no puede leer los archivos que usan QE y BAANDI. No hay ningún número de ABINIT ni un conjunto de datos sustituto. [`tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit`](tests/reference/uspp-paw/s4c-oracles-2026-12-08/abinit).

Las energías absolutas PBE PAW no están validadas frente a QE: difieren entre +5.7e-04 y +3.4e-03 Ha por celda. Una explicación probable es la discretización de la malla radial del término de un centro PBE PAW de QE (DEF-BAANDI-003); esta causa no está establecida y no se demostró que ninguno de los dos códigos esté convergido en la malla. La diferencia es la misma en ambas geometrías hasta 2e-07 Ha y, en los casos probados, las fuerzas y la tensión concuerdan dentro de los umbrales anteriores. [`tests/reference/uspp-paw/def-baandi-003-2026-12-07`](tests/reference/uspp-paw/def-baandi-003-2026-12-07).

La relajación USPP/PAW requiere espín no polarizado, ocupaciones fijas y simetría desactivada. Por defecto se empieza de cero en cada paso. Se pueden reutilizar los orbitales del paso anterior. Se excluyen DFT+U, dispersión, solvatación, incrustación, base mixta, respuesta, RPA y cRPA. Con archivos NC solamente, no se admiten tensión ni relajación con doble malla. [`augmented_warm_start`](tests/reference/uspp-paw/relax-warm-2026-12-13/README.md) [`docs/decisions/0067-uspp-paw.md`](docs/decisions/0067-uspp-paw.md).

### Equivalencia de checkpoint/reinicio heredado v1 (fixtures sintéticos)

Driver: ruta histórica heredada/oráculo, checkpoint v1. Referencia: el motor BAANDI sin interrupciones en el mismo build. 162 comparaciones de reinicio en memoria y 18 comparaciones de reinicio con archivo binario conservan bit a bit la energía, la densidad, los orbitales, el historial científico de iteraciones y los certificados (excluidos los tiempos de reloj). Los fixtures cubren Gamma cúbico, cuatro puntos k y una celda oblicua de dos especies; Linear/Pulay/KerkerPulay; hilos solicitados [1, 4]. Los arranques en caliente con otro mezclador tienen una diferencia de energía máxima de 8.22e-15 Ha (aceptación: 1e-10 Ha). La restauración del entorno de ejecución/auditoría en pausa y el reinicio de la CLI entre procesos también pasan. Son resultados del v1 heredado, no evidencia de restauración de la auditoría v2 del entorno de ejecución. Son comprobaciones de autoequivalencia, no comparaciones con QE ni una promesa de reinicio entre builds. Véase [formato, comandos y límites](docs/checkpoint-format.md) y la [evidencia almacenada](tests/reference/checkpoint/results.json).

### SCF con autorreparación heredado: recuperación de presupuesto sin conexión

Driver: entorno de ejecución histórico heredado/oráculo (P11). Fixture sintético Gamma con dos iones; la referencia es una ejecución BAANDI nueva y certificada con un presupuesto de 1000 iteraciones en el mismo build (no QE). Las cuatro ejecuciones se repitieron dos veces; los resultados numéricos normalizados y todos los arrays finales de densidad/orbitales coinciden bit a bit en la repetición. La recuperación por reglas y por agente grabado también coincide bit a bit con la referencia. No se necesita red ni LLM.

| Brazo | Convergido | Iteraciones | Energía certificada (Ha) | Error frente a la referencia (Ha) | Aplicadas / rechazadas |
|---|---|---|---|---|---|
| reference | True | 30 | -4.684561184277879 | 0.0e+00 | 0 / 0 |
| baseline | False | 1 | — | — | 0 / 0 |
| rules | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 0 |
| agent | True | 30 | -4.684561184277879 | 0.0e+00 | 1 / 1 |

La aceptación es 1e-10 Ha; la petición inválida beta=1.1 se rechaza sin cambiar el estado. Esto prueba la reparación del presupuesto inicial y el control determinista, no la reparación de inestabilidades numéricas, una aceleración, valores por defecto generales de recuperación ni un estado fundamental global. No establece la recuperación de presupuesto en referencia; el entorno de ejecución de referencia rechaza la ampliación de presupuesto. [Reproducir e inspeccionar la procedencia](docs/demos/self-healing-scf.md#executed-p11e-demo) con `scripts/demo_self_healing.sh`.

### Checkpoint v2 de referencia: evidencia de continuación aparte

Estado del informe R8B almacenado: **BLOCKED** (2026-11-25T07:24:14.618837+00:00); estado de la fuente: implementación sin commit; ampliación de la propiedad del wrapper explain de v2 pendiente. Referencia: trayectoria BAANDI independiente sin interrupciones con el mismo fixture, build, conmutadores y número de ranks. Ninguna afirmación respecto a QE; ninguna afirmación de identidad bit a bit entre números de ranks. [`tests/reference/checkpoint/reference-v2-results.json`](tests/reference/checkpoint/reference-v2-results.json).

| Comprobación de continuación | Comparaciones idénticas bit a bit / comparaciones almacenadas | Casos de matriz convergidos | Casos adicionales |
|---|---:|---:|---:|
| Memoria | 32 / 32 | 27 | 5 |
| Archivo binario | 32 / 32 | 27 | 5 |

Fixtures sintéticos de Gamma, malla k desplazada y celda oblicua de dos especies; ranks [1, 3, 8], hilos 1; simulador colectivo determinista; ninguna ejecución MPI física. Suplemento electrónico: 4 casos FermiDirac, FixedSpin que pasan con 3 ranks simulados, presupuesto 2 mapas. Solo agotamiento a dos mapas. El fixture FD heredado de un electrón, más largo, rechaza una densidad XC mixta negativa antes de cualquier checkpoint; sin cambios de tolerancia ni de valores por defecto. Identidad de reinicio entre procesos: True; comprobación explain superada: False. La compuerta del workspace almacenada tiene 1 fallo: checkpoint_v2 cross-process explain invoca el decodificador heredado en inspect.rs tras haber decodificado la evidencia v2 con éxito.

El `restart` de referencia escribe un contenedor ResultExport y un acompañante de enrutamiento, no archivos de resultados normales ni otra continuación exacta. v2 no restaura el estado de auditoría del entorno de ejecución; el checkpoint tras una mutación de política no está soportado. Las importaciones v2 en caliente, la continuación con escalera gruesa/semilla externa y la captura exacta terminal siguen sin estar disponibles. Estas comprobaciones no establecen el transporte MPI físico, la identidad bit a bit entre números de ranks ni la compatibilidad entre builds. Véase [formato y límites actuales](docs/checkpoint-format.md).

### Entorno de ejecución de referencia: evidencia de observación y control

Referencia: driver de referencia simple del mismo build; fixtures sintéticos, sin referencia de QE. Alcance de ranks: los tests del motor usan ranks simulados 1/3; los tests de subprocesos de la CLI usan un rank. 16 / 16 registros de observación conservan la identidad, incluidas pausa/reanudación y verificación desactivada/activada; los recuentos incluyen registros por rank. El informe registra además 8 registros de reproducción de políticas y 4 registros de cancelación. [`tests/reference/runtime/generated/reference-results.json`](tests/reference/runtime/generated/reference-results.json).

Comparaciones con la línea base almacenadas (driver de referencia, no QE):

| Caso | Iteraciones | Diferencia de energía (Ha) | Densidad |
|---|---:|---:|---|
| gamma | 7 | 0.00e+00 | idéntica |
| k222s | 7 | 0.00e+00 | idéntica |
| k222 | 7 | 0.00e+00 | idéntica |

Línea base: `docs/performance/baseline-reference.json`, 3 repeticiones, 1 hilo. Los registros de políticas complejas conservan rechazos numéricos coincidentes además de resultados de identidad convergidos. Estado del endpoint de agente de la CLI: no disponible (Operation not permitted (os error 1)); los tests con pares de sockets son aparte. La recuperación por ampliación de presupuesto en referencia no está soportada; los registros de autorreparación almacenados rechazan la política de presupuesto heredada y no afirman ninguna recuperación. No se establece ningún tiempo MPI nativo ni reparación de inestabilidades numéricas. Esta evidencia del entorno de ejecución no establece la restauración de la auditoría v2 del entorno de ejecución. Véase el [contrato del entorno de ejecución](docs/design/reference-scf.md#runtime-control).

### Estructuras de Materials Project frente a Quantum ESPRESSO 7.6

Campaña: MPQE gen66 (estructuras de Materials Project frente a Quantum ESPRESSO 7.6); commit de BAANDI `fb419f49`, 2026-11-27. Referencia: Quantum ESPRESSO 7.6 ejecutado en dev08, QE con MPI de 8 ranks; pseudopotenciales PBE de norma conservada de PseudoDojo; una estructura por entrada de Materials Project (MPQE 01-30, 09 omitida). BAANDI se ejecutó con verificación, fuerzas y tensiones activadas; ejecuciones únicas. Procedencia: retransmitido desde dev08 /data/sig-dft/mpqe/RESULT-gen66.md; dev08 no era accesible desde el Mac cuando se escribió este archivo. Evidencia [`tests/reference/mpqe/gen66-summary.json`](tests/reference/mpqe/gen66-summary.json).

29 entradas, 40 filas comparadas, 40 verificadas, 0 marcadas, 0 fallos.

| Mayor diferencia absoluta en todas las filas | Valor | Entrada |
|---|---:|---|
| Energía libre por átomo (Ha) | 7.2e-06 | Au |
| Componente de fuerza (Ha/Bohr) | 5.5e-05 | Na4IrO4 |
| Componente de tensión (Ha/Bohr^3) | 2.8e-07 | |
| Energía de Fermi (eV) | 5.0e-05 | |
| Gap de banda (eV) | 5.5e-05 | |

![Wall time ratio per entry](docs/img/mpqe-wall-ratio.svg)

Los tiempos de reloj son informativos y solo comparan entradas con conjuntos k iguales (26 de 29; se excluyen 13 Ti2MnIr, 23 NaCl, 26 LiAlGe porque QE detecta un grupo de simetría menor con su propia tolerancia, de modo que los conjuntos k difieren). Totales: BAANDI 2335.2 s frente a QE 2004.8 s (x1.165). Desglose de BAANDI: verificación 179.1 s (QE no tiene), solo SCF unos 1995.7 s frente a electrons de QE 1875.4 s, fuerzas 48.1 s más tensiones 98.5 s frente a fuerzas más tensiones de QE 74.6 s. Los cocientes por entrada van de 0.82 a 1.95; BAANDI es más rápido para Si, B, Na4IrO4. Las entradas 02, 16, 17, 20, 21, 22, 27, 29 usaron una tolerancia de simetría de 1e-7 para coincidir con el conjunto k de QE. Límites: ejecuciones únicas, ejecuciones completas de BAANDI incluida la verificación frente a la disposición por defecto de QE, no la mejor configuración de QE; el objetivo de velocidad se juzga aparte con ejecuciones sin verificación frente a la mejor disposición de QE. Las estructuras y los pseudopotenciales son un conjunto de entradas de Materials Project, no una garantía general de precisión.

<a id="rpa-building-blocks-many-bands-dielectric-constant-correlation-energy"></a>
### Bloques de RPA: muchas bandas, constante dieléctrica, energía de correlación

Etapas R1 a R3 del [plan de RPA/cRPA](docs/roadmap/rpa-crpa-plan.md), cada una frente a una ejecución real de un código independiente en dev08 en condiciones idénticas (celda, archivo de pseudopotencial, corte, rejilla FFT, malla k, bandas). Las mallas y los cortes son parámetros para la comparación con el oráculo, no valores convergidos del material. Protocolos: [R1](tests/reference/response/r1/README.md), [R2](tests/reference/response/r2/README.md), [R3](tests/reference/response/r3/README.md).

**R1, autovalores NSCF con muchas bandas frente a Quantum ESPRESSO (PWSCF v.7.6)** (`pw.x` nscf, cg, `nbnd` = N_b + 8, se comparan las primeras N_b; se elimina un desplazamiento constante en el VBM del primer k). Criterio 2e-5 Ha. [`tests/reference/response/r1/dev08-2026-11-27/summary.json`](tests/reference/response/r1/dev08-2026-11-27/summary.json).

| Caso | puntos k | Bandas | Diferencia alineada máxima (Ha) | Desplazamiento (Ha) | Números de ondas planas | Estado |
|---|---:|---:|---:|---:|---|---|
| si2-444 | 64 | 400 | 2.32e-06 | -2.07e-06 | iguales en cada k | aprobado |
| si2-888 | 512 | 400 | 2.32e-06 | -2.07e-06 | iguales en cada k | aprobado |
| lif-222 | 8 | 40 | 8.05e-06 | +6.33e-06 | iguales en cada k | aprobado |
| aln-222 | 8 | 80 | 7.84e-06 | +7.25e-06 | iguales en cada k | aprobado |
| si2-skewed-222 | 8 | 60 | 2.34e-06 | +8.38e-08 | iguales en cada k | aprobado |

**R2, constante dieléctrica estática eps_inf (omega = 0, q -> 0, RPA) frente a Yambo 5.3.0 y ABINIT 10.8.3**. Yambo y ABINIT omiten el término de velocidad no local k+G = 0 en Gamma (Yambo toda la onda plana k+G = 0 de [V_NL, r], ABINIT su gradiente l = 1); BAANDI lo conserva porque forma parte del dH/dk exacto (prueba por diferencias finitas en k = 0, R2-GAMMA-VEL), por lo que la comparación equivalente usa el conmutador de velocidad de diagnóstico de BAANDI `no-g0-all` para Yambo y `no-g0` para ABINIT, y los valores por defecto `full` se dan como resultado de BAANDI. Criterio 0.5 % relativo, con y sin campos locales (LF), en cada componente diagonal. [`tests/reference/response/r2/dev08-2026-11-28/summary.json`](tests/reference/response/r2/dev08-2026-11-28/summary.json); primera ejecución con `full` frente a Yambo: [`tests/reference/response/r2/dev08-2026-11-27/summary.json`](tests/reference/response/r2/dev08-2026-11-27/summary.json).

| Caso | N_G | Bandas | eps_inf por defecto de BAANDI con LF / sin LF | `full` frente a Yambo (rel máx) | `no-g0-all` frente a Yambo (rel máx) | `no-g0` frente a ABINIT (rel máx) | Criterio equivalente |
|---|---:|---:|---|---:|---:|---:|---|
| si2-444 | 65 | 100 | 22.6813 / 24.8945 | 1.1e-05 | 8.0e-06 | no ejecutado | aprobado |
| c2-444 | 27 | 100 | 7.1525 / 7.4393 | 4.3e-05 | 6.9e-06 | no ejecutado | aprobado |
| lif-444 | 27 | 60 | 1.9988 / 2.0893 | 3.2e-03 | 1.9e-05 | 5.0e-05 | aprobado |
| aln-444 | 67 | 120 | 4.5744 / 4.5431 ; 4.9347 / 4.9010 | 5.2e-03 | 1.3e-05 | 1.4e-05 | aprobado |
| si2-888 | 65 | 100 | 13.4268 / 14.8668 | 1.8e-05 | no ejecutado | no ejecutado | aprobado (solo `full`) |

AlN: con LF xx = yy / zz ; sin LF xx = yy / zz. ABINIT no puede leer Si.pz-vbc.UPF y se ejecutó solo en LiF y AlN (su eps impreso a lo largo de un q pequeño, 4 a 5 cifras; el tensor de BAANDI proyectado en esa dirección). Las diferencias de `full` (LiF 3.2e-03, AlN 5.2e-03) se deben al tratamiento de Gamma de los oráculos en estas mallas gruesas (peso de Gamma 1/64, 1/48), no a un error de BAANDI; no se ajustó nada hacia los oráculos. Solo BAANDI: los ranks MPI 2/4/8 frente a 1 difieren como máximo en 6.2e-14 relativo, Chebyshev frente a bandas densas en 7.0e-10.

**R3, energía de correlación RPA (ACFDT) frente a ABINIT 10.8.3** (`gwrpacorr`, nfreqim 32; BAANDI `[rpa] response_sphere = "G"`, una esfera |G| para cada q con v = 4 pi/|q+G|^2, cada q de la malla en su imagen de la primera zona, el convenio de ABINIT). El término q = 0 se presenta aparte: los dos códigos tratan la singularidad de Coulomb de forma distinta (BAANDI: cabeza y alas k.p promediadas sobre direcciones; ABINIT: función auxiliar, `gw_icutcoul` 6; sus otras opciones 3/7/16 cambian el término q = 0 de Si como máximo en un 0.5 %). Criterio: suma en q finito dentro de 1 meV/átomo en cada corte equivalente. Aquí Si usa archivos de PseudoDojo (ABINIT no puede leer Si.pz-vbc). [`tests/reference/response/r3/dev08-2026-11-28/summary.json`](tests/reference/response/r3/dev08-2026-11-28/summary.json).

| Caso | E_cut^chi (Ha) | Bandas | E_c de BAANDI (Ha/celda) | E_c de ABINIT (Ha/celda) | Dif. de la suma en q finito (meV/átomo) | Mayor dif. en un solo q (meV/átomo) | Dif. del término q = 0 con peso 1/N_q (meV/átomo) | Criterio en q finito |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| si2-dojo-444 | 6 | 181 | -0.437579 | -0.429884 | -0.004 | 0.003 | -104.69 | aprobado |
| si2-dojo-444 | 8 | 283 | -0.445863 | -0.438168 | -0.006 | 0.003 | -104.69 | aprobado |
| si2-dojo-444 | 10 | 411 | -0.450043 | -0.442348 | -0.010 | 0.003 | -104.69 | aprobado |
| si2-dojo-444 | 12 | 537 | -0.452143 | -0.444447 | -0.014 | 0.004 | -104.69 | aprobado |
| lif-444 | 4 | 51 | -0.224771 | -0.224094 | -0.065 | 0.021 | -9.15 | aprobado |
| lif-444 | 5 | 59 | -0.251487 | -0.250803 | -0.062 | 0.025 | -9.25 | aprobado |
| lif-444 | 6 | 65 | -0.265058 | -0.264370 | -0.063 | 0.023 | -9.30 | aprobado |
| lif-444 | 8 | 113 | -0.340970 | -0.340265 | -0.063 | 0.021 | -9.53 | aprobado |
| c2-444 | 4 | 27 | -0.354100 | -0.349503 | +0.273 | 0.112 | -62.82 | aprobado |
| c2-444 | 5 | 51 | -0.430747 | -0.426086 | -0.005 | 0.011 | -63.42 | aprobado |
| c2-444 | 6 | 59 | -0.448918 | -0.444247 | +0.037 | 0.055 | -63.59 | aprobado |
| c2-444 | 8 | 65 | -0.456849 | -0.452174 | +0.010 | 0.004 | -63.61 | aprobado |

Por tanto, la E_c total difiere solo en el término q = 0 y en nada más. Es un convenio que desaparece con la malla: Si (PseudoDojo, 6 Ha, SCF en 4x4x4 en ambos códigos) en mallas q más finas:

| Malla q | N_q | E_c de BAANDI (Ha/celda) | E_c de ABINIT (Ha/celda) | Diferencia (meV/átomo) | Diferencia x N_q (Ha/celda) |
|---|---:|---:|---:|---:|---:|
| 4x4x4 | 64 | -0.437579 | -0.429884 | -104.7 | -0.492 |
| 6x6x6 | 216 | -0.436348 | -0.434740 | -21.9 | -0.347 |
| 8x8x8 | 512 | -0.436708 | -0.436060 | -8.8 | -0.332 |

![RPA q=0 convergence](docs/img/rpa-q0-convergence.svg)

Diferencia x N_q tiende a unos -0.33 Ha/celda, de modo que la diferencia restante cae como 1/N_q: un convenio puro de q = 0 (los términos q = 0 de ABINIT en 6x6x6 y 8x8x8 se infieren como el total menos la parte en q finito de BAANDI). La rejilla de frecuencias de ABINIT (nfreqim 16/32/64) cambia su E_c en menos de 0.001 meV/átomo (Si, 6 Ha). Solo BAANDI: los ranks MPI 2/4/8 frente a 1 dan E_c dentro de 1.0e-13 Ha (criterio 1e-09 Ha; Si.pz-vbc, 4 Ha, 4x4x4). Aún sin comprobar: valores con corte extrapolado, moléculas y casos con espín (puntos posteriores de R3). Convenios: [ADR 0052](docs/decisions/0052-nscf-band-checkpoint.md), [ADR 0054](docs/decisions/0054-response-chi0-conventions.md), [ADR 0055](docs/decisions/0055-rpa-acfdt-correlation.md).

### Embedding electrostático QM/MM y DFT-CES(2) (Track C, ADR 0064)

Driver: referencia (compilación release de producción mpi+mkl) (PR #39 integrada, commit `eed057fd`, más oráculos independientes de física/cube/átomos enlace en PR #46). Benchmark con pseudopotencial real: `H2O` en una caja cúbica de 12 Bohr, PBE (PseudoDojo NC-SR v0.4 PBE estándar (O.upf, H.upf; externos, no incluidos en el repositorio)), 80 Ry, rejilla FFT 72x72x72, Gamma, `standard_threshold_ha = 1e-11`, MPI `np=1` y `np=4`, paso de diferencias finitas centrales `dh = 2e-03` Bohr.

![Errores de validación de QM/MM y DFT-CES(2)](docs/img/qmmm-validation.svg)

| Suite / comprobación | Resultado medido | Criterio de aceptación | Estado |
|---|---|---|---|
| Suite A: PBE puro `H2O` sin embedding frente a `main` (`|dE|` / `max|dF|`) | 0.0e+00 Ha / 0.0e+00 Ha/Bohr; claves espurias `False` | `< 1e-12` / `False` | aprobado |
| Suite B: energía de embedding QM/MM de agua tipo TIP3P (`el_mm` / `ion_mm` / `total`) | +0.135185 / -0.147509 / -0.012325 Ha | desglose finito y aditivo | aprobado |
| Suite B: QM/MM MPI `np=1` frente a `np=4` (`|dE|` / `max|dF_qm|` / `max|dF_mm|`) | 6.18e-13 Ha / 1.30e-13 / 3.25e-15 Ha/Bohr | `< 1e-11` | aprobado |
| Suite B: fuerzas por diferencias finitas centrales QM/MM (QM `O_x` / MM difuminada `O_x` / MM puntual `H1_x`) | 7.04e-07 / 7.22e-09 / 5.72e-09 Ha/Bohr | `< 1e-6` Ha/Bohr | aprobado |
| Suite B: conservación global del momento `|sum F_qm + sum F_mm|` | 3.60e-05 Ha/Bohr (efecto egg-box de PBE puro en `main` 3.36e-05; cancelación >99.97% del acoplamiento de 0.1377 Ha/Bohr) | coincide con la línea base de egg-box | aprobado |
| Suite C: rejilla 3D DFT-CES(2) (`rho_mm.cube` + `v_pauli.cube`) desplazamiento de Pauli / total | `pauli_ha` = +0.004488 Ha (> 0) / total = -0.008383 Ha | `pauli_ha > 0` | aprobado |
| Suite C: DFT-CES(2) MPI `np=1` frente a `np=4` (`|dE|` / `max|dF_qm|` / `max|dPhi_cube|`) | 6.64e-13 Ha / 2.12e-13 Ha/Bohr / 3.18e-13 | `< 1e-11` / `< 1e-10` | aprobado |
| Suite C: fuerza QM `O_x` por FD centrales en DFT-CES(2) y media de `electrostatic_potential.cube` | 6.33e-07 Ha/Bohr; `|mean(phi_QM)|` = 2.42e-15 Ha/e | `< 1e-6` / `< 1e-11` | aprobado |
| L1–L3 y oráculos independientes (Lean 4 / unitarios / SCF / CLI / Python / PR #46) | 21 teoremas en Lean 4 (80 axiomas en total), 8 unitarios, 6 SCF, 4 CLI, 8 Python (+1 ASE opcional), 3 suites de oráculos (`SubtractiveQMMM |sum F|` = 2.22e-16) | todo aprobado, 0 `sorry` | aprobado |

Alcance y límites: verificación numérica interna (diferencias finitas centrales, paridad entre ranks MPI, demostraciones algebraicas en Lean 4 y oráculos independientes de física/cube/átomos enlace). Aún no hay comparación de energías frente a un código externo de QM/MM o DFT-CES ni frente a experimentos. Se rechaza en las rutas de solvatación, gran canónico, symmetry!=off, tensión y oráculo estricto. Véanse la [evidencia almacenada](tests/reference/embedding/validation.json) y el [ADR 0064](docs/decisions/0064-qmmm-dft-ces-and-subtractive-embedding-seam.md).

Otros resultados verificados: PBE (xcx) coincide con las formas cerradas publicadas a 2e-16 Ha y la ruta LDA no cambia bit a bit; el motor de puntos k en Gamma reproduce la densidad anterior bit a bit; la conversión de unidades mediante `uom` y las expresiones aritméticas en la entrada dejan la densidad del Si real idéntica bit a bit; las compuertas rápidas (`scripts/check.sh`) y los tests de regresión de Python pasan. Los resultados se añaden aquí tras cada implementación verificada.

<!-- translated-validation:end -->

## Filosofía de la arquitectura

- **La física antes que el rendimiento.** La corrección numérica y la coherencia física se establecen antes de optimizar; cada optimización se mide y se registra.
- **Convenios científicos explícitos.** Las unidades, los signos, los sistemas de coordenadas, las condiciones de contorno y las hipótesis numéricas están documentados.
- **Modularidad sin abstracción innecesaria.** Los componentes se pueden probar y sustituir de forma independiente.
- **Interoperabilidad sin dependencia.** El software externo, incluidos los agentes de IA, se conecta mediante interfaces bien definidas fuera del núcleo DFT.
- **Observable y controlable, pero nunca en silencio.** Todo lo que cambia un cálculo en curso es tipado, validado, aplicado en un punto seguro y registrado.
- **Reproducibilidad por diseño.** Los cálculos conservan los metadatos necesarios para entenderlos y reproducirlos.
- **Ninguna hipótesis física silenciosa.** Los estados electrónicos distintos, las aproximaciones y los límites de convergencia se hacen visibles.
- **De propósito general, no un código para silicio.** Los valores por defecto y los algoritmos se aceptan con evidencia de sistemas variados, no de un único benchmark.
- **Formatos abiertos primero.** Los resultados se escriben en formatos estándar y ampliamente legibles, y en los convenios de los códigos establecidos cuando existen.

## Implementación

BAANDI está escrito en **Rust**. El desarrollo y la validación se ejecutan en Apple Silicon, y la validación frente a Quantum ESPRESSO se ejecuta en un servidor Linux. El build por defecto es Rust puro; un backend opcional Intel MKL se selecciona en tiempo de compilación y no se redistribuye. La CPU sigue siendo la opción predeterminada y la referencia numérica.

La implementación se desarrolla de forma independiente. Los códigos establecidos sirven como referencias científicas para la validación; su código fuente no se copia, y los archivos de pseudopotenciales no forman parte del repositorio.

Las nuevas formulaciones físicas también se comprueban formalmente: Lean 4 con Mathlib demuestra identidades exactas (derivadas variacionales, positividad de operadores, conservación del momento, reglas de signo y de casos límite) para los modelos de solvatación implícita, gran canónico y de embedding multiescala, con un mapa que relaciona las hipótesis de cada demostración con el código Rust ([mapa de verificación formal](docs/research/extensible-dft/formal-verification-map.md)). Las demostraciones complementan, y nunca sustituyen, las comprobaciones numéricas por diferencias finitas y frente a códigos de referencia.

## Desarrollo asistido por IA

BAANDI se desarrolla mediante un flujo de trabajo asistido por IA con funciones definidas: las personas fijan los objetivos científicos, los criterios de validación y la dirección arquitectónica y dan la aprobación final; un agente de IA actúa como arquitecto y revisor; otros agentes de IA implementan tickets en ramas aisladas. Cada afirmación de finalización se comprueba ejecutando las compuertas (`scripts/check.sh`) e informando de los códigos de salida y los números reales. Los tickets, las decisiones (ADR), los registros de validación y los registros de ejecución de los agentes se guardan en el repositorio.

El código generado por IA se somete al mismo nivel de exigencia en corrección, reproducibilidad y validación científica que el código escrito por personas. El uso de IA no constituye evidencia de corrección numérica ni física.

BAANDI también se está construyendo para que lo manejen agentes, lo cual es una cuestión aparte: el entorno de ejecución controlable descrito arriba ofrece a los agentes una forma segura y auditable de operar cálculos.

## El nombre

**BAANDI** significa **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces. También se inspira en *bandi* (반디), la palabra coreana para luciérnaga: una luz pequeña puede revelar algo que de otro modo quedaría oculto. El nombre refleja la ambición de iluminar estados electrónicos y comportamientos de cálculo que los flujos de trabajo convencionales pasan por alto, y de conectar personas, agentes y métodos numéricos.

## Hoja de ruta

[Alcance integrado y evidencia](docs/roadmap/README.md) · `6f8811af`. El ensayo ciego VDD y Poisson–NEGF 3D completo de Kohn–Sham quedan fuera de esta versión.

### DFT de ondas planas y propiedades estructurales

- **Disponible:** SCF de ondas planas con pseudopotenciales de norma conservada, LDA/PBE, punto Γ y mallas k; espín colineal, ocupaciones de Fermi–Dirac, fuerzas, tensiones y relajaciones iónica y de celda en los casos documentados.
- NVE y NVT-CSVR de celda fija, reinicio en flujo y fonones armónicos disponibles. No están validadas las trayectorias físicas NVT largas, NPT ni la precisión magnética y metálica general.

### Base mixta PW+AO

- **Disponible:** SCF variacional conjunto PW+AO con `[mixed_basis]`: punto Γ y mallas k sin polarización de espín, ocupaciones fijas o de Fermi–Dirac, LDA/PBE y distribución de puntos k por MPI. [#60](https://github.com/chaeeundad/baandi/pull/60).
- **Disponible:** Fuerzas analíticas de Pulay y relajación iónica a celda fija con ocupaciones fijas. A diferencia de la proyección AO posterior al SCF, cambia la base del SCF.
- **Rendimiento por medir:** Hay datos de tamaño de base y precisión para H₂O y MgO. No se ha comprobado una reducción del tiempo a igual precisión.
- Rutas NC separadas admiten SCF de espín restringido en Γ, simetría no magnética, tensión y relajación de celda, checkpoint v2 y bandas/DOS/NSCF. Se excluyen respuesta y embedding. Algunos cálculos colineales con varios puntos k admiten momento libre y magnetización inicial por etiqueta de especie. [#255](https://github.com/chaeeundad/baandi/pull/255) · [ADR 0065](docs/decisions/0065-pw-ao-mixed-basis-solver-seam.md).

### Respuesta y correlación electrónicas

- **Disponible:** Bandas/DOS y proyección AO de estados de ondas planas; NSCF, respuesta dieléctrica, RPA y cRPA experimentales en los casos probados.
- SCF DFT+U de Dudarev disponible en sectores limitados. Queda pendiente una validación más amplia en materiales. [#59](https://github.com/chaeeundad/baandi/pull/59) / [#78](https://github.com/chaeeundad/baandi/issues/78).

### Solvatación y acoplamiento multiescala

- **Disponible:** Solvatación implícita, GC-DFT a potencial fijo, QM/MM electrostático, acoplamiento DFT-CES y QM/MLIP sustractivo, cada uno dentro de sus límites documentados.
- `baandi ces input.toml` — ASE, LAMMPS multirrango, sesiones persistentes y mallas en memoria experimentales. QM MPI colectivo solo para PW puro NC no magnético de geometría fija. [ADR 0068](docs/decisions/0068-rust-dft-ces-and-lammps-library-loading.md).
- Persiste la discrepancia en la humectabilidad de óxidos. Se planea explorar sistemáticamente los estados electrónicos. [#121](https://github.com/chaeeundad/baandi/issues/121) · [ESLE](docs/roadmap/esle.md).

### Entorno de ejecución y herramientas para agentes

- **Disponible:** Entrada TOML y comprobaciones previas, SCF de referencia observable, checkpoint de referencia v2, Python/ASE y MCP integrado en el host.
- Hay recetas para agentes, casos de evaluación de intenciones y un verificador. Queda pendiente una evaluación más amplia. [#196](https://github.com/chaeeundad/baandi/pull/196).

### Rendimiento y verificación

- **Disponible:** MPI en CPU y MKL opcional, comparaciones concretas con QE y comprobación en Lean de identidades matemáticas especificadas.
- **En curso:** Benchmarks de CPU a igual precisión y ampliación de la validación de referencia. La aceleración opcional por GPU está en desarrollo. [#163](https://github.com/chaeeundad/baandi/issues/163) · [Performance](docs/performance/README.md).

El orden es exploratorio y puede cambiar según la implementación y los requisitos científicos. Planes detallados: [docs/roadmap/](docs/roadmap/).

## Contribuir

BAANDI es un proyecto de software de investigación en fase temprana. El desarrollo es público: las issues y las pull requests están en GitHub. Empiece por [AGENTS.md](AGENTS.md) y [docs/INDEX.md](docs/INDEX.md) (orden de lectura, propiedad, formato de tickets, compuertas de verificación). Las contribuciones deben pasar `scripts/check.sh` y mantener honesta la evidencia de validación. Condiciones de contribución (GPL, los contribuidores conservan sus derechos de autor, firma DCO): [CONTRIBUTING.md](CONTRIBUTING.md).

## Licencia

BAANDI se distribuye bajo la Licencia Pública General de GNU, versión 3 o cualquier versión posterior (GPL-3.0-or-later).

BAANDI es un proyecto de código abierto de ciencia computacional de materiales destinado a apoyar la investigación científica y el desarrollo de software colaborativos. El uso académico y el comercial están permitidos según los términos de la GPL.

Las versiones anteriores publicadas bajo la Licencia MIT siguen disponibles bajo sus términos de licencia originales. Los componentes de terceros, los pseudopotenciales y las bibliotecas externas conservan sus respectivas licencias.

Texto completo de la licencia: [LICENSE](LICENSE). Aviso de copyright: [NOTICE](NOTICE). Aviso MIT anterior: [LICENSES/](LICENSES/).

---

*BAANDI: tendiendo puentes entre agentes e interfaces numéricas del funcional de la densidad, para explorar la materia más allá de un único estado electrónico.*
