<p align="center"><img src="docs/img/baandi-logo.webp" alt="BAANDI: Bridging Agents And Numerical Density-functional Interfaces" width="720"></p>

<p align="center"><a href="README.md">English</a> · <a href="README.ko.md">한국어</a> · <a href="README.ja.md">日本語</a> · <a href="README.zh.md">中文</a> · <b>Español</b> · <a href="README.pt.md">Português</a></p>

# BAANDI

**DFT de ondas planas para la investigación de materiales, orientado a la simulación multiescala en un solo código.**

*BAANDI* significa **B**ridging **A**gents **A**nd **N**umerical **D**ensity-functional **I**nterfaces.

BAANDI es un motor Kohn–Sham DFT experimental y de código abierto. El solver actual usa ondas planas. El programa multiescala incluye un solver conjunto de ondas planas y orbitales atómicos (planificado), solvatación implícita autoconsistente y DFT a potencial fijo (gran canónico), ya en main, el acoplamiento electrostático QM/MM y MLIP en desarrollo en una rama de investigación, e interfaces explícitas con herramientas especializadas. Personas, scripts y agentes de IA pueden ejecutar, observar, controlar y verificar cálculos mediante interfaces tipadas.

## ¿Por qué BAANDI?

Los flujos de trabajo DFT convencionales ejecutan el cálculo hasta el final y devuelven una estructura electrónica convergida para una configuración atómica. A este esquema le faltan tres cosas.

**La convergencia no es toda la historia.** Un SCF convergido no es necesariamente el estado electrónico de menor energía. Distintas condiciones iniciales pueden llevar a soluciones autoconsistentes distintas.

**Un cálculo es un proceso, no una llamada única.** Los SCF se estancan, oscilan o divergen, y hoy lo habitual es matar el trabajo y empezar de nuevo a mano. El estado de un cálculo en curso apenas se puede observar y no se puede modificar con seguridad.

**El DFT es cada vez más un componente.** Alimenta dinámica molecular, potenciales interatómicos de aprendizaje automático, entornos electroquímicos y modelos de solvente o de continuo, y los agentes de IA empiezan a manejarlo. Hacen falta interfaces físicamente coherentes y legibles por máquina.

El desarrollo sigue cuatro principios.

1. **Una base moderna de estructura electrónica.** Motor DFT de ondas planas modular en Rust, con separación clara entre modelos físicos, algoritmos numéricos y backends. La corrección y la reproducibilidad van antes que la optimización prematura, y no se relaja ninguna tolerancia para que pase un test.
2. **Exploración del paisaje de estados electrónicos.** Ir más allá de la suposición de que un solo SCF convergido basta: descubrir, comparar y seguir estados autoconsistentes distintos, incluidas soluciones metaestables, cuando el modelo físico lo permite. No se garantiza el mínimo global.
3. **Interfaces científicas listas para multiescala.** El [diseño de acoplamiento](docs/architecture/scientific-coupling.md) define cómo intercambiar estructuras, densidades, potenciales, energías y derivadas con otros métodos. La solvatación continua y el DFT a potencial fijo se implementaron primero (ADR 0061 y 0062, en main); el acoplamiento QM/MM electrostático y MLIP está en una rama de investigación; el solver conjunto de ondas planas y orbitales atómicos es otra línea de investigación.
4. **Un entorno de ejecución observable, controlable y nativo para agentes.** El núcleo numérico no conoce modelos de lenguaje, redes ni protocolos de herramientas. Encima se apilan el estado científico tipado, el control de ejecución (paso a paso, pausa/reanudación, checkpoints, flujo de eventos), la integración (Python/ASE, MLIP, solvers externos) y una capa MCP delgada. La ejecución paso a paso y por lotes mantienen la misma trayectoria numérica, solo el motor decide la convergencia y la verificación independiente de referencia está activada por defecto.

## Alcance actual de la implementación

- Base de ondas planas, condiciones periódicas, puntos k de Monkhorst–Pack, inversión temporal y reducción opcional por simetría espacial
- Pseudopotenciales de norma conservada (subconjunto de UPF v2), LDA y PBE
- Diagonalización de Davidson, mezcla de densidad Broyden/simple, verificación de punto fijo activada por defecto y auditoría de energía
- Multihilo determinista (mismo resultado con cualquier número de hilos), validación frente a Quantum ESPRESSO
- Fuerzas, tensiones, relajación iónica y de celda (BFGS, FIRE, L-BFGS precondicionado opcional), espín colineal y Fermi–Dirac (validación limitada), DFT-D3, bloques de RPA, solvatación implícita y DFT a potencial fijo

## Estado del desarrollo

BAANDI sigue siendo experimental y las conclusiones científicas requieren validación independiente. Las tablas por función, los límites y los resultados de validación están en el [README](README.md#what-baandi-can-do-today) en inglés (generado automáticamente) y en [docs/INDEX.md](docs/INDEX.md); no se duplican en las traducciones.

## Uso

Compilación y primera ejecución (detalles en [getting-started](docs/getting-started.md)):

```sh
cargo build --release -p dft-cli   # target/release/baandi
export PSEUDO_DIR=/absolute/path/outside/repository/pseudo
python3 examples/prepare.py 01-si-gamma-lda
input=target/tmp/examples/01-si-gamma-lda/input.toml
target/release/baandi validate "$input"
target/release/baandi run "$input" --output-dir results/si
```

No se distribuyen pseudopotenciales; obténgalos de la [biblioteca de QE](https://www.quantum-espresso.org/pseudopotentials/) o de [PseudoDojo](https://www.pseudo-dojo.org/). Los ejemplos 01–14 están en [examples/](examples/README.md).

## Resumen a 2026-11-30

- **Disponible hoy:** energía total, autovalores y densidad electrónica de sistemas periódicos aislantes, fuerzas y tensiones, relajación iónica a celda fija y relajación de celda, solvatación implícita y DFT a potencial fijo (sectores no polarizados compatibles), bandas/DOS, bloques de RPA.
- **En desarrollo:** acoplamiento QM/MM electrostático y MLIP (rama de investigación, no está en main), solver conjunto de ondas planas y orbitales atómicos, exploración de estados electrónicos.
- **Aún no disponible:** precisión validada en materiales magnéticos o metálicos, DFT+U, funcionales híbridos, dinámica molecular, fonones, GPU.
- **Relajación iónica:** el `precon_lbfgs` opcional (ADR 0058, Proposed) alcanzó 0,02 eV/Å con 0,23–0,67 veces las evaluaciones de BFGS en unos pocos casos de dev08. No es una afirmación general de aceleración.
