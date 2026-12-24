# Design Specification: PW+AO DFT+U Analytic Forces and Stress (Stage 4 — Held Pending #78)

- **Written by**: `gemini-ux` (Antigravity / implementation)
- **Status**: **Design specification only (NO code implemented)**. Implementation of Stage 4a/4b is held until pure-PW DFT+U derivative verification (**#78**, DFTU-2) lands and passes on `main`. On current `main` (`927b6ee8`), public `[mixed_basis]` request validation (`mixed_basis::validate_request`) rejects active-`U` force, stress, and relaxation requests via `derivative_ledger_with_hubbard(true)` and `mixed_basis::forces` has an explicit direct-call active-`U` guard; however, `mixed_basis::stress` currently lacks a direct-call active-`U` guard (tracked as a separate narrow defense-in-depth fix, not changed in this docs-only spec).
- **Related**: #103 (PW+AO tracking board), #78 (DFTU-2 pure-PW forces/stress prerequisite, currently `OPEN`), #174 (merged PW+AO DFT+U SCF), #175 (merged PW+AO stress and `vc-relax`), ADR 0065 (`0065-pw-ao-mixed-basis-solver-seam.md`), ADR 0066 (`0066-dft-plus-u.md`), ADR 0033 (derivative ledger).
- **Out of scope of this document**: active-`U` checkpoint/restart and collinear spin + DFT+U (separate stages).

---

## 1. Exact Variational Functional in the PW+AO Subspace

In merged `#174` (`crates/dft-engine/src/mixed_basis.rs`, `MixedBasisHubbard`), the Dudarev DFT+U energy is evaluated on the augmentation sphere $\mathcal{G}_{\mathrm{aug}}(\mathbf{k})$ using the PW+AO isometric embedding $Q(\mathbf{k}) = [\iota_{\mathrm{PW}},\, \iota_{\mathrm{comp}}\chi(\mathbf{k})]$ ($Q^\dagger Q = I_{N_{\mathrm{mixed}}}$):

$$
E_{\mathrm{tot}}[\{u_{nks}\}; \lambda] = E_{\mathrm{KS}}[\{Q_k u_{nks}\}; \lambda] + E_U[\{n^{Is}\}].
$$

For each Hubbard site $I$ with $U_{\mathrm{eff},I} = U_I - J_I \ge 0$ and spin channel $s$ (unpolarized: $n^{I\uparrow} = n^{I\downarrow} = n^I/2$, spin multiplicity $\sigma_s = 2$ for unpolarized, $1$ for collinear):

$$
E_U = \sum_I \frac{U_{\mathrm{eff},I}}{2} \sum_s \sigma_s \operatorname{Tr}\!\left[n^{Is}(I - n^{Is})\right], \qquad
V^{Is} = \frac{\partial E_U}{\partial (n^{Is})^T} = U_{\mathrm{eff},I}\!\left(\frac{1}{2} I - n^{Is}\right),
$$

with site occupation matrices built from the lifted PW+AO orbitals $|\psi_{nks}\rangle = Q_k |u_{nks}\rangle \in \mathcal{G}_{\mathrm{aug}}(\mathbf{k})$:

$$
n^{Is}_{mm'} = \sum_{\mathbf{k}} w_{\mathbf{k}} \sum_n f_{nks}\,
\langle \tilde{\phi}^I_m(\mathbf{k}) | \psi_{nks} \rangle
\langle \psi_{nks} | \tilde{\phi}^I_{m'}(\mathbf{k}) \rangle,
$$

where the projector matrix in the mixed basis is $P_{k,I} = Q_k^\dagger \tilde{\Phi}_{\mathrm{Hub},I}(\mathbf{k})$, so $\langle \tilde{\phi}^I_m(\mathbf{k}) | \psi_{nks} \rangle = \langle P_{k,I,m} | u_{nks} \rangle$.

The mixed-basis Kohn–Sham–Hubbard eigenproblem solved at SCF convergence is:

$$
\left(Q_k^\dagger \hat{H}_{\mathrm{KS}}(\mathbf{k}) Q_k + Q_k^\dagger \hat{V}_U(\mathbf{k}) Q_k\right) u_{nks} = \varepsilon_{nks} u_{nks},
\qquad
\hat{V}_U(\mathbf{k}) = \sum_{I} \tilde{\Phi}_{\mathrm{Hub},I}(\mathbf{k})\, V^{Is}\, \tilde{\Phi}_{\mathrm{Hub},I}(\mathbf{k})^\dagger.
$$

---

## 2. Exact Hellmann–Feynman Decomposition Under Parameter $\lambda \in \{\mathbf{R}_J, \varepsilon_{\alpha\beta}\}$

Let $\lambda$ denote either a Cartesian ionic coordinate $R_{J\alpha}$ (for forces $F_{J\alpha} = -\mathrm{d}E_{\mathrm{tot}}/\mathrm{d}R_{J\alpha}$, or $-\mathrm{d}F/\mathrm{d}R_{J\alpha}$ under Fermi–Dirac smearing) or a symmetric homogeneous strain component $\varepsilon_{\alpha\beta}$ (for stress $\sigma_{\alpha\beta} = \frac{1}{\Omega}\mathrm{d}E_{\mathrm{tot}}/\mathrm{d}\varepsilon_{\alpha\beta}$ at frozen Miller indices per ADR 0033 / `#175`).

At a converged SCF fixed point (where $u_{nks}^\dagger u_{n'ks} = \delta_{nn'}$ and the stationarity condition $\delta(E_{\mathrm{tot}} - TS - \sum_{nks} \varepsilon_{nks} f_{nks} u_{nks}^\dagger u_{nks})/\delta u_{nks}^\dagger = 0$ holds), the response $\partial u_{nks}/\partial\lambda$ cancels completely against the orthonormality constraint. Applying the chain rule to $E_U[\{n^{Is}\}]$ gives:

$$
\frac{\mathrm{d} E_U}{\mathrm{d}\lambda}\Big|_{\text{explicit}}
= \sum_I \sum_s \sigma_s \operatorname{Tr}\!\left[V^{Is}\, \frac{\partial n^{Is}}{\partial \lambda}\Big|_{u\,\text{fixed}}\right],
$$

where holding the mixed-basis coefficients $u_{nks}$ fixed differentiates **two distinct $\lambda$-dependent objects** in the overlap $c^{Is}_{nk,m} = \langle \tilde{\phi}^I_m(\mathbf{k}) | Q_k u_{nks} \rangle$:

1. **The Hubbard projector $\tilde{\phi}^I_m(\mathbf{k}; \lambda)$** (both direct atomic displacement/strain AND Löwdin orthogonalization response when `projector = "ortho-atomic"`), and
2. **The PW+AO embedding operator $Q_k(\lambda)$** (the **Hubbard–Pulay** contribution unique to PW+AO!).

Expanding $\partial c^{Is}_{nk,m} / \partial \lambda |_{u\,\text{fixed}}$ yields the exact total Hubbard derivative:

$$
\frac{\mathrm{d} E_U}{\mathrm{d}\lambda}\Big|_{u\,\text{fixed}}
= \underbrace{2\operatorname{Re}\sum_{\mathbf{k},s,n} w_{\mathbf{k}} \sigma_s f_{nks} \sum_I
  \left\langle \frac{\partial \tilde{\Phi}_{\mathrm{Hub},I}}{\partial \lambda} \,\middle|\, \psi_{nks} \right\rangle^\dagger
  V^{Is}
  \langle \tilde{\Phi}_{\mathrm{Hub},I} | \psi_{nks} \rangle}_{\text{(A) Hubbard projector derivative (displacement + Löwdin)}}
+ \underbrace{2\operatorname{Re}\sum_{\mathbf{k},s,n} w_{\mathbf{k}} \sigma_s f_{nks}
  \left\langle \frac{\partial Q_k}{\partial \lambda} u_{nks} \,\middle|\, \hat{V}_U(\mathbf{k}) \psi_{nks} \right\rangle}_{\text{(B) PW+AO Hubbard–Pulay contribution}}.
$$

Crucial structural checks:
- **Zero-AO / pure-PW reduction**: When $N_{\mathrm{AO}}^{\mathrm{eff}} = 0$, $Q_k = \iota_{\mathrm{PW}}$ is $\lambda$-independent ($\partial Q_k / \partial \lambda = 0$), so term **(B) vanishes identically** and term **(A)** reduces algebraically to the pure-PW DFTU-2 formula (#78); floating-point parity is gated numerically in Stage 4a/4b ($\le 10^{-11}$).
- **Combined Pulay view**: Notice that in existing PW+AO Pulay forces (`crates/dft-physics/src/mixed_basis.rs`, `pulay_forces_at_k` / `nonlocal_and_pulay_forces_at_k_distributed`) and Pulay stress (`pulay_stress_at_k`), the Pulay derivative is
  $$
  \frac{\partial E_{\mathrm{Pulay}}}{\partial\lambda}
  = 2\operatorname{Re}\sum_{\mathbf{k},s,n} w_{\mathbf{k}} \sigma_s f_{nks}
  \left\langle \frac{\partial Q_k}{\partial \lambda} u_{nks} \,\middle|\, \left(\hat{H}_{\mathrm{aug}}(\mathbf{k}) - \varepsilon_{nks}\right) \psi_{nks} \right\rangle.
  $$
  When Hubbard is active, the full augmentation-space Hamiltonian is $\hat{H}_{\mathrm{aug}}^{\mathrm{tot}}(\mathbf{k}) = \hat{H}_{\mathrm{KS}}(\mathbf{k}) + \hat{V}_U(\mathbf{k})$. Therefore term **(B)** is **literally** the addition of $\hat{V}_U(\mathbf{k})\psi_{nks}$ into the Pulay residual vector $(\hat{H}_{\mathrm{aug}}^{\mathrm{tot}} - \varepsilon_{nks})\psi_{nks}$! Computing it separately as `per_term.hubbard_pulay` (or explicitly inside `per_term.hubbard` + `per_term.pulay` with documented ledger accounting) guarantees the total force/stress satisfies exact Hellmann–Feynman stationarity without double counting.

---

## 3. Term-by-Term Specification

### 3.1 Term (A1): Raw Atomic-Orbital Projector Derivative $\partial \Phi_{\mathrm{ao}} / \partial \lambda$

In `dft_physics::hubbard::projectors::atomic_orbital_columns`, each column $\mu = (I, n_r, l, m)$ on $\mathcal{G}_{\mathrm{aug}}(\mathbf{k})$ has the form

$$
\Phi_{\mathrm{ao}}(\mathbf{q}, \mu) = \frac{1}{\sqrt{\Omega}}\, (-i)^l\, e^{-i \mathbf{q}\cdot\mathbf{R}_I}\, T_{I,n_r,l}(q)\, Y_{lm}(\hat{\mathbf{q}}),
\qquad \mathbf{q} = \mathbf{k} + \mathbf{G} \in \mathcal{G}_{\mathrm{aug}}(\mathbf{k}),
$$

with the exact ADR 0059 / ADR 0066 radial rule (`options.radial_even_rule`), real spherical harmonics, and no sphere renormalization.

1. **Ionic displacement ($\lambda = R_{J\alpha}$)**:
   - Only columns belonging to atom $I = J$ have nonzero derivative:
     $$
     \frac{\partial \Phi_{\mathrm{ao}}(\mathbf{q}, \mu)}{\partial R_{J\alpha}} = -i q_\alpha\, \Phi_{\mathrm{ao}}(\mathbf{q}, \mu)\, \delta_{IJ}.
     $$
   - Under `ProjectorKind::Atomic`, $\tilde{\Phi}_{\mathrm{Hub},I}$ is a column slice of $\Phi_{\mathrm{ao}}$, so $\partial \tilde{\Phi}_{\mathrm{Hub},I}/\partial R_{J\alpha}$ is nonzero only for $I = J$ and requires zero extra radial transforms.
2. **Homogeneous strain ($\lambda = \varepsilon_{\alpha\beta}$, frozen Miller indices)**:
   - Under $\mathbf{r}' = (I + \varepsilon)\mathbf{r}$, $\mathbf{q}' = (I + \varepsilon)^{-T}\mathbf{q}$ so $\partial q_\gamma / \partial \varepsilon_{\alpha\beta} = -\frac{1}{2}(q_\alpha \delta_{\beta\gamma} + q_\beta \delta_{\alpha\gamma})$ (symmetrized), $\mathbf{q}\cdot\mathbf{R}_I = 2\pi(\mathbf{k}+\mathbf{G}_{\mathrm{Miller}})\cdot\mathbf{x}_I$ is **strain-invariant** (phase factor $e^{-i\mathbf{q}\cdot\mathbf{R}_I}$ has zero strain derivative!), and $\partial \Omega^{-1/2}/\partial\varepsilon_{\alpha\beta} = -\frac{1}{2}\delta_{\alpha\beta}\Omega^{-1/2}$.
   - Therefore:
     $$
     \frac{\partial \Phi_{\mathrm{ao}}(\mathbf{q}, \mu)}{\partial \varepsilon_{\alpha\beta}}
     = -\frac{1}{2}\delta_{\alpha\beta}\,\Phi_{\mathrm{ao}}(\mathbf{q}, \mu)
     + \frac{1}{\sqrt{\Omega}}(-i)^l e^{-i\mathbf{q}\cdot\mathbf{R}_I}
       \sum_\gamma \frac{\partial q_\gamma}{\partial \varepsilon_{\alpha\beta}}
       \left[\frac{\partial T_{I,n_r,l}(q)}{\partial q}\frac{q_\gamma}{q} Y_{lm}(\hat{\mathbf{q}})
           + T_{I,n_r,l}(q)\frac{\partial Y_{lm}(\hat{\mathbf{q}})}{\partial q_\gamma}\right].
     $$
   - The radial slope $\partial T/\partial q$ and real-harmonic gradient $\partial Y_{lm}/\partial q_\gamma$ MUST reuse the exact same validated primitives implemented in `#78` (pure-PW DFTU-2) and `#175` (`mixed_basis::pulay_stress_at_k`) to avoid duplicate derivative conventions.

### 3.2 Term (A2): Löwdin Orthogonalization Derivative (`ProjectorKind::OrthoAtomic`)

For `ortho-atomic`, the full atomic-orbital set across **all atoms** in the cell is orthonormalized per $\mathbf{k}$-point:

$$
O(\mathbf{k}) = \Phi_{\mathrm{ao}}(\mathbf{k})^\dagger \Phi_{\mathrm{ao}}(\mathbf{k}), \qquad
X(\mathbf{k}) = O(\mathbf{k})^{-1/2} = W \operatorname{diag}(s_a^{-1}) W^\dagger, \qquad
\tilde{\Phi}_{\mathrm{ao}}(\mathbf{k}) = \Phi_{\mathrm{ao}}(\mathbf{k})\, X(\mathbf{k}),
$$

where $O W = W \operatorname{diag}(\lambda_a)$ with $s_a = \sqrt{\lambda_a} > 0$. By ADR 0066 §2, `ortho-atomic` fails closed whenever $\lambda_{\min}(O) \le 10^{-10}$.

Differentiating $\tilde{\Phi}_{\mathrm{ao}} = \Phi_{\mathrm{ao}} X$ gives two pieces:

$$
\frac{\partial \tilde{\Phi}_{\mathrm{ao}}}{\partial \lambda}
= \frac{\partial \Phi_{\mathrm{ao}}}{\partial \lambda}\, X + \Phi_{\mathrm{ao}}\, \frac{\partial X}{\partial \lambda}.
$$

Because $O(\mathbf{k})$ depends on **every** atom's position $\mathbf{R}_J$ (even non-Hubbard atoms included in the full AO manifold!), $\partial \tilde{\Phi}_{\mathrm{Hub},I}/\partial R_{J\alpha}$ is **generally nonzero for $J \ne I$**, so moving a ligand atom $J$ exerts a real Hubbard force through the overlap matrix $O$!

Differentiating $X O X = I$ (equivalently $X^{-2} = O$) in the eigenbasis $W$ of $O$ yields the exact closed-form spectral formula (ADR 0066 §7):

$$
\left[W^\dagger \frac{\partial X}{\partial \lambda} W\right]_{ab}
= -\,\frac{\left[W^\dagger (\partial O / \partial \lambda) W\right]_{ab}}{s_a s_b (s_a + s_b)},
\qquad
\frac{\partial O}{\partial \lambda}
= \left(\frac{\partial \Phi_{\mathrm{ao}}}{\partial \lambda}\right)^\dagger \Phi_{\mathrm{ao}}
+ \Phi_{\mathrm{ao}}^\dagger \left(\frac{\partial \Phi_{\mathrm{ao}}}{\partial \lambda}\right).
$$

**Implementation & conditioning contract**:
- Compute $\partial O / \partial \lambda$ in the augmentation sphere $\mathcal{G}_{\mathrm{aug}}(\mathbf{k})$ (with MPI row-split over `aug_range` followed by a single small $N_{\mathrm{ao}} \times N_{\mathrm{ao}}$ `tree_sum_f64`).
- Explicitly Hermitize $\partial O / \partial \lambda$ and assert anti-Hermitian defect $\le 10^{-10} \|\partial O\|_F$.
- Because $\lambda_{\min}(O) > 10^{-10}$ implies $s_a \ge 10^{-5}$ and $s_a s_b (s_a + s_b) \ge 2 \times 10^{-15}$, the denominator is strictly bounded away from zero; reject fail-closed if $\min_a s_a \le 10^{-5}$ or any entry is non-finite.
- **Real-trace adjoint contraction (full AO manifold, non-Hermitian $A_k$)**:
  Keep the orthogonalized overlap vectors $c_{nks} = \tilde{\Phi}_{\mathrm{ao}}(\mathbf{k})^\dagger |\psi_{nks}\rangle = X_k \Phi_{\mathrm{ao}}(\mathbf{k})^\dagger |\psi_{nks}\rangle \in \mathbb{C}^{N_{\mathrm{ao}}}$ on the **full AO manifold**, and embed the site-block Hubbard potential $V^s = \bigoplus_I V^{Is}$ as a Hermitian $N_{\mathrm{ao}} \times N_{\mathrm{ao}}$ matrix padded with **zeros outside the Hubbard orbital indices**. Define
  $$
  A_k = \sum_{s,n} \sigma_s f_{nks}\, c_{nks}\, (V^s c_{nks})^\dagger = \sum_s \sigma_s N_k^s V^s \in \mathbb{C}^{N_{\mathrm{ao}} \times N_{\mathrm{ao}}},
  \qquad
  N_k^s = \sum_n f_{nks}\, c_{nks} c_{nks}^\dagger.
  $$
  Because $N_k^s$ and $V^s$ are Hermitian matrices that **do not commute in general** (e.g., whenever Hubbard orbitals overlap non-Hubbard ligands, across multiple $\mathbf{k}$-points where $N_k^s$ differs from the $\mathbf{k}$-summed $n^{Is}$, or across multi-site cells), **$A_k$ is NOT Hermitian in general**: $A_k^\dagger = \sum_s \sigma_s V^s N_k^s \ne A_k$.

  Using $\Phi_{\mathrm{ao}}(\mathbf{k})^\dagger |\psi_{nks}\rangle = X_k^{-1} c_{nks}$, the Löwdin differential is $\mathrm{d}c_{nks}\big|_{\text{Löwdin}} = (\mathrm{d}X_k) X_k^{-1} c_{nks}$, so the Löwdin energy differential starts from the exact real trace:
  $$
  \mathrm{d}E_U^{\text{Löwdin}}
  = \sum_{\mathbf{k}} w_{\mathbf{k}}\, 2\operatorname{Re}\sum_{s,n} \sigma_s f_{nks}\, c_{nks}^\dagger V^s (\mathrm{d}X_k) X_k^{-1} c_{nks}
  = \sum_{\mathbf{k}} w_{\mathbf{k}}\, 2\operatorname{Re}\operatorname{Tr}\!\left[(X_k^{-1} A_k)\, \mathrm{d}X_k\right].
  $$
  Since $\mathrm{d}X_k = (\mathrm{d}X_k)^\dagger$ is Hermitian, $2\operatorname{Re}\operatorname{Tr}[B\,\mathrm{d}X_k] = \operatorname{Tr}[(B + B^\dagger)\,\mathrm{d}X_k] = 2\operatorname{Tr}[\operatorname{Herm}(B)\,\mathrm{d}X_k]$, which replaces the invalid anticommutator $\frac{1}{2}(X_k^{-1} A_k + A_k X_k^{-1})$ with the exact Hermitian part:
  $$
  \operatorname{Herm}(X_k^{-1} A_k) = \frac{1}{2}\left(X_k^{-1} A_k + A_k^\dagger X_k^{-1}\right).
  $$
  Substituting the symmetric spectral kernel $[W_k^\dagger (\mathrm{d}X_k) W_k]_{ab} = -[W_k^\dagger (\mathrm{d}O_k) W_k]_{ab} / (s_a s_b (s_a + s_b))$ yields:
  $$
  \frac{\partial E_U^{\text{Löwdin}}}{\partial \lambda}
  = 2 \sum_{\mathbf{k}} w_{\mathbf{k}} \operatorname{Tr}\!\left[M_k\, \frac{\partial O_k}{\partial \lambda}\right]
  = 4\operatorname{Re}\sum_{\mathbf{k}} w_{\mathbf{k}} \operatorname{Tr}\!\left[\left(\Phi_{\mathrm{ao}}(\mathbf{k})\, M_k\right)^\dagger \frac{\partial \Phi_{\mathrm{ao}}(\mathbf{k})}{\partial \lambda}\right],
  $$
  where the Hermitian Lyapunov / Sylvester weight matrix $M_k = W_k \tilde{M}_k W_k^\dagger = M_k^\dagger$ with
  $$
  (\tilde{M}_k)_{ab}
  = -\,\frac{\left[W_k^\dagger \operatorname{Herm}(X_k^{-1} A_k)\, W_k\right]_{ab}}{s_a s_b (s_a + s_b)}
  = -\,\frac{\left[W_k^\dagger \left(X_k^{-1} A_k + A_k^\dagger X_k^{-1}\right) W_k\right]_{ab}}{2\, s_a s_b (s_a + s_b)}
  $$
  is formed **ONCE per k-point** (independent of atom index $J$ and strain $(\alpha,\beta)$!), reducing the Löwdin force/stress work across all atoms to a single contraction with $\partial O_k/\partial\lambda$ or $\partial \Phi_{\mathrm{ao}}/\partial \lambda$.

  **Sign, orientation, and negative-result notes**:
  - **Force vs. energy-derivative sign**: The expressions above give the **energy derivative** $+\partial E_U^{\text{Löwdin}}/\partial\lambda$. Atomic forces carry the opposite sign, $F_{J\alpha}^{\text{Löwdin}} = -\,\partial E_U^{\text{Löwdin}}/\partial R_{J\alpha}$, while frozen-Miller stress carries $+1/\Omega$, $\sigma_{\alpha\beta}^{\text{Löwdin}} = +\frac{1}{\Omega}\,\partial E_U^{\text{Löwdin}}/\partial \varepsilon_{\alpha\beta}$.
  - **Why the old anticommutator fails (retained negative result)**: Using $\frac{1}{2}(X_k^{-1} A_k + A_k X_k^{-1})$ inside the real trace drops the Hermitian commutator error $\operatorname{Herm}(X_k^{-1} A_k) - \operatorname{Herm}\!\left(\frac{1}{2}(X_k^{-1} A_k + A_k X_k^{-1})\right) = \frac{1}{4}[X_k^{-1},\, A_k - A_k^\dagger] = \frac{1}{4}\sum_s \sigma_s [X_k^{-1},\, [N_k^s, V^s]]$, which is generically nonzero whenever $[N_k^s, V^s] \ne 0$ and $O_k$ has distinct eigenvalues. Flipping the product orientation to $\operatorname{Herm}(A_k X_k^{-1}) = \frac{1}{2}(A_k X_k^{-1} + X_k^{-1} A_k^\dagger)$ doubles this error.
  - **Numerical cross-check (pure-stdlib Python; direct spectral vs. corrected adjoint vs. 3-step central FD $\delta \in \{10^{-3}, 5\times 10^{-4}, 2.5\times 10^{-4}\}$)**:
    1. *Minimal two-orbital counterexample* ($N_{\mathrm{ao}} = 2$: 1 Hubbard orbital $U_{\mathrm{eff}} = 0.18\text{ Ha}$ + 1 non-Hubbard ligand with unequal AO norms and complex overlap under ligand displacement $R_1$, $N_k = 1$, $\sigma_s = 2$): $\|A_k - A_k^\dagger\|_F = 1.493 \times 10^{-2}$ even though $[N_k^s, V^s]_{\mathrm{Hub}} = 0$ on the $1\times 1$ Hubbard block; direct spectral $\partial E_U^{\text{Löwdin}}/\partial R_1 = -5.687888973933443 \times 10^{-4}$ agrees with both corrected adjoint forms ($2\operatorname{Tr}[M_k\partial O_k]$ and $4\operatorname{Re}\operatorname{Tr}[(\Phi_{\mathrm{ao}}M_k)^\dagger\partial\Phi_{\mathrm{ao}}]$) to $\le 3.3 \times 10^{-19}$ and with central FD to $1.09 \times 10^{-10} \to 2.73 \times 10^{-11} \to 6.84 \times 10^{-12}$ ($O(\delta^2)$ ratios $3.999, 3.987$; full $A1+A2$ energy derivative $-3.898078459666609 \times 10^{-3}$ and force $F_1 = +3.898078459666609 \times 10^{-3}$ match central FD with ratios $4.000, 4.001$). **Retained negative result**: the old anticommutator yields $-5.030150825867892 \times 10^{-4}$ (systematic error $+6.577 \times 10^{-5}$, $11.6\%$), and the flipped orientation $\operatorname{Herm}(A_k X_k^{-1})$ yields $-4.372412677802329 \times 10^{-4}$ (error $+1.315 \times 10^{-4}$, exactly $2\times$).
    2. *Genuinely complex noncommuting multi-$\mathbf{k}$ collinear case* ($N_G = 8$, $N_{\mathrm{ao}} = 5$: 3-orbital Hubbard block $U_{\mathrm{eff}} = 0.22\text{ Ha}$ + 2 ligands, 2 $\mathbf{k}$-points $w = [0.35, 0.65]$, 2 spins $\sigma_s = 1$, 2 fractionally occupied bands per $(\mathbf{k},s)$, complex $\Phi_{\mathrm{ao}}$ with $\|[N_k^s, V^s]_{\mathrm{Hub}}\|_F = 2.217 \times 10^{-2}$ and $\|A_k - A_k^\dagger\|_F = 3.597 \times 10^{-2}$): direct spectral $\partial E_U^{\text{Löwdin}}/\partial\lambda = +6.254159997624622 \times 10^{-3}$ matches both corrected adjoint forms to $\le 1.5 \times 10^{-17}$ and central FD to $2.42 \times 10^{-8} \to 6.04 \times 10^{-9} \to 1.51 \times 10^{-9}$ (exact $O(\delta^2)$ ratios $4.000, 4.000$; full $A1+A2$ derivative $+4.551937572654867 \times 10^{-3}$ and force $F = -4.551937572654867 \times 10^{-3}$ match central FD with ratios $4.000, 4.000$). **Retained negative result**: the old anticommutator yields $+5.836593126783629 \times 10^{-3}$ (systematic error $-4.176 \times 10^{-4}$, $6.7\%$), and flipped $\operatorname{Herm}(A_k X_k^{-1})$ yields $+5.419026255942615 \times 10^{-3}$ (error $-8.351 \times 10^{-4}$, $2\times$).

### 3.3 Term (B): PW+AO Hubbard–Pulay Contribution

In PW+AO, $Q_k(\lambda) = [\iota_{\mathrm{PW}},\, \iota_{\mathrm{comp}}\chi(\mathbf{k}; \lambda)]$ depends on $\lambda$ exclusively through the complement block $\chi(\mathbf{k}; \lambda) = \tilde{\Phi}_{\mathrm{comp}}(\mathbf{k}; \lambda) X_{\mathrm{orth}}(\mathbf{k}; \lambda)$ (`crates/dft-physics/src/mixed_basis.rs`).

For any lifted state $|\psi_{nks}\rangle = Q_k |u_{nks}\rangle$, the Hubbard potential acts on $|\psi_{nks}\rangle$ in $\mathcal{G}_{\mathrm{aug}}(\mathbf{k})$ as:

$$
|\eta_{nks}\rangle \equiv \hat{V}_U(\mathbf{k}) |\psi_{nks}\rangle
= \sum_I \tilde{\Phi}_{\mathrm{Hub},I}(\mathbf{k})\, V^{Is}\, \langle \tilde{\Phi}_{\mathrm{Hub},I}(\mathbf{k}) | \psi_{nks} \rangle.
$$

Because $\partial Q_k / \partial \lambda = [0,\, \iota_{\mathrm{comp}}\,\partial\chi/\partial\lambda]$, the Hubbard–Pulay contribution depends **only on the complement rows** $\mathcal{G}_{\mathrm{comp}}(\mathbf{k})$ of $|\eta_{nks}\rangle$:

$$
\frac{\partial E_U^{\text{Pulay}}}{\partial \lambda}
= 2\operatorname{Re}\sum_{\mathbf{k},s,n} w_{\mathbf{k}} \sigma_s f_{nks}
\left\langle \frac{\partial \chi(\mathbf{k})}{\partial \lambda}\, u_{nks}^{\mathrm{AO}} \,\middle|\, \eta_{nks}^{\mathrm{comp}} \right\rangle.
$$

Expanding $\partial \chi / \partial \lambda$ with the exact same canonical-orthonormalization / Daleckii–Krein derivative machinery already verified in `#171` (forces) and `#175` (stress):
- **Untruncated case (`TruncationForcePolicy::FailClosed`, no dropped AO modes)**:
  Since $\chi^\dagger \chi = I_{N_{\mathrm{AO}}^{\mathrm{eff}}}$ and $\operatorname{span}(\tilde{\Phi}_{\mathrm{comp}}) = \operatorname{span}(\chi)$ (so $(I - \chi\chi^\dagger)\tilde{\Phi}_{\mathrm{comp}} = 0$), splitting $\partial\chi/\partial\lambda = (I - \chi\chi^\dagger)(\partial\chi/\partial\lambda) + \chi\chi^\dagger(\partial\chi/\partial\lambda)$ gives:
  $$
  \frac{\partial \chi}{\partial \lambda}
  = (I - \chi\chi^\dagger)\frac{\partial \tilde{\Phi}_{\mathrm{comp}}}{\partial \lambda} X_{\mathrm{orth}}
  + \chi\,\Omega_{\mathrm{gauge}}(\lambda),
  \qquad
  \Omega_{\mathrm{gauge}}(\lambda) \equiv \chi^\dagger \frac{\partial \chi}{\partial \lambda}.
  $$
  Differentiating the orthonormality constraint $\chi^\dagger \chi = I$ yields $\mathrm{d}(\chi^\dagger \chi) = (\mathrm{d}\chi)^\dagger \chi + \chi^\dagger (\mathrm{d}\chi) = 0$, so
  $$
  \Omega_{\mathrm{gauge}}^\dagger = \left(\frac{\partial \chi}{\partial \lambda}\right)^\dagger \chi = -\,\chi^\dagger \frac{\partial \chi}{\partial \lambda} = -\,\Omega_{\mathrm{gauge}},
  $$
  proving that $\Omega_{\mathrm{gauge}} = \chi^\dagger (\partial\chi/\partial\lambda)$ is strictly **skew-Hermitian (anti-Hermitian)** for every smooth choice of $X_{\mathrm{orth}}(\lambda)$. Expanding $\chi = \tilde{\Phi}_{\mathrm{comp}} X_{\mathrm{orth}}$ with $\tilde{S} = \tilde{\Phi}_{\mathrm{comp}}^\dagger \tilde{\Phi}_{\mathrm{comp}}$ ($X_{\mathrm{orth}}^\dagger \tilde{S} X_{\mathrm{orth}} = I$) shows $\Omega_{\mathrm{gauge}} = X_{\mathrm{orth}}^\dagger \tilde{\Phi}_{\mathrm{comp}}^\dagger (\partial\tilde{\Phi}_{\mathrm{comp}}/\partial\lambda) X_{\mathrm{orth}} + X_{\mathrm{orth}}^\dagger \tilde{S} (\partial X_{\mathrm{orth}}/\partial\lambda)$: here the **Hermitian** term $-\frac{1}{2} X_{\mathrm{orth}}^\dagger (\partial \tilde{S}/\partial\lambda) X_{\mathrm{orth}}$ (which is **not** an anti-Hermitian generator) is the Hermitian part of $X_{\mathrm{orth}}^\dagger \tilde{S} (\partial X_{\mathrm{orth}}/\partial\lambda)$ that cancels the $+\frac{1}{2} X_{\mathrm{orth}}^\dagger (\partial \tilde{S}/\partial\lambda) X_{\mathrm{orth}}$ Hermitian part of $\chi^\dagger (\partial\tilde{\Phi}_{\mathrm{comp}}/\partial\lambda) X_{\mathrm{orth}}$, leaving $\Omega_{\mathrm{gauge}}$ purely skew-Hermitian.

  This skew-Hermitian gauge term $\chi \Omega_{\mathrm{gauge}}$ cancels identically whenever the Pulay residual satisfies $\chi^\dagger r^{\mathrm{comp}} = 0$. By SCF stationarity $Q_k^\dagger (\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon_{nks} I) Q_k u_{nks} = 0$, including $\hat{V}_U$ in the total Pulay residual $r_{nks} = (\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon_{nks} I) \psi_{nks}$ is **sufficient** to guarantee $\chi^\dagger r_{nks}^{\mathrm{comp}} = 0$ and exact first-order gauge cancellation $2\operatorname{Re}\langle \iota_{\mathrm{comp}}\chi \Omega_{\mathrm{gauge}} u_{nks}^{\mathrm{AO}} \mid r_{nks} \rangle = 0$ for every skew-Hermitian $\Omega_{\mathrm{gauge}}$ and every eigenstate.
  > **Critical subtlety**: Omitting $\hat{V}_U$ leaves the KS-only residual with $\chi^\dagger r_{\mathrm{KS}}^{\mathrm{comp}} = -\chi^\dagger (\hat{V}_U \psi_{nks})^{\mathrm{comp}}$. While this gauge contribution can still vanish in special/degenerate cases (e.g., $\hat{V}_U = 0$, $u_{nks}^{\mathrm{AO}} = 0$, or collinear real scaling $\chi^\dagger (\hat{V}_U \psi_{nks})^{\mathrm{comp}} = \alpha u_{nks}^{\mathrm{AO}}$ with $\alpha \in \mathbb{R}$, since $u^\dagger A^\dagger u \in i\mathbb{R}$ for every $A = -A^\dagger$), it **breaks gauge invariance** whenever $\chi^\dagger (\hat{V}_U \psi_{nks})^{\mathrm{comp}} \notin \mathbb{R}\,u_{nks}^{\mathrm{AO}}$. Therefore, $(\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon_{nks} I) \psi_{nks}$ MUST be passed into the Pulay projector contraction (or equivalently, if split, the Hubbard–Pulay contraction must retain the full $\chi\,\Omega_{\mathrm{gauge}} = \chi\chi^\dagger(\partial\chi/\partial\lambda)$ term so the $\chi$-parallel gauge contribution of $\hat{V}_U \psi$ cancels the $\chi$-parallel residual of $(\hat{H}_{\mathrm{KS}} - \varepsilon)\psi$ identically).
- **Truncated case (`TruncationForcePolicy::ExactDaleckiiKrein`)**:
  The exact Daleckii–Krein derivative of the retained subspace projector $P_+ = \chi\chi^\dagger$ similarly uses the full residual vector $r_{nks} = (\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon_{nks}) \psi_{nks}$ (which is orthogonal to $\operatorname{span}(Q_k)$ at SCF convergence: $Q_k^\dagger r_{nks} = 0$!).
- **Single-pass integration**: Passing $r_{nks} = (\hat{H}_{\mathrm{KS}} + \hat{V}_U - \varepsilon_{nks})\psi_{nks}$ directly into the existing Pulay force (`pulay_forces_from_contractions` / `nonlocal_and_pulay_forces_at_k_distributed`) and Pulay stress (`pulay_stress_at_k`) contractions automatically captures **both** KS–Pulay and Hubbard–Pulay in **one exact pass**, for both untruncated and `ExactDaleckiiKrein` policies, and preserves exact gauge invariance!

---

## 4. Staged Implementation Plan & Pre-Registered Gates (Strictly After #78)

1. **Prerequisite (#78) & current `main` (`927b6ee8`) guard boundary**: Pure-PW DFTU-2 forces and stress (`atomic` and `ortho-atomic`, Lean proofs, QE 7.6 comparison) must be verified and merged on `main` before Stage 4a/4b implementation begins. Current `main` guard status (distinguished from the Stage 4 implementation hold):
   - **Enforced on current `main`**: `crates/dft-engine/src/mixed_basis.rs::validate_request` rejects active-`U` forces and stress on the public `refscf::api::solve` / CLI route via `derivative_ledger_with_hubbard(true)`, and `crates/dft-engine/src/mixed_basis.rs::forces` also enforces an explicit direct-call active-`U` guard.
   - **Known gap on current `main` (separate narrow guard PR)**: `crates/dft-engine/src/mixed_basis.rs::stress` currently lacks an explicit direct-call active-`U` rejection guard (so calling `dft_engine::stress::{stress, frozen_stress}` directly on a converged active-`U` mixed-basis state bypasses `validate_request`, since neither `stress::preconditions` nor `forces::validate` currently checks `hubbard`). Adding that narrow direct-call guard and regression test is tracked as a separate defense-in-depth fix independent of the Stage 4a/4b implementation hold.
2. **Stage 4a PR — PW+AO Hubbard Forces ONLY** (separate from stress/`vc-relax`):
   - Wire `V_U psi` into the PW+AO Pulay force residual (`nonlocal_and_pulay_forces_at_k_distributed` and serial `pulay_forces_at_k`).
   - Add PW+AO Hubbard projector force evaluator reusing `#78`'s validated `atomic` and `ortho-atomic` Löwdin force kernels on $\mathcal{G}_{\mathrm{aug}}(\mathbf{k})$ (with MPI distribution over `aug_range`).
   - **Pre-registered gates (Stage 4a)**:
     - **$U = 0$ inactive-path regression gate**: `[hubbard]` with `u_ev = 0.0` takes the inactive-Hubbard guard path (verified numerically against runs without `[hubbard]`, rather than assumed bit-identical from algebra alone).
     - **Active-$U$ two-step central FD**: on a low-symmetry multi-atom cell (both `atomic` and `ortho-atomic`, and with both `FailClosed` and `ExactDaleckiiKrein` truncation policies), analytic force matches central finite differences at $\delta = 10^{-3}$ and $5 \times 10^{-4}$ Bohr to $\le 10^{-6}$ Ha/Bohr with second-order $O(\delta^2)$ error scaling, maintaining identical electronic/Hubbard state.
     - **Zero-AO exact reduction**: PW+AO with `species = []` matches `#78` pure-PW DFT+U forces at equal cutoff to $\le 10^{-11}$ Ha/Bohr.
     - **Newton's 3rd law**: $|\sum_I \mathbf{F}_I| \le 10^{-11}$ Ha/Bohr for both `atomic` and `ortho-atomic` (verifying that moving ligand atoms cancels the site forces through $\partial O/\partial \mathbf{R}_J$).
     - **MPI parity**: real Open MPI `np=1` vs `np=2` agreement $\le 10^{-11}$ Ha/Bohr.
     - **Independent oracle**: QE 7.6 DFT+U force comparison on a real oxide (e.g., displaced MgO/NiO or non-magnetic oxide cell matching `#78` / `#174`) within ADR 0066 gate ($\le 10^{-4}$ Ha/Bohr).
     - **Keep active-$U$ stress/`vc-relax` rejected** in Stage 4a!
3. **Stage 4b PR — PW+AO Hubbard Stress & `vc-relax` (SEPARATE PR after Stage 4a)**:
   - Wire `V_U psi` into `pulay_stress_at_k` and reuse `#78`'s validated `atomic` and `ortho-atomic` Hubbard stress kernels on $\mathcal{G}_{\mathrm{aug}}(\mathbf{k})$ under frozen-Miller strain.
   - **Pre-registered gates (Stage 4b)**:
     - **$U = 0$ inactive-path regression gate** on stress tensor (verified numerically against runs without `[hubbard]`, not assumed bit-identical from algebra alone).
     - **Active-$U$ two-step central FD**: frozen-Miller strain FD at $\epsilon = 10^{-4}$ and $5 \times 10^{-5}$ for both diagonal and shear components (both `atomic` and `ortho-atomic`) matching analytic stress to $\le 10^{-7}$ Ha/Bohr$^3$.
     - **Zero-AO exact reduction** against `#78` pure-PW DFT+U stress ($\le 10^{-11}$ Ha/Bohr$^3$).
     - **Independent QE 7.6 DFT+U stress comparison** within ADR 0066 gate ($\le 10^{-5}$ Ha/Bohr$^3$).
     - **CLI `vc-relax` smoke test** with active $U$ showing cell update, basis rebuild, and stress reduction.

---

## 5. Mathematical Assumptions & Formal Verification Correspondence (For Future Stage 4a/4b Lean Items)

When Stage 4a/4b is implemented, the following algebraic identities are candidates for Lean 4 formalization (with floating-point, MPI, and real-material fidelity always submitted as separate numerical verification):
1. **Stationarity & gauge cancellation (sufficient condition vs. exact per-state characterization)**:
   - **1a. Sufficient condition**: Given $Q^\dagger Q = I$ and SCF stationarity $Q^\dagger (H_{\mathrm{KS}} + V_U - \varepsilon I) Q u = 0$, setting $r = (H_{\mathrm{KS}} + V_U - \varepsilon I) Q u$ implies $\chi^\dagger r^{\mathrm{comp}} = 0$, which is **sufficient** to guarantee $2\operatorname{Re}\langle \iota_{\mathrm{comp}}\chi A u_{\mathrm{AO}} \mid r \rangle = 0$ for every anti-Hermitian gauge generator $A = -A^\dagger$ ($\partial\chi/\partial\lambda = \chi A$) and every state $u$.
   - **1b. Exact per-state characterization & counterexamples to a naive `iff`**: For a fixed state with $u_{\mathrm{AO}} \ne 0$ and candidate residual $\tilde{r}$, $\bigl(\forall A = -A^\dagger,\; 2\operatorname{Re}\langle \iota_{\mathrm{comp}}\chi A u_{\mathrm{AO}} \mid \tilde{r} \rangle = 0\bigr) \iff \exists\alpha \in \mathbb{R},\; \chi^\dagger \tilde{r}^{\mathrm{comp}} = \alpha u_{\mathrm{AO}}$ (since $2\operatorname{Re}(x^\dagger A^\dagger y) = -2\operatorname{Re}\operatorname{Tr}(A\,y x^\dagger) = 0$ for all $A = -A^\dagger$ iff $y x^\dagger$ is Hermitian). In particular, omitting $V_U$ ($\tilde{r} = (H_{\mathrm{KS}} - \varepsilon I)Qu$) still gives zero in degenerate or collinear counterexamples — e.g., $V_U = 0$, $\dim(\chi)=0$, $u_{\mathrm{AO}} = 0$, $\chi^\dagger(V_U \psi)^{\mathrm{comp}} = 0$, or Hermitian $V_U = \alpha\,\iota_{\mathrm{comp}}\chi\chi^\dagger\iota_{\mathrm{comp}}^\dagger$ with $\alpha \in \mathbb{R}\setminus\{0\}$ (where $\chi^\dagger \tilde{r}^{\mathrm{comp}} = -\alpha u_{\mathrm{AO}} \in \mathbb{R}\,u_{\mathrm{AO}}$) — as well as under specific generators $A$ or multi-band cancellation, but breaks gauge invariance whenever $\chi^\dagger (V_U \psi)^{\mathrm{comp}} \notin \mathbb{R}\,u_{\mathrm{AO}}$.
2. **Löwdin derivative & real-trace adjoint identity**: For Hermitian positive-definite $O(\lambda) = W \operatorname{diag}(s_a^2) W^\dagger$ ($s_a > 0$), $X = O^{-1/2}$ satisfies $\partial X / \partial \lambda = -W \left[(W^\dagger (\partial O/\partial\lambda) W)_{ab} / (s_a s_b (s_a + s_b))\right] W^\dagger$ (inherited from `#78` / ADR 0066), and for any (not necessarily Hermitian) matrix $A_k \in \mathbb{C}^{N_{\mathrm{ao}} \times N_{\mathrm{ao}}}$, $2\operatorname{Re}\operatorname{Tr}[(X_k^{-1} A_k)\,\mathrm{d}X_k] = 2\operatorname{Tr}[M_k\,\mathrm{d}O_k]$ with $M_k = -W [(W^\dagger \operatorname{Herm}(X_k^{-1} A_k) W)_{ab} / (s_a s_b (s_a + s_b))] W^\dagger$ and $\operatorname{Herm}(X_k^{-1} A_k) = \frac{1}{2}(X_k^{-1} A_k + A_k^\dagger X_k^{-1})$.
3. **Zero-AO reduction**: When $\operatorname{dim}(\chi) = 0$, $\partial Q/\partial \lambda = 0$, so the PW+AO Hubbard–Pulay term vanishes identically.
