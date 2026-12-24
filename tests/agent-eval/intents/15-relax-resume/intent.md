어제 돌리던 Si8 이온 이완 계산이 큐 시간 제한 때문에 중간에 끊겼어요. 처음부터 다시 하지 말고 끊긴 지점부터 이어서 하고 싶습니다. 원래 입력은 아래와 같아요.

```toml
[structure]
name = "Displaced Si8"
lattice_unit = "angstrom"
lattice = [[5.43, 0.0, 0.0], [0.0, 5.43, 0.0], [0.0, 0.0, 5.43]]
coordinates = "fractional"
atoms = """
Si  0.002  0     0
Si  0      0.5   0.5
Si  0.5    0     0.5
Si  0.5    0.5   0
Si  0.25   0.25  0.25
Si  0.25   0.75  0.75
Si  0.75   0.25  0.75
Si  0.75   0.75  0.25
"""

[pseudopotentials]
Si = "/absolute/path/to/pseudo/Si.pz-vbc.UPF"

[basis]
ecutwfc_ry = 30.0
kpoints = [[0.0, 0.0, 0.0]]

[xc]
functional = "lda-pz"

[output]
directory = "si8-relax"
forces = true

[relax]
mode = "ions"
method = "bfgs"
max_steps = 40
force_tol_ha_bohr = 1e-3

[task]
type = "relax"
```
