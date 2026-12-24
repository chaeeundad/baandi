# Recipe: band structure and density of states

Inputs: [inputs/bands.toml](inputs/bands.toml) (`type = "bands"`),
[inputs/dos.toml](inputs/dos.toml) (`type = "dos"`). Both run a verified SCF, then
a fixed-density band solve. For nonmagnetic fixed-occupation single-rank runs,
`[task] type = "workflow"` (`[workflow]` or `baandi workflow INPUT --stages scf,bands,dos`)
shares one certified SCF across bands and DOS (see [example 20](../../../examples/20-workflow-bands-dos/)).

- `[bands]`: `preset = "fcc" | "bcc" | "sc"` for those primitive cells, else
  explicit `points = [{label = "Gamma", fractional = [0, 0, 0]}, ...]`
  (`break_before = true` starts a new segment); `points_per_segment`.
- `nbands`: at least occupied + 4; add bands to see more conduction states.
- `[dos]`: `dos_kgrid` (default twice the SCF grid), `sigma_ev`, `window_ev`.
- This recipe uses fixed occupations. Omit `[embedding]`. For USPP/PAW use
  unpolarized insulators with Davidson and symmetry off. See the [separate
  frozen-U scope](../../reference/agent-capabilities.md#electronic-scf) for collinear NC states.

Mistakes: a preset that does not match the cell (refused); exit 4 "unconverged
band residual" when the top computed band cuts a degenerate multiplet: change
`nbands` by a few or raise `max_iterations`.

Read: bands: `bands.csv`, `bands.json`, `bands.svg`, `bands.dat.gnu`, `EIGENVAL`,
stdout `VBM ... CBM ... sampled gap`; DOS: `dos.csv`, `dos.json`, `dos.svg`,
`DOSCAR`. Energies are relative to the VBM; no Fermi level is computed.
