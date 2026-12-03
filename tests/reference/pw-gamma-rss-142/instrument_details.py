#!/usr/bin/env python3
"""Author: Codex. Diagnostic-only markers/census on an isolated source copy."""
import pathlib,sys
root=pathlib.Path(sys.argv[1])
def marker(name):
 return f'eprintln!("RSS142_DETAIL {name} {{}}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());\n'
def edit(rel,changes):
 p=root/rel;s=p.read_text()
 for old,new in changes:
  assert s.count(old)==1,(rel,old,s.count(old));s=s.replace(old,new)
 p.write_text(s)
edit('crates/dft-engine/src/refscf/map.rs',[
 ('    let input_fields = cached_fields(state, comm, cell, functional, input, cache)?;',marker('map_fields')+'    let input_fields = cached_fields(state, comm, cell, functional, input, cache)?;'),
 ('    let initial_hx = if rmm.is_none() {',marker('map_kept_prepare')+'    let initial_hx = if rmm.is_none() {'),
 ('    let solve = if let Some(mut rmm) = rmm {',marker('map_davidson')+'    let solve = if let Some(mut rmm) = rmm {'),
 ('    let mut op_density = vec![0.; state.operator.plane_points()];',marker('map_density')+'    let mut op_density = vec![0.; state.operator.plane_points()];'),
 ('    let energy = audit(',marker('map_audit')+'    let energy = audit('),
 ('    Ok(Map {',marker('map_return')+'    Ok(Map {')])
edit('crates/dft-solvers/src/distributed_fft.rs',[
 ('    fn reserve_batch(&mut self, np: usize) {','''    fn reserve_batch(&mut self, np: usize) {
        let growing = self.direct.as_ref().map_or(self.send.len() < 2 * self.block * self.ranks * np, |d| d.input.len() < self.block * np);
        if growing {
            eprintln!("RSS142_BUFFER fft_growth block={} np={} ranks={} direct={} sticks_bytes={} middle_bytes={} slab_bytes={} target_batch_bytes={}", self.block,np,self.ranks,self.direct.is_some(),self.sticks.capacity()*16,self.middle.capacity()*16,self.slab.capacity()*16,2*self.block*self.ranks*np*16);
        }
''')])
edit('crates/dft-physics/src/distributed_real_gamma.rs',[
 ('        let pairs = capacity.div_ceil(2);\n        let local_len = fft.local_len();', '''        let pairs = capacity.div_ceil(2);
        let local_len = fft.local_len();
        eprintln!("RSS142_BUFFER hamiltonian rows={} bands={} projector_columns={} hbuf_bytes={} projector_bytes={} image_bytes={} projection_reduction_bytes={} mirror_bytes={}",n_loc,capacity,count,pairs*local_len*16,n_loc*count*8,n_loc*capacity*8,2*count*capacity*8,4*ranks*max_items*(capacity+pairs)*8);
''')])
edit('crates/dft-numerics/src/real.rs',[
 ('        let tiles = (0..long.div_ceil(PANEL))','''        eprintln!("RSS142_BUFFER gemm_tiles long={} short={} tiles={} tile_bytes={} packing_bytes={}",long,short,long.div_ceil(PANEL),long.div_ceil(PANEL)*short*short*8,short.div_ceil(4)*4*short*8);
        let tiles = (0..long.div_ceil(PANEL))''')])
print('Detailed map markers and allocation-size census inserted in diagnostic copy only.')
