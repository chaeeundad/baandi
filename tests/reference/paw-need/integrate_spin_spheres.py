#!/usr/bin/env python3
"""Common-grid periodic Ni-sphere integrals; no projection/population analysis.

Use BAANDI's full-precision cube cell for both grids after checking QE's rounded
cube header. Integrate rho_up-rho_down in Bohr units, with a sharp radius and
voxel quadrature. Results are diagnostics, not grid-converged atomic moments.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from read_cube import read_cube, determinant


def inverse(a):
    d = determinant(a)
    return [[(a[(j+1)%3][(i+1)%3]*a[(j+2)%3][(i+2)%3]
              - a[(j+1)%3][(i+2)%3]*a[(j+2)%3][(i+1)%3])/d
             for j in range(3)] for i in range(3)]


def rowmul(v, a):
    return [sum(v[j]*a[j][i] for j in range(3)) for i in range(3)]


def sphere(values, dims, voxel, origin, center, radius):
    """Bound all image grid indices using reciprocal-vector norms, then wrap.

    The reciprocal bound enumerates every voxel inside the Cartesian sphere,
    including across the skew-cell periodic boundaries. Each periodic sample
    must occur at most once; fail if the chosen radius overlaps its images.
    """
    inv = inverse(voxel)
    t = rowmul([c-o for c,o in zip(center,origin)], inv)
    bounds = [radius*math.sqrt(sum(inv[j][i]**2 for j in range(3))) for i in range(3)]
    ranges = [range(math.ceil(x-b-1e-10), math.floor(x+b+1e-10)+1) for x,b in zip(t,bounds)]
    selected = set()
    for idx in itertools.product(*ranges):
        delta = rowmul([x-y for x,y in zip(idx,t)], voxel)
        if sum(x*x for x in delta) <= radius*radius:
            i,j,k = [x%n for x,n in zip(idx,dims)]
            flat=(i*dims[1]+j)*dims[2]+k
            if flat in selected:
                raise ValueError('Sphere overlaps a periodic image; choose a smaller radius')
            selected.add(flat)
    return math.fsum(values[i] for i in sorted(selected))*abs(determinant(voxel)), len(selected)


def compare(a_path,b_path):
    a,b=read_cube(a_path),read_cube(b_path)
    if a['dims'] != b['dims']:
        raise ValueError('Common grid dimensions required; no interpolation is performed')
    dims=a['dims']; cell=a['lattice_vectors_bohr']
    mismatch=max(abs(x-y) for ar,br in zip(cell,b['lattice_vectors_bohr']) for x,y in zip(ar,br))
    if mismatch>1e-4 or max(abs(x-y) for x,y in zip(a['origin_bohr'],b['origin_bohr']))>1e-6:
        raise ValueError('Cube geometry differs beyond header decimal precision')
    if len(a['atoms']) != len(b['atoms']): raise ValueError('Atom counts differ')
    inv=inverse(cell)
    for aa,bb in zip(a['atoms'],b['atoms']):
        if aa['atomic_number'] != bb['atomic_number']: raise ValueError('Atom ordering differs')
        f=rowmul([x-y for x,y in zip(aa['position_bohr'],bb['position_bohr'])],inv)
        delta=rowmul([x-round(x) for x in f],cell)
        if math.sqrt(sum(x*x for x in delta))>1e-4: raise ValueError('Periodic atom positions differ')
    voxel=[[x/n for x in row] for n,row in zip(dims,cell)]
    centers=[x['position_bohr'] for x in a['atoms'] if x['atomic_number']==28]
    if len(centers)!=2: raise ValueError('This NiO report expects two Ni sites')
    rows=[]
    for tenth in range(5,20):
        radius=tenth/10
        av=[sphere(a['values'],dims,voxel,a['origin_bohr'],c,radius) for c in centers]
        bv=[sphere(b['values'],dims,voxel,a['origin_bohr'],c,radius) for c in centers]
        rows.append({'radius_bohr':radius,'baandi_mu_b':[x[0] for x in av],
                     'qe_mu_b':[x[0] for x in bv],'sample_counts':[x[1] for x in av]})
    dv=abs(determinant(voxel))
    return {'author':'Codex','definition':'integral of rho_up-rho_down over periodic Ni-centered Cartesian spheres; shared voxel quadrature, no interpolation',
      'constraints':'BAANDI fixed total M=0; QE free total M. Diagnostic only, NOT a matched benchmark.',
      'primary_radius_bohr':1.5,'shape':dims,'cell_bohr':cell,'origin_bohr':a['origin_bohr'],
      'ni_centers_bohr':centers,'cube_header_cell_max_difference_bohr':mismatch,
      'processing':'QE cube coordinates rounded to 6 decimals; geometry checked then both fields sampled on the full-precision BAANDI cell. Raw density values unchanged.',
      'cube_sha256':{'baandi':hashlib.sha256(Path(a_path).read_bytes()).hexdigest(),'qe':hashlib.sha256(Path(b_path).read_bytes()).hexdigest()},
      'total_mu_b':{'baandi':math.fsum(a['values'])*dv,'qe':math.fsum(b['values'])*dv},
      'absolute_mu_b':{'baandi':math.fsum(map(abs,a['values']))*dv,'qe':math.fsum(map(abs,b['values']))*dv},
      'spheres':rows,'limits':'Sharp-sphere voxel integrals depend on radius and grid. Radius sweep is definition sensitivity, not an accuracy or performance gate. No same-constraint qualification.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baandi',type=Path);p.add_argument('qe',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.write_text(json.dumps(compare(args.baandi,args.qe),indent=2)+'\n')
