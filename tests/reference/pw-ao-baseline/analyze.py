#!/usr/bin/env python3
"""Fail-closed qualification of recorded pure-PW / PW+AO runs. Author: Codex.

No runs are launched. No UPFs are read or imported. Measurement manifests must
come from an audited runner; condition declarations are checked for equality,
not inferred from arbitrary TOML expressions. See README.md for that boundary.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

PHYSICS_KEYS = ('geometry_sha256','upf_sha256','xc','kpoints','bands','occupations',
                'spin','total_moment','symmetry','fft_grid','start','verification')
PARALLEL_KEYS = ('model','ranks','threads','binding','host')


def finite(value, name, positive=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or (positive and value<=0):
        raise ValueError(f'{name}: finite {"positive " if positive else ""}number required')
    return value


def digest(value, digits, name):
    if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{'+str(digits)+'}',value):
        raise ValueError(name+': invalid digest')


def load_run(record, root, natoms, quantity, basis):
    if type(record.get('exit_code')) is not int or record['exit_code'] != 0:
        raise ValueError('run exit code is not integer zero')
    digest(record.get('source_sha'),40,'source_sha');digest(record.get('binary_sha256'),64,'binary_sha256')
    if not isinstance(record.get('command'),list) or not record['command'] or not all(isinstance(v,str) for v in record['command']):
        raise ValueError('exact command argv required')
    for key in ('input','result'):
        path=root/record[key]['path']; digest(record[key]['sha256'],64,key)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record[key]['sha256']:
            raise ValueError(key+': hash mismatch')
    data=json.loads((root/record['result']['path']).read_text())
    if (isinstance(data.get('mixed_basis'),dict)) != (basis=='pw+ao'):
        raise ValueError('result basis does not match arm label')
    if data.get('input_sha256') != record['input']['sha256']:
        raise ValueError('result belongs to a different input')
    if data.get('tool',{}).get('git_commit') != record['source_sha']:
        raise ValueError('result source SHA mismatch')
    if data.get('convergence',{}).get('converged') is not True or data.get('verified') is not True:
        raise ValueError('converged and independently verified result required')
    if record.get('includes_verification') is not True:
        raise ValueError('whole-run wall must include verification')
    wall=finite(record.get('wall_s'),'wall_s',positive=True)
    if quantity=='total_energy_ha':
        energy=data.get('total_energy',{}).get('ha')
        if energy is None: energy=data.get('energies',{}).get('total',{}).get('ha')
    else:
        energy=data.get('thermodynamics',{}).get('free_energy_ha')
    energy=finite(energy,quantity)
    if data.get('forces',{}).get('units')!='Ha/Bohr' or data.get('forces',{}).get('frame')!='cartesian_input_atom_order':
        raise ValueError('Cartesian input-order forces in Ha/Bohr required')
    force=data.get('forces',{}).get('values')
    if not isinstance(force,list) or len(force)!=natoms or any(not isinstance(v,list) or len(v)!=3 for v in force):
        raise ValueError('forces.values must have one Cartesian vector per atom')
    for v in force:
        for x in v: finite(x,'force')
    return dict(energy=energy,forces=force,wall_s=wall)


def analyze(doc, root):
    if doc.get('schema')!='pw-ao-baseline-1': raise ValueError('unsupported manifest schema')
    natoms=doc.get('natoms')
    if isinstance(natoms,bool) or not isinstance(natoms,int) or natoms<=0: raise ValueError('natoms must be positive integer')
    quantity=doc.get('energy_quantity')
    if quantity not in ('total_energy_ha','free_energy_ha'): raise ValueError('explicit energy_quantity required')
    gates=doc['gates'];et=finite(gates['energy_ha_per_atom'],'energy gate',True);ft=finite(gates['force_ha_per_bohr'],'force gate',True)
    if doc.get('reference_qualified') is not True or not isinstance(doc.get('reference_evidence'),str) or not doc['reference_evidence'].startswith('https://'):
        raise ValueError('separately qualified reference and evidence URL required')
    arms={k:doc[k] for k in ('reference','pw','mixed')}
    for name,arm in arms.items():
        for key in PHYSICS_KEYS:
            if key not in arm['conditions']: raise ValueError(name+': missing physical condition '+key)
        c=arm['conditions']
        if not isinstance(c['bands'],int) or isinstance(c['bands'],bool) or c['bands']<1:raise ValueError('positive band count required')
        if not isinstance(c['fft_grid'],list) or len(c['fft_grid'])!=3 or any(type(v)!=int or v<1 for v in c['fft_grid']):raise ValueError('invalid FFT grid')
        if not c['kpoints'] or not c['start'] or c['xc'] not in ('lda-pw','lda-pz','pbe') or c['spin'] not in ('unpolarized','collinear'):raise ValueError('incomplete physics declaration')
        if c['occupations'].get('mode') not in ('fixed','fermi_dirac'):raise ValueError('invalid occupation declaration')
        if c['occupations']['mode']=='fermi_dirac':
            finite(c['occupations'].get('width_ha'),'FD width',True)
            if quantity!='free_energy_ha':raise ValueError('FD comparisons require free energy, not internal energy')
        digest(c['geometry_sha256'],64,'geometry')
        if not isinstance(c['upf_sha256'],dict) or not c['upf_sha256']: raise ValueError('UPF hash map required')
        for v in c['upf_sha256'].values():digest(v,64,'UPF')
        if c['verification']!='fixed_point': raise ValueError('verification must remain enabled')
        for key in PARALLEL_KEYS:
            if key not in arm['parallel']:raise ValueError(name+': missing parallel condition '+key)
        if arm['parallel']['model'] not in ('one_core','threads','mpi'):raise ValueError('invalid parallel model')
        for key in ('ranks','threads'):
            v=arm['parallel'][key]
            if isinstance(v,bool) or not isinstance(v,int) or v<=0:raise ValueError('invalid '+key)
        ranks,threads=arm['parallel']['ranks'],arm['parallel']['threads']
        if (arm['parallel']['model']=='one_core' and (ranks,threads)!=(1,1)) or (arm['parallel']['model']=='threads' and ranks!=1) or (arm['parallel']['model']=='mpi' and threads!=1):raise ValueError('parallel model does not match rank/thread counts')
        if any(c[k]!=arms['reference']['conditions'][k] for k in PHYSICS_KEYS):raise ValueError(name+': physical conditions differ from reference')
    if arms['pw']['parallel']!=arms['mixed']['parallel']:raise ValueError('PW and mixed parallel configurations differ')
    if arms['pw'].get('basis')!='pw' or arms['mixed'].get('basis')!='pw+ao' or arms['reference'].get('basis')!='pw':raise ValueError('explicit basis arm labels required')
    identities={(r['source_sha'],r['binary_sha256']) for arm in arms.values() for r in arm['runs']}
    if len(identities)!=1:raise ValueError('baseline arms must use the same source and binary')
    reference_runs=arms['reference']['runs']
    if len(reference_runs)!=1:raise ValueError('one qualified reference result required')
    ref=load_run(reference_runs[0],root,natoms,quantity,'pw')
    output={'schema':'pw-ao-baseline-result-1','author':'Codex','status':'UNQUALIFIED','energy_quantity':quantity,'arms':{},'mixed_over_pw_wall_ratio':None,'limits':'Qualification against supplied reference evidence, not an independent cutoff-convergence proof. Conditions and external wall clocks are runner declarations; input/result hashes bind files but do not prove those declarations.'}
    qualified=True
    for name in ('pw','mixed'):
        records=arms[name]['runs']
        if len(records)<3:raise ValueError(name+': at least three measured samples required')
        paths=[str((root/r['result']['path']).resolve()) for r in records]
        if len(set(paths))!=len(paths):raise ValueError(name+': repeated result path is not an independent sample')
        runs=[load_run(r,root,natoms,quantity,arms[name]['basis']) for r in records]
        ee=max(abs(x['energy']-ref['energy'])/natoms for x in runs)
        fe=max(abs(v-w) for x in runs for a,b in zip(x['forces'],ref['forces']) for v,w in zip(a,b))
        passed=ee<=et and fe<=ft;qualified &= passed
        output['arms'][name]={'samples':len(runs),'energy_error_ha_per_atom':ee,'max_force_error_ha_per_bohr':fe,'accuracy_passed':passed,'median_wall_s':statistics.median(x['wall_s'] for x in runs)}
    if qualified:
        output['status']='QUALIFIED_AGAINST_SUPPLIED_REFERENCE'
        output['mixed_over_pw_wall_ratio']=output['arms']['mixed']['median_wall_s']/output['arms']['pw']['median_wall_s']
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    try: result=analyze(json.loads(args.manifest.read_text()),args.manifest.parent)
    except (ValueError,KeyError,TypeError,AttributeError,OSError,json.JSONDecodeError) as e:
        result={'schema':'pw-ao-baseline-result-1','status':'INVALID_EVIDENCE','reason':str(e),'mixed_over_pw_wall_ratio':None}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return 0 if result['status']=='QUALIFIED_AGAINST_SUPPLIED_REFERENCE' else 1

if __name__=='__main__': raise SystemExit(main())
