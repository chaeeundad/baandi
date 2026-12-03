#!/usr/bin/env python3
"""Author: Codex. Align unmodified-binary records with external RSS samples."""
import argparse,json,pathlib
p=argparse.ArgumentParser();p.add_argument('directory',type=pathlib.Path);p.add_argument('label');a=p.parse_args();r=a.directory;label=a.label
d=json.loads((r/f'{label}.results.json').read_text());rss=json.loads((r/f'{label}.rss.json').read_text());events=[json.loads(s) for s in (r/f'{label}.progress.jsonl').read_text().splitlines()]
phase=next(e for e in events if e['event']=='phase' and e.get('phase')=='scf')
# Driver start_s is sampled immediately before Boundary.ready_state, which
# emits this first SCF phase event. Small boundary/progress overhead remains.
origin=phase['t']-d['reference_scf']['run']['start_s']-rss['epoch_start_ns']/1e9
intervals=[(origin+i['verification_start_s'],origin+i['verification_end_s']) for i in d['reference_scf']['iterations'] if i.get('verification_start_s') is not None]
samples=[s for s in rss['samples'] if 'VmRSS' in s and any(lo<=s['elapsed_s']<=hi for lo,hi in intervals)]
switch=d['scf']['switches']['BAANDI_REFSCF_MEMORY_TRIM'];assert switch['consulted']
report={'author':'Codex','label':label,'effective_memory_trim':switch,'binary_sha256':rss['binary_sha256'],'input_sha256':rss['input_sha256'],'process_exit_code':rss['exit_code'],'process_peak_rss_kib':rss['peak_rss_kib'],'wall_s':rss['wall_s'],'verification_intervals_process_s':intervals,'verification_sampled_peak':max(samples,key=lambda s:s['VmRSS']),'verified':d['verified'],'total_energy_ha':d['total_energy']['ha'],'limitations':['Verification alignment uses driver start_s and the first SCF progress event; includes small boundary/progress timing uncertainty. RSS sampling interval 0.1 s, so transient peaks may be missed.','Process wait4 high-water and sampled phase maximum use separate Linux accounting; neither is substituted for the other.']}
(r/f'{label}.verification-rss.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
