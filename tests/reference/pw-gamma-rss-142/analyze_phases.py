#!/usr/bin/env python3
"""Author: Codex. Diagnostic marker/RSS alignment; maxima are not additive."""
import argparse,json,pathlib,re
p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('label');a=p.parse_args();r=pathlib.Path(a.root);d=json.loads((r/'logs'/f'{a.label}.rss.json').read_text());text=(r/'logs'/f'{a.label}.stdout').read_text();start=d['epoch_start_ns'];marks=[(0.,'process_start')]+[( (int(ns)-start)/1e9,name) for name,ns in re.findall(r'^RSS142 (\w+) (\d+)$',text,re.M)];marks.sort();peaks={}
for s in d['samples']:
 phase=next((name for t,name in reversed(marks) if t<=s['elapsed_s']),'process_start')
 old=peaks.get(phase)
 if 'VmRSS' in s and (old is None or s['VmRSS']>old['rss_kib']):peaks[phase]={'rss_kib':s['VmRSS'],'elapsed_s':s['elapsed_s'],'hwm_kib':s.get('VmHWM'),'anon_kib':s.get('RssAnon'),'file_kib':s.get('RssFile')}
report={'author':'Codex','scope':d.get('scope',d.get('case')),'exit_code':d['exit_code'],'timed_out':d['timed_out'],'wall_s':d['wall_s'],'wait4_peak_rss_kib':d['peak_rss_kib'],'phase_peaks':peaks,'markers':marks,'sampling_interval_s':.1,'limitations':['Sampled phase maxima can miss transients; wait4 peak is independent. /proc VmHWM and wait4 may differ slightly in Linux accounting.','Diagnostic binary boundary logging; not a QE timing comparison. Phase maxima and component maxima must not be added as simultaneous peak.','Fixture provenance is identified in scope; diagnostic and production results remain separate.']}
(r/'logs'/f'{a.label}.phases.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
