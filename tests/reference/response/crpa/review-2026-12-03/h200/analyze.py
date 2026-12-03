import json,sys,statistics
from pathlib import Path
rows=json.loads(Path(sys.argv[1]).read_text());summary=[]
for case in ['si','srvo3']:
 for ranks in [1,2]:
  group=[x for x in rows if x['case']==case and x['ranks']==ranks]
  if not group: continue
  item=dict(case=case,ranks=ranks,completed=len(group),all_success=all(x['exit_code']==0 for x in group),all_outputs_exact=all(x.get('exact_output_identity',False) for x in group),arms={})
  for arm in ['baseline','candidate']:
   selected=[x for x in group if x['arm']==arm and x['index']>=2 and x['exit_code']==0]
   if not selected: continue
   vals=[x['elapsed_seconds'] for x in selected]
   stats=lambda v:dict(median=statistics.median(v),minimum=min(v),maximum=max(v))
   item['arms'][arm]=dict(samples=len(vals),launcher_seconds=stats(vals),rank_peak_rss_kib={str(rank):stats([int(x['rank_metrics'][f'rank-{rank}.time'].split()[0]) for x in selected]) for rank in range(ranks)})
  warm=[x['elapsed_seconds'] for x in group if x['index']<2 and x['exit_code']==0]
  item['baseline_AA_seconds']=warm
  summary.append(item)
print(json.dumps(dict(results=summary,scope='H200 pure-Rust MPI observations; shared-host load recorded per run; rank RSS maxima are not summed. No GPU or dev08 performance qualification.'),indent=2))
