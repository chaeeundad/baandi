from pathlib import Path
import json,re,sys
p=Path(sys.argv[1]);s=(p/'logs/mpi-mocks.log').read_text();old=json.loads(Path('tests/reference/ces-qm-mpi/review/logs/mock-comparison.json').read_text())['candidate']
failures=re.findall(r'^    (mpi_\w+)\s*$',s,re.M)
def norm(s):
 s=re.sub(r'ces_cli\.rs:\d+:\d+','ces_cli.rs:LINE:COL',s);s=re.sub(r'\(\d+\)','(PID)',s);s=re.sub(r'\[main1:\d+\]','[main1:PID]',s);return ' '.join(s.split())
blocks={name:re.search(r'test '+re.escape(name)+r' \.\.\.(.*?)(?=\ntest |\nfailures:|\Z)',s,re.S).group(1) for name in old['failures']}
r=dict(exit_code=int((p/'logs/mpi-mocks.exit').read_text()),failures=failures,summary=re.search(r'test result: FAILED\. (\d+) passed; (\d+) failed;',s).group(0),failure_blocks=blocks,prior_candidate='7fc0ba79',same_failure_signatures=set(failures)==set(old['failures']) and all(norm(blocks[n])==norm(old['failure_blocks'][n]) for n in blocks))
(p/'mock-comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(r['summary'],r['same_failure_signatures']);assert r['same_failure_signatures'] and r['exit_code']==101
