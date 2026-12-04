from pathlib import Path
import json,re
r=Path.home()/'test/cq167/review/logs'
names=['mpi_rank1_md_callback_error_terminates_all_ranks_without_deadlock','mpi_rank1_script_dir_chdir_failure_aborts_before_lammps_init']
rows={}
for source in ('main','candidate'):
 text=(r/f'{source}-mpi-mocks.log').read_text()
 failures=re.findall(r'^    (mpi_\w+)\s*$',text,re.M)
 blocks={name:re.search(r'test '+re.escape(name)+r' \.\.\.(.*?)(?=\ntest |\nfailures:|\Z)',text,re.S) for name in names}
 blocks={name:(m.group(1) if m else '') for name,m in blocks.items()}
 summary=re.search(r'test result: FAILED\. (\d+) passed; (\d+) failed;',text)
 rows[source]=dict(exit_code=int((r/f'{source}-mpi-mocks.exit').read_text()),failures=failures,summary=summary.group(0) if summary else None,callback_allreduce_error='MPI_Allreduce(i64)' in blocks[names[0]],chdir_root_success_assertion='rank 0 must exit non-zero when rank 1 fails script_dir chdir' in blocks[names[1]],failure_blocks=blocks,new_script_test_passed=('test mpi_script_body_mismatch_fails_on_all_ranks_before_qm ... ok' in text) if source=='candidate' else None)
def normalized(text):
 text=re.sub(r"ces_cli\.rs:\d+:\d+", "ces_cli.rs:LINE:COL", text)
 text=re.sub(r"\(\d+\)", "(PID)", text)
 text=re.sub(r"\[main1:\d+\]", "[main1:PID]", text)
 return " ".join(text.split())
rows['normalized_blocks_equal']={name:normalized(rows['main']['failure_blocks'][name])==normalized(rows['candidate']['failure_blocks'][name]) for name in names}
rows['same_named_failures']=all(set(rows[s]['failures'])==set(names) for s in ('main','candidate'))
rows['same_failure_signatures']=rows['same_named_failures'] and all(rows['normalized_blocks_equal'].values()) and all(rows[s]['callback_allreduce_error'] and rows[s]['chdir_root_success_assertion'] for s in ('main','candidate'))
(r/'mock-comparison.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
assert rows['same_failure_signatures'] and rows['candidate']['new_script_test_passed']
