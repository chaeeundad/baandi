import os,sys,time,pathlib
start=time.monotonic()
pid=os.fork()
if pid==0: os.execvpe(sys.argv[1],sys.argv[1:],os.environ)
_,status,usage=os.wait4(pid,0)
rc=os.waitstatus_to_exitcode(status)
rank=os.environ['OMPI_COMM_WORLD_RANK']
(pathlib.Path(os.environ['RANK_METRICS'])/('rank-'+rank+'.time')).write_text(f'{usage.ru_maxrss} {time.monotonic()-start:.9f} {rc}\n')
raise SystemExit(rc if rc>=0 else 128-rc)
