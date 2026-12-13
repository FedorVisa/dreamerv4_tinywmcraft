"""Foreground runner. One immutable detailed log per invocation."""
import os,sys,subprocess,time
from pathlib import Path
out=Path('runs/imagination-signal-diagnostics-20261212-v1/logs')
out.mkdir(parents=True,exist_ok=True)
log=out/f'{sys.argv[1]}-{time.time_ns()}.log'
print(log,flush=True)
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MPLBACKEND='Agg',
    XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_FLAGS='--xla_gpu_enable_triton_gemm=false')
with log.open('x') as f:
    start=time.time()
    print(sys.argv,start,file=f,flush=True)
    code=subprocess.call([sys.executable,'-u','-m','experiments.signal.signal_diagnostics_'+sys.argv[1],*sys.argv[2:]],stdout=f,stderr=f)
    print('exit',code,'elapsed',time.time()-start,file=f)
if code: print(log.read_text()[-1250:])
sys.exit(code)
