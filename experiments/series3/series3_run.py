"""Run one stage in the foreground with a unique persistent log."""
from pathlib import Path
import sys, os, time, subprocess
out=Path('runs/imagination-series3-20261212-v1/logs')
out.mkdir(parents=True,exist_ok=True)
stage,*args=sys.argv[1:]
log=out/f'{stage}-{time.time_ns()}.log'
print(log,flush=True)
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MPLBACKEND='Agg',
    XLA_PYTHON_CLIENT_PREALLOCATE='false',XLA_FLAGS='--xla_gpu_enable_triton_gemm=false',
    JAX_COMPILATION_CACHE_DIR=str(out.parent.absolute()/'jax-cache'))
cmd=['-m','unittest','-v','tests.test_imagination','tests.test_improvements',*args] if stage=='tests' else ['-m','experiments.series3.series3_'+stage,*args]
with log.open('x') as f:
    start=time.time()
    print(cmd,start,file=f,flush=True)
    code=subprocess.call([sys.executable,'-u',*cmd],stdout=f,stderr=f)
    print('exit',code,'elapsed',time.time()-start,file=f)
print(log.read_text()[-(1350 if code else 380):])
sys.exit(code)
