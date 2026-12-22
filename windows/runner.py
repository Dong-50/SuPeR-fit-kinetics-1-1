"""Isolated local launcher. All numerical work and file parsing remain in spr1."""
import os,sys,tempfile
from pathlib import Path
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
for name in tuple(os.environ):
    if name.upper().startswith(("NUMBA_","PYTHON")):os.environ.pop(name,None)
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
cache=root.parent/"_cache"
try:
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryFile(dir=cache):pass
except OSError:
    cache=Path(tempfile.gettempdir())/"SuPeRFit-jit"
os.environ["NUMBA_CACHE_DIR"]=str(cache)
os.environ["NUMBA_THREADING_LAYER"]="workqueue"
os.chdir(root)
if __name__=="__main__":
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    from spr1.app import main
    raise SystemExit(main())
