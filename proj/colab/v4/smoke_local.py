import sys, runpy, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
g = dict(QUICK=True, CORPUS_SEED=2027, DEDUP_EVAL=True, OUT=str(HERE.parent.parent / '_smoke_v4_out'),
         SCENARIOS=[('semantic', 0.20, 101, []), ('symmetric', 0.10, 101, [])])
ns = runpy.run_path(str(HERE / 'v4_runner.py'), init_globals=g)
ns['run_all']()
print('STATE', ns['STATE'])
