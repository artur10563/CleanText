"""Збирає ноутбуки підтвердження кроку 16 (Colab і Kaggle). Запуск: py colab/v4/build_notebooks.py
  UA_Label_Noise_v4_confirm_main.ipynb    – підтвердження H1 і H2: semantic 20 % і asymmetric 20 %, seeds 101–505, нові вибірки корпусу, майже-дублікати вилучено
  UA_Label_Noise_v4_confirm_detect.ipynb  – підтвердження H1 і H3: три типи шуму x 10/40 % (і symmetric 20 %), seeds 101, 202, 303, лише виявлення
  UA_Label_Noise_v4_control256.ipynb      – контроль max_length = 256: semantic 20 %, seeds 13, 42, 77 (ті самі вибірки, що в розробленні)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
runner = (HERE / "v4_runner.py").read_text(encoding="utf-8")
scoring = (HERE / "scoring_v4.py").read_text(encoding="utf-8")
assert "'''" not in runner and "'''" not in scoring


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(True)}


STATS = r'''if STATE['running']:
    raise RuntimeError('Прогін ще триває.')
import glob, numpy as np, pandas as pd
from scipy import stats as st
OUTP = OUT
det = pd.concat([pd.read_csv(p) for p in glob.glob(OUTP + '/*/detection.csv')], ignore_index=True)
cls_files = glob.glob(OUTP + '/*/classification.csv')
cls = pd.concat([pd.read_csv(p) for p in cls_files], ignore_index=True)
print('Сценаріїв:', det.groupby(['kind', 'rate', 'seed']).ngroups)
d15 = det[det.budget_frac == 0.15]

def tci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    if n < 2: return m, np.nan, np.nan, np.nan
    se = x.std(ddof=1) / np.sqrt(n); h = st.t.ppf(0.975, n - 1) * se
    p = 2 * st.t.sf(abs(m / se), n - 1) if se > 0 else np.nan
    return m, m - h, m + h, p

def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj

print('\n== Середній AP виявлення (бюджет 15 %) ==')
print(d15.groupby(['kind', 'rate', 'method']).AP.agg(['mean', 'std', 'count']).round(4).to_string())

H1_NEW, H1_BASE = ('r4', 'r5'), ('dynamics_only', 'semantic_only', 'margin_proxy')
rows = []
for (kind, rate), g in d15.groupby(['kind', 'rate']):
    pv = g.pivot_table(index='seed', columns='method', values='AP')
    for new in ('r4', 'r5', 'proposed_adaptive', 'r5_control_margin_oof'):
        for base in H1_BASE:
            if new in pv and base in pv:
                m, lo, hi, p = tci(pv[new] - pv[base]); rows.append([kind, rate, new, base, m, lo, hi, p, len(pv), new in H1_NEW])
t1 = pd.DataFrame(rows, columns=['kind', 'rate', 'метод', 'база', 'dAP', 'lo', 'hi', 'p', 'n', 'в_сім_ї_H1'])
fam = t1.в_сім_ї_H1 & t1.p.notna()
t1.loc[fam, 'p_Holm'] = holm(t1.loc[fam, 'p'])
print('\n== H1: парні ΔAP (95 % ДІ за seeds; сім\'я Холма = {r4, r5} x {C+D, S, margin} за всіма умовами) ==')
print(t1.round(4).to_string(index=False))

sp = [pd.read_csv(p, index_col=0) for p in glob.glob(OUTP + '/*/spearman.csv')]
cols = ['margin_proxy', 'dynamics_only', 'semantic_only', 'r4', 'r5', 'cleanlab_oof']
print('\n== Середня кореляція Спірмена ==')
print(sum(sp).div(len(sp)).loc[['margin_proxy', 'dynamics_only', 'semantic_only', 'sem_alt_support', 'r4', 'r5', 'cleanlab_oof'], cols].round(3).to_string())

c = cls[cls.budget_frac.isin([0.0, 0.15])].copy()
if (c.strategy != 'noisy_baseline').any():
    c['strategy2'] = c.strategy.where(~c.strategy.str.startswith('random_remove'), 'random_remove')
    agg = c.groupby(['kind', 'rate', 'seed', 'strategy2']).agg(macro_f1=('macro_f1', 'mean'), correct_removed=('n_correct_removed', 'mean')).reset_index()
    print('\n== H2: Macro-F1 після очищення (15 %), середнє за seeds ==')
    print(agg.groupby(['kind', 'rate', 'strategy2']).agg(F1=('macro_f1', 'mean'), sd=('macro_f1', 'std'), n=('macro_f1', 'count'), правильних_вилучено=('correct_removed', 'mean')).round(4).to_string())
    rows = []
    for (kind, rate), g in agg.groupby(['kind', 'rate']):
        pf = g.pivot_table(index='seed', columns='strategy2', values='macro_f1')
        for new in ('r4_remove', 'r5_remove', 'r0_adaptive_remove', 'margin_remove', 'cleanlab_remove', 'oracle_remove'):
            for base in ('random_remove', 'margin_remove', 'noisy_baseline'):
                if new != base and new in pf and base in pf:
                    m, lo, hi, p = tci(pf[new] - pf[base]); rows.append([kind, rate, new, base, m, lo, hi, p, len(pf), new in ('r4_remove', 'r5_remove') and base in ('random_remove', 'margin_remove')])
    t2 = pd.DataFrame(rows, columns=['kind', 'rate', 'стратегія', 'база', 'dF1', 'lo', 'hi', 'p', 'n', 'в_сім_ї_H2'])
    fam = t2.в_сім_ї_H2 & t2.p.notna()
    t2.loc[fam, 'p_Holm'] = holm(t2.loc[fam, 'p'])
    print("\n== H2: парні ΔF1 (95 % ДІ за seeds; сім'я Холма = {r4, r5} x {Random, margin}) ==")
    print(t2.round(4).to_string(index=False))'''


def build(fname, title, intro, params):
    if sys.argv[1:] and not any(a in fname for a in sys.argv[1:]):
        return  # з аргументами збираються лише названі ноутбуки (решта лишаються такими, якими їх виконано)
    cells = [md(f"# {title}\n\n{intro}\n\n"
                "**Colab:** Runtime → T4 GPU → Run all; на запит про Google Drive – «Дозволити».  \n"
                "**Kaggle:** Accelerator = GPU T4, Internet = On; Save Version → Save & Run All (Commit) – виконується у фоні.  \n"
                "Якщо сесію скине – запустіть ще раз: завершені сценарії буде пропущено.")]
    cells.append(code("""import subprocess, sys, os
V4DIR = '/kaggle/working/v4code' if os.path.exists('/kaggle/working') else '/content/v4'
r = subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'cleanlab'], capture_output=True, text=True)
print('pip', r.returncode)
import cleanlab, torch
print('cleanlab', cleanlab.__version__, '| GPU:', torch.cuda.is_available() and torch.cuda.get_device_name(0))
assert torch.cuda.is_available(), 'Немає GPU'"""))
    cells.append(code("""import os, shutil
ON_KAGGLE = os.path.exists('/kaggle/working')
if ON_KAGGLE:
    OUT = '/kaggle/working/v4_out'
    os.makedirs(OUT, exist_ok=True)
    print('Платформа: Kaggle | результати:', OUT)
else:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/v4_out_""" + fname.split('v4_')[1].split('.')[0] + """'
    print('Платформа: Colab | результати:', OUT)"""))
    cells.append(code("from pathlib import Path\nPath(V4DIR).mkdir(exist_ok=True)\nPath(V4DIR + '/scoring_v4.py').write_text(r'''" + scoring + "''', encoding='utf-8')\nprint('scoring_v4.py записано')"))
    cells.append(code("from pathlib import Path\nPath(V4DIR + '/v4_runner.py').write_text(r'''" + runner + "''', encoding='utf-8')\nprint('v4_runner.py записано')"))
    cells.append(code("""import sys, gc, torch, transformers, warnings
sys.path.insert(0, V4DIR)
transformers.logging.set_verbosity_error(); warnings.filterwarnings('ignore')
import datasets; datasets.utils.logging.set_verbosity_error()
gc.collect(); torch.cuda.empty_cache()
QUICK = False
""" + params + """
exec(open(V4DIR + '/v4_runner.py', encoding='utf-8').read())
print('Прогін у цій клітинці (вона має крутитися, доки все не завершиться). Результати:', OUT)
run_all()
print(STATE)
if STATE['error']: raise RuntimeError(STATE['error'])"""))
    cells.append(code("""import time
t0 = time.time()
while STATE['running'] and time.time() - t0 < 300:
    time.sleep(10)
print(STATE)
print(open(LOGF, encoding='utf-8').read()[-1500:])"""))
    cells.append(code(STATS))
    cells.append(code("""import shutil
if ON_KAGGLE:
    a = shutil.make_archive('/kaggle/working/v4_results', 'zip', OUT); print(a, '(вкладка Output)')
else:
    from google.colab import files
    a = shutil.make_archive('/content/v4_results', 'zip', OUT); print(a); files.download(a)"""))
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                                       "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / fname
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Збережено", out.name, out.stat().st_size // 1024, "КБ")


build("UA_Label_Noise_v4_confirm_main.ipynb", "Крок 16. Підтвердження H1 і H2 (нові seeds і нові вибірки)",
      "Метод заморожено за результатами розроблення. Нові випадкові вибірки корпусу (CORPUS_SEED = 2027), seeds 101, 202, 303, 404, 505, "
      "майже-дублікати train вилучено з calib/val/test. Сценарії: semantic 20 % і asymmetric 20 %, очищення 15 % (Random ×3, margin, R0, R4, R5, Cleanlab, Oracle).",
      "CORPUS_SEED = 2027\nDEDUP_EVAL = True\nSCENARIOS = [(k, 0.20, s, [0.15]) for k in ('semantic', 'asymmetric') for s in (101, 202, 303, 404, 505)]")
build("UA_Label_Noise_v4_confirm_detect.ipynb", "Крок 16. Підтвердження H1 і H3 (виявлення, три типи шуму)",
      "Нові вибірки корпусу (CORPUS_SEED = 2027), seeds 101, 202, 303, майже-дублікати вилучено. Три типи шуму x рівні 10 і 40 % (та symmetric 20 %); лише виявлення, без перенавчання.",
      "CORPUS_SEED = 2027\nDEDUP_EVAL = True\nSCENARIOS = [(k, r, s, []) for k in ('symmetric', 'asymmetric', 'semantic') for r in (0.10, 0.40) for s in (101, 202, 303)] + [('symmetric', 0.20, s, []) for s in (101, 202, 303)]")
build("UA_Label_Noise_v4_control256.ipynb", "Крок 16. Контроль: max_length = 256",
      "Ті самі вибірки, що в розробленні (CORPUS_SEED = 42), semantic 20 %, seeds 13, 42, 77; довжина входу 256 токенів замість 128. Перевіряє, чи висновки не зумовлені обрізанням текстів (94 % текстів довші за 128 токенів).",
      "CORPUS_SEED = 42\nMAX_LENGTH = 256\nSCENARIOS = [('semantic', 0.20, s, [0.15]) for s in (13, 42, 77)]")

# Зменшений корпус (відхилення від протоколу, див. план): train 2000, calib 500, val 500, test 1000
SMALL = "N_TRAIN, N_CALIB, N_VAL, N_TEST = 2000, 500, 500, 1000\n"
# Прискорення: лишено тільки стратегії з наперед заданих порівнянь H2 (R4, R5 проти Random і margin)
FAST = "STRATEGIES = ['random_remove_d0', 'random_remove_d1', 'random_remove_d2', 'margin_remove', 'r4_remove', 'r5_remove']\n"
build("UA_Label_Noise_v4_confirm_main_small.ipynb","Крок 16. Підтвердження H1 і H2 (зменшений корпус)",
      "Те саме підтвердження, що й confirm_main, але на зменшеному корпусі (train 2000, calib 500, val 500, test 1000) через обмеження GPU. "
      "CORPUS_SEED = 2027, seeds 101-505, майже-дублікати вилучено. Результати на Drive: v4_out_confirm_main_small (завершені сценарії пропускаються).",
      SMALL + FAST + "CORPUS_SEED = 2027\nDEDUP_EVAL = True\nSCENARIOS = [(k, 0.20, s, [0.15]) for k in ('semantic', 'asymmetric') for s in (101, 202, 303, 404, 505)]")
build("UA_Label_Noise_v4_confirm_detect_small.ipynb", "Крок 16. Підтвердження H1 і H3 (виявлення, зменшений корпус)",
      "Виявлення за трьома типами шуму x 10 і 40 % (+ symmetric 20 %), seeds 101, 202, 303, зменшений корпус (2000/500/500/1000).",
      SMALL + "CORPUS_SEED = 2027\nDEDUP_EVAL = True\nSCENARIOS = [(k, r, s, []) for k in ('symmetric', 'asymmetric', 'semantic') for r in (0.10, 0.40) for s in (101, 202, 303)] + [('symmetric', 0.20, s, []) for s in (101, 202, 303)]")

# Етап 2: реалістичний шум від слабкого анотатора, повний корпус, інша випадкова вибірка
for short, model in (('distil', 'distilbert/distilbert-base-multilingual-cased'), ('ukr', 'youscan/ukr-roberta-base')):
    build(f"UA_Label_Noise_v4_annot_{short}.ipynb", f"Крок 16, етап 2. Реалістичний шум (слабкий анотатор), модель {model}",
          "Мітки ставить TF-IDF + логістична регресія, навчена на 200 чистих прикладах. Повний корпус, CORPUS_SEED = 2028, seeds 101-505, лише виявлення.",
          f"""MODEL_ID = '{model}'
CORPUS_SEED = 2028
DEDUP_EVAL = True
SCENARIOS = [('annotator', 0.0, s, []) for s in (101, 202, 303, 404, 505)]""")
