"""Збирає самодостатній ноутбук colab/v4/UA_Label_Noise_v4_dev.ipynb для запуску розроблення (крок 16).
Запуск: py colab/v4/build_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
runner = (HERE / "v4_runner.py").read_text(encoding="utf-8")
scoring = (HERE / "scoring_v4.py").read_text(encoding="utf-8")
assert "'''" not in runner and "'''" not in scoring


def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(True)}


cells = []
cells.append(md("""# Крок 16. Розроблення R4/R5 і перевірка очищення (H2)

**Colab:** Runtime → Change runtime type → **T4 GPU** → Save, потім **Runtime → Run all**; на запит про Google Drive натисніть «Дозволити». Результати – у `MyDrive/v4_dev`.
**Kaggle:** у налаштуваннях ноутбука Accelerator = **GPU T4 ×2** (або P100), Internet = **On**; **Save Version → Save & Run All (Commit)** – ноутбук виконається у фоні, браузер можна закрити. Результати – у `/kaggle/working/v4_dev` (вкладка Output). Щоб продовжити з уже наявних результатів, додайте їх як Dataset з назвою `v4dev` (папка `v4_dev` усередині) – завершені сценарії буде скопійовано й пропущено.
Якщо сесію скине, просто запустіть ноутбук ще раз – завершені сценарії буде пропущено.

**Що виконується:** розроблення на seeds 13, 42, 77 для семантичного й асиметричного шуму 20 % (UA-News, DistilBERT). Для кожного сценарію: виявлення помилок (Random, Loss, margin, C+D, S, R0, R4, R5, Cleanlab), очищення з однаковим бюджетом 15 % (Random ×3, margin, R0, R4, R5, Cleanlab, Oracle) і перенавчання. Орієнтовно 45 хв на сценарій, усього ~4,5 год.

Критерії успіху зафіксовано заздалегідь у `plans/PLAN_STEP_16_rework_experiments.md`. Тест використовується лише для підсумкового оцінювання, не для підбору параметрів."""))
cells.append(code("""import subprocess, sys, os
V4DIR = '/kaggle/working/v4code' if os.path.exists('/kaggle/working') else '/content/v4'
r = subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', 'cleanlab'], capture_output=True, text=True)
print('pip', r.returncode)
import cleanlab, torch
print('cleanlab', cleanlab.__version__, '| GPU:', torch.cuda.is_available() and torch.cuda.get_device_name(0))
assert torch.cuda.is_available(), 'Немає GPU: Runtime -> Change runtime type -> T4 GPU'"""))
cells.append(code("""import os, shutil
ON_KAGGLE = os.path.exists('/kaggle/working')
if ON_KAGGLE:
    OUT = '/kaggle/working/v4_dev'
    os.makedirs(OUT, exist_ok=True)
    for src in ('/kaggle/input/v4dev/v4_dev', '/kaggle/input/v4dev'):
        if os.path.isdir(src) and any(os.scandir(src)):
            shutil.copytree(src, OUT, dirs_exist_ok=True); print('Скопійовано наявні результати з', src); break
    print('Платформа: Kaggle | результати:', OUT)
else:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/v4_dev'
    print('Платформа: Colab | результати:', OUT)"""))
cells.append(code("from pathlib import Path\nPath(V4DIR).mkdir(exist_ok=True)\nPath(V4DIR + '/scoring_v4.py').write_text(r'''" + scoring + "''', encoding='utf-8')\nprint('scoring_v4.py записано')"))
cells.append(code("from pathlib import Path\nPath(V4DIR + '/v4_runner.py').write_text(r'''" + runner + "''', encoding='utf-8')\nprint('v4_runner.py записано')"))
cells.append(code("""import sys, gc, torch, transformers, warnings
sys.path.insert(0, V4DIR)
transformers.logging.set_verbosity_error(); warnings.filterwarnings('ignore')
import datasets; datasets.utils.logging.set_verbosity_error()
gc.collect(); torch.cuda.empty_cache()
QUICK = False
SEEDS = [13, 42, 77]
KINDS = ['semantic', 'asymmetric']
RATE = 0.20
BUDGETS = [0.15]
exec(open(V4DIR + '/v4_runner.py', encoding='utf-8').read())
if ON_KAGGLE:
    print('Kaggle: блокуючий запуск (Save & Run All); триває кілька годин. Результати:', OUT)
    run_all()
    print(STATE)
    if STATE['error']: raise RuntimeError(STATE['error'])
else:
    TH = start()
    print('Colab: запущено у фоні. Результати:', OUT)"""))
cells.append(code("""# Моніторинг: виконуйте цю клітинку, щоб бачити хід виконання (вона чекає до 5 хв).
import time
t0 = time.time()
while STATE['running'] and time.time() - t0 < 300:
    time.sleep(10)
print(STATE)
print(open(LOGF, encoding='utf-8').read()[-1500:])"""))
stats = r'''# Підсумкова статистика розроблення (виконувати, коли сценарії завершено). Усі числа беруться зі збережених CSV.
if STATE['running']:
    raise RuntimeError('Прогін ще триває: дочекайтесь завершення (клітинка моніторингу), потім виконайте цю клітинку.')
import glob, numpy as np, pandas as pd
from scipy import stats as st
OUTP = OUT
det = pd.concat([pd.read_csv(p) for p in glob.glob(OUTP + '/*/detection.csv')], ignore_index=True)
cls = pd.concat([pd.read_csv(p) for p in glob.glob(OUTP + '/*/classification.csv')], ignore_index=True)
print('Сценаріїв:', det.groupby(['kind', 'seed']).ngroups)
d15 = det[det.budget_frac == 0.15]
tab = d15.groupby(['kind', 'method']).AP.agg(['mean', 'std', 'count']).round(4)
print('\n== Середній AP виявлення (бюджет 15 %) =='); print(tab.to_string())

def tci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    if n < 2: return m, np.nan, np.nan
    h = st.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); return m, m - h, m + h

rows = []
for kind, g in d15.groupby('kind'):
    pv = g.pivot_table(index='seed', columns='method', values='AP')
    for new in ('r4', 'r5', 'proposed_adaptive', 'r5_control_margin_oof'):
        for base in ('margin_proxy', 'dynamics_only', 'semantic_only'):
            if new in pv and base in pv:
                m, lo, hi = tci(pv[new] - pv[base]); rows.append((kind, new, base, m, lo, hi, len(pv)))
print('\n== Парні ΔAP (середнє, 95 % ДІ за seeds) ==')
print(pd.DataFrame(rows, columns=['kind', 'метод', 'база', 'ΔAP', 'lo', 'hi', 'n']).round(4).to_string(index=False))

sp = [pd.read_csv(p, index_col=0) for p in glob.glob(OUTP + '/*/spearman.csv')]
print('\n== Середня кореляція Спірмена (усі сценарії) ==')
print(sum(sp).div(len(sp)).loc[['margin_proxy', 'dynamics_only', 'semantic_only', 'sem_alt_support', 'r4', 'r5', 'cleanlab_oof'],
      ['margin_proxy', 'dynamics_only', 'semantic_only', 'r4', 'r5', 'cleanlab_oof']].round(3).to_string())

c = cls[cls.budget_frac.isin([0.0, 0.15])].copy()
c['strategy2'] = c.strategy.where(~c.strategy.str.startswith('random_remove'), 'random_remove')
agg = c.groupby(['kind', 'seed', 'strategy2']).agg(macro_f1=('macro_f1', 'mean'), correct_removed=('n_correct_removed', 'mean')).reset_index()
print('\n== H2: Macro-F1 після очищення (15 %), середнє за seeds ==')
print(agg.groupby(['kind', 'strategy2']).agg(F1=('macro_f1', 'mean'), sd=('macro_f1', 'std'), правильних_вилучено=('correct_removed', 'mean')).round(4).to_string())
pf = agg.pivot_table(index=['kind', 'seed'], columns='strategy2', values='macro_f1')
rows = []
for kind in pf.index.get_level_values(0).unique():
    p = pf.loc[kind]
    for new in ('r4_remove', 'r5_remove', 'r0_adaptive_remove', 'margin_remove', 'cleanlab_remove', 'oracle_remove'):
        for base in ('random_remove', 'margin_remove', 'noisy_baseline'):
            if new != base and new in p and base in p:
                m, lo, hi = tci(p[new] - p[base]); rows.append((kind, new, base, m, lo, hi, len(p)))
print('\n== H2: парні ΔF1 (середнє, 95 % ДІ за seeds) ==')
print(pd.DataFrame(rows, columns=['kind', 'стратегія', 'база', 'ΔF1', 'lo', 'hi', 'n']).round(4).to_string(index=False))'''
cells.append(code(stats))
cells.append(code("""# Архів усіх результатів для завантаження в проєкт.
import shutil
if ON_KAGGLE:
    a = shutil.make_archive('/kaggle/working/v4_dev_results', 'zip', OUT); print(a, '(вкладка Output)')
else:
    from google.colab import files
    a = shutil.make_archive('/content/v4_dev_results', 'zip', OUT); print(a); files.download(a)"""))

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                                   "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "UA_Label_Noise_v4_dev.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Збережено", out, out.stat().st_size // 1024, "КБ")
