"""Зведений аналіз підтвердження (крок 16) за збереженими результатами обох прогонів.

Запуск із кореня репозиторію:  py colab/v4/analyze_confirm.py [full]
(без аргументу – зменшений корпус; full – повний корпус, початковий протокол).
Сім'ї Холма та поріг 0,01 – з plans/PLAN_STEP_16_rework_experiments.md.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path('tests/results')
RUNS = [ROOT / 'v4_confirm_main_small_20261126',
        ROOT / 'v4_confirm_detect_small_20261127' / 'v4_out_confirm_detect_small']
OUT = ROOT / 'v4_confirm_summary'
MIN_EFFECT = 0.01
if 'full' in sys.argv[1:]:
    RUNS = [ROOT / 'v4_confirm_full_main_20261127'] + sorted(ROOT.glob('v4_confirm_full_detect_*'))
    OUT = ROOT / 'v4_confirm_full_summary'


def load(name):
    files = [f for run in RUNS for f in sorted(glob.glob(str(run / '*' / name)))]
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def paired(diff):
    """Середня парна різниця, 95 % ДІ (t) і двобічне p за seeds; пропуски відкидаються."""
    x = np.asarray(diff, float)
    x = x[~np.isnan(x)]
    n = len(x)
    mean = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    p = 2 * stats.t.sf(abs(mean / se), n - 1) if se > 0 else np.nan
    return {'n': n, 'mean': mean, 'lo': mean - half, 'hi': mean + half, 'p': p}


def holm(ps):
    ps = np.asarray(ps, float)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def verdict(row):
    if not row.p_holm < 0.05:
        return 'різниці не виявлено'
    if abs(row['mean']) < MIN_EFFECT:
        return 'значуща, але менша за 0,01'
    return 'краще' if row['mean'] > 0 else 'гірше'


def contrasts(table, value, new_methods, bases):
    rows = []
    for (kind, rate), g in table.groupby(['kind', 'rate']):
        pv = g.pivot_table(index='seed', columns='method', values=value)
        for new in new_methods:
            for base in bases:
                rows.append({'kind': kind, 'rate': rate, 'method': new, 'base': base, **paired(pv[new] - pv[base])})
    res = pd.DataFrame(rows)
    res['p_holm'] = holm(res.p)
    res['verdict'] = res.apply(verdict, axis=1)
    return res


def main():
    OUT.mkdir(exist_ok=True)
    det = load('detection.csv')
    det = det[det.budget_frac == 0.15]
    # умови з менш ніж 3 seeds (перерваний прогін) не тестуються й не входять до сім'ї Холма
    det = det[det.groupby(['kind', 'rate']).seed.transform('nunique') >= 3]
    assert not det.duplicated(['kind', 'rate', 'seed', 'method']).any()
    print('Сценаріїв виявлення:', det.groupby(['kind', 'rate', 'seed']).ngroups)

    methods = ['random', 'loss', 'margin_proxy', 'dynamics_only', 'semantic_only', 'proposed_adaptive', 'r4', 'r5', 'cleanlab_oof']
    ap = det.pivot_table(index=['kind', 'rate'], columns='method', values='AP')[methods]
    ap.round(6).to_csv(OUT / 'ap_by_condition.csv')
    seeds = det.groupby(['kind', 'rate']).seed.nunique()
    print('\n== Середній AP ==\n', ap.round(3).assign(n=seeds).to_string())

    h1 = contrasts(det, 'AP', ['r4', 'r5'], ['dynamics_only', 'semantic_only', 'margin_proxy'])
    h1.round(5).to_csv(OUT / 'h1_ap_contrasts.csv', index=False)
    print(f'\n== H1: сім\'я Холма з {len(h1)} перевірок ==\n', h1.round(4).to_string(index=False))
    print('\n', h1.groupby(['method', 'base', 'verdict']).size().to_string())
    print('\nЗнак середньої різниці (кількість умов, де > 0):\n',
          h1.assign(pos=h1['mean'] > 0).groupby(['method', 'base']).agg(positive=('pos', 'sum'), mean_of_means=('mean', 'mean')).round(4).to_string())

    norm = det.assign(gain=(det.AP - det.rate) / (1 - det.rate))
    h3 = norm.pivot_table(index=['kind', 'rate'], columns='method', values='gain')[methods[1:]]
    h3.round(4).to_csv(OUT / 'h3_gain_over_random.csv')
    print('\n== H3: (AP − частка шуму) / (1 − частка шуму) ==\n', h3.round(3).to_string())

    cls = load('classification.csv')
    cls = cls[cls.budget_frac.isin([0.0, 0.15])]
    cls = cls[cls.groupby(['kind', 'rate', 'seed']).strategy.transform('nunique') > 1]
    cls = cls.assign(method=cls.strategy.str.replace(r'^random_remove_d\d$', 'random_remove', regex=True))
    f1 = cls.groupby(['kind', 'rate', 'seed', 'method'], as_index=False).macro_f1.mean()
    summary = f1.groupby(['kind', 'rate', 'method']).macro_f1.agg(['mean', 'std', 'count'])
    summary.round(6).to_csv(OUT / 'h2_macro_f1.csv')
    print('\n== H2: Macro-F1 ==\n', summary.round(4).to_string())
    h2 = contrasts(f1, 'macro_f1', ['r4_remove', 'r5_remove'], ['random_remove', 'margin_remove'])
    h2.round(5).to_csv(OUT / 'h2_f1_contrasts.csv', index=False)
    print(f'\n== H2: сім\'я Холма з {len(h2)} перевірок ==\n', h2.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
