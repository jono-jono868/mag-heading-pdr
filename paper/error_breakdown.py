#!/usr/bin/env python
"""位置誤差の内訳（論文 5.1 節・表 2）: RoNIN と EqNIO の位置誤差のうち、方位誤差の成分による分を、正解を使って測る診断。

方位誤差 d(t) = 推定した速度の向き − 正解の速度の向き（窓ごと）。
推定した速度を、d(t) の成分だけ各時刻で回し戻し、位置を作り直して ATE を測る。除く成分は 3 つ。
  長時間の方位誤差   d(t) の 300 秒の中心移動平均
  1 分より長い方位誤差 d(t) の 60 秒の中心移動平均
  方位誤差のすべて    d(t) そのもの
移動平均は、正解の速さが MIN_SPEED 以下の窓（向きが定まらない）を平均に入れない円形平均（paper.headroom_data と同じ）。
位置誤差は、成分ごとの分に分けて足し合わせると元の ATE になる:
  長時間の分 + 300〜60 秒の分 + 60 秒より短い分 + 速さの分 = ATE（「残りの分」= 長時間の分を除いた ATE = 後ろの 3 つの和）
RoNIN と EqNIO の差は、系列ごとの差 EqNIO − RoNIN の HL・信頼区間・p 値で比べる。
正解を使う診断で、実現できる手法ではない。学習も推論もしない。

入力: 速度のキャッシュ（RoNIN: cache/vel_<split>、EqNIO: cache/heading_correction/eqnio_o2/vel_<split>）、正解の位置（Data）
出力: --out（既定 results/error_breakdown/rerun_<split>.json）。系列ごとの値・集計・EqNIO − RoNIN の比較
使い方（リポジトリの根で）: python -m paper.error_breakdown --split {design,test} [--backbones ronin eqnio] [--out パス]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from magpdr.data import sequences as P
from magpdr.evaluation.paired_tests import paired_test_with_subjects
from magpdr.evaluation.stats import holm
from magpdr.evaluation.trajectory import PRED_PER_MIN, compute_ate_rte, load_gt, recon_traj
from magpdr.paths import CACHE, DATA, RESULTS
from paper.headroom_data import MIN_SPEED, SPLITS, heading_error, rot2d, smoothed_error

LONG_TERM_S = 300                       # 長時間の方位誤差の移動平均の窓 [s]
OVER_1MIN_S = 60                        # 1 分より長い方位誤差の移動平均の窓 [s]
ZERO_TOL_M = 1e-4                       # |差| がこれ以下の系列ペアは零差として検定から除く [m]
BACKBONES = ('ronin', 'eqnio')
EQNIO_CACHE = 'eqnio_o2'
PARTS = ('part_long_term_m', 'part_rest_m', 'part_60s_to_300s_m', 'part_under_60s_m', 'part_speed_m')
QUANTITIES = ('ate_m', 'ate_without_long_term_m', 'ate_without_over_1min_m', 'ate_without_all_heading_m') + PARTS
COMPARED = ('ate_m',) + PARTS           # EqNIO − RoNIN を検定する量
PRIMARY = ('part_long_term_m', 'part_rest_m')   # Holm 補正をかける 2 本。ほかは補正前の p


def vel_dir(backbone, split):
    """バックボーンの速度キャッシュのフォルダ。"""
    if backbone == 'ronin':
        return CACHE / SPLITS[split][0][1]
    return P.CACHE / EQNIO_CACHE / f'vel_{split}'


def series_breakdown(vel_file, data_dir):
    """1 系列の位置誤差の内訳 [m]。向きが定まる窓が少ない系列は None。
    ate_without_*: 成分を回し戻して作り直した ATE。part_*: 成分ごとの分
    （part_long_term_m = ATE − 長時間を除いた ATE、part_rest_m = 長時間を除いた ATE、part_60s_to_300s_m = 長時間を除いた ATE − 1 分より長いものを除いた ATE、
    part_under_60s_m = 1 分より長いものを除いた ATE − すべてを除いた ATE、part_speed_m = すべてを除いた ATE）。"""
    d = np.load(vel_file)
    r = heading_error(d)
    if r is None:
        return None
    pv, t, ok, d_out = r
    ts_full, pos_gt = load_gt(data_dir, Path(vel_file).stem)

    def ate(v):
        pos = recon_traj(v, d['ts'], float(d['dts']), d['pos_gt0'], ts_full)
        return float(compute_ate_rte(pos, pos_gt, PRED_PER_MIN)[0])

    a = ate(pv)
    a_long = ate(rot2d(pv, -smoothed_error(d_out, ok, t, LONG_TERM_S)))
    a_mid = ate(rot2d(pv, -smoothed_error(d_out, ok, t, OVER_1MIN_S)))
    a_all = ate(rot2d(pv, -d_out))
    return dict(ate_m=a, ate_without_long_term_m=a_long, ate_without_over_1min_m=a_mid, ate_without_all_heading_m=a_all,
                part_long_term_m=a - a_long, part_rest_m=a_long, part_60s_to_300s_m=a_long - a_mid,
                part_under_60s_m=a_mid - a_all, part_speed_m=a_all)


def summarize(series, backbones):
    """バックボーンごとの、各量の系列ごとの値の中央値・平均。各分は、全系列の合計が ATE の合計に占める割合 [%] も。"""
    out = {}
    for bk in backbones:
        v = {q: np.array([s[bk][q] for s in series]) for q in QUANTITIES}
        out[bk] = {q: dict(median_m=float(np.median(x)), mean_m=float(np.mean(x))) for q, x in v.items()}
        for q in PARTS:
            out[bk][q]['share_of_total_pct'] = float(100 * v[q].sum() / v['ate_m'].sum())
    return out


def compare(series, subjects):
    """系列ごとの差 EqNIO − RoNIN の検定。HL と 95% 信頼区間（系列のブートストラップ）、零差を除いた exact Wilcoxon、被験者単位の並べ替え検定。"""
    out = {}
    for q in COMPARED:
        t = paired_test_with_subjects([s['eqnio'][q] for s in series], [s['ronin'][q] for s in series], subjects, ZERO_TOL_M)
        out[q] = dict(n_series=t['n'], n_subjects=t['n_subjects'], n_nonzero=t['n_nonzero'], hl_m=t['hl'], hl_ci95_m=[t['hl_lo'], t['hl_hi']],
                      n_eqnio_lower=t['win'], n_eqnio_higher=t['lose'], p_exact=t['p_exact_nonzero'], p_subject=t['p_subject_perm'])
    for q, p in holm({q: out[q]['p_exact'] for q in PRIMARY}).items():
        out[q]['p_exact_holm'] = p
    return out


def main():
    ap = argparse.ArgumentParser(description='RoNIN と EqNIO の位置誤差を、正解で方位誤差の成分を除いて内訳に分け、results/error_breakdown/ に書き出す。')
    ap.add_argument('--split', required=True, choices=('design', 'test'), help='設計データ・評価データ')
    ap.add_argument('--backbones', nargs='+', choices=BACKBONES, default=list(BACKBONES), help='計算するバックボーン（既定: 両方）')
    ap.add_argument('--out', type=Path, default=None, help='出力先（既定: results/error_breakdown/rerun_<split>.json）')
    args = ap.parse_args()
    data_dir = DATA / SPLITS[args.split][0][0]
    names = sorted(f.stem for f in vel_dir(args.backbones[0], args.split).glob('*.npz'))
    for bk in args.backbones:
        assert names == sorted(f.stem for f in vel_dir(bk, args.split).glob('*.npz')), f'{bk} の系列が揃っていない'
    series = []
    for name in names:
        row = {bk: series_breakdown(vel_dir(bk, args.split) / f'{name}.npz', data_dir) for bk in args.backbones}
        if any(r is None for r in row.values()):
            continue
        series.append(dict(name=name, subject=name.split('_')[0], **row))
        print(f"{name}: " + '  '.join(f"{bk} {row[bk]['ate_m']:.2f} → 長時間を除く {row[bk]['ate_without_long_term_m']:.2f}" for bk in args.backbones), flush=True)
    subjects = [s['subject'] for s in series]
    doc = dict(kind='heading_error_breakdown', split=args.split, n_series=len(series), n_subjects=len(set(subjects)),
               constants=dict(min_target_speed_mps=MIN_SPEED, long_term_window_s=LONG_TERM_S, over_1min_window_s=OVER_1MIN_S, zero_tolerance_m=ZERO_TOL_M),
               series=series, summary=summarize(series, args.backbones))
    if set(args.backbones) == set(BACKBONES):
        doc['eqnio_minus_ronin'] = compare(series, subjects)
    out = args.out or RESULTS / 'error_breakdown' / f'rerun_{args.split}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=1) + '\n')
    for bk in args.backbones:
        print(bk, {q: round(v['median_m'], 2) for q, v in doc['summary'][bk].items()})
    print('saved', out)


if __name__ == '__main__':
    main()
