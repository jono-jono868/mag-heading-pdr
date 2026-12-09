# results

評価スクリプトが書き出す系列ごとの数値。表は `python -m paper.tables` がこれらから作る（NILoc の行は `niloc_evaluation/main_row.json` の集計値をそのまま読む）。ATE は RoNIN 公式の定義（各時刻の距離の RMSE ÷ √2。通常の ATE は √2 倍）、RTE は 60 秒の相対軌跡誤差で、単位はどちらも m。

| ファイル | 中身 | 作るコマンド |
|---|---|---|
| `heading_correction/{design,test}.json` | 方位補正の系列ごとの ATE・RTE（`baseline` = 補正なし、`corrected` = 補正あり）。`n_fix` は補正点の数、`n_candidates` は候補の数。`constants` は評価に使った定数 | `python -m magpdr.heading.evaluate --split design` |
| `heading_correction/vqf_reference.json` | 既存手法 VQF 9 軸の姿勢で RoNIN を動かした参考値（`corrected` が VQF の姿勢） | `python -m magpdr.evaluation.vqf_reference --split test` |
| `heading_correction/drift_stats.json` | カルマンフィルタの定数を決めるために、学習データ 85 系列から求めた座標のずれの統計。ψ は端末姿勢の座標と正解の座標のヨー差 [deg]。`psi0_*` は評価開始時点の ψ、`r_*` は ψ の 60 秒ごとの傾き [deg/min]、`dr_*` は傾きの 1 分ごとの変化。`*_std` は標準偏差、`*_mad_std` は MAD から換算した標準偏差、`*_abs_p50`・`*_abs_p90` は絶対値の中央値と 90% 点 | `python -m magpdr.heading.kalman.drift_statistics` |
| `position_correction/{design,test,idol}.json` | 位置補正の系列ごとの ATE・RTE。`baseline` = 補正なし、`corrected` = 位置補正、`reference` = 正解の位置で再訪を見つけて同じように寄せた場合（実現できない理想で、上限ではない）。`detection` は検出の質（更新の数 `n_upd`、再訪の検出率 `recall`、誤った一致の割合 `frac_gt5`、正しい一致の割合 `frac_le2`。定義は [tables/position_details.md](../tables/position_details.md)）。IDOL の `group` は IDOL の配布データの元の分割（`train`・`known`・`unknown`） | `python -m magpdr.position.evaluate --split design` |
| `headroom/ideal_correction_{train,design,test}.json` | 改善余地（補足の図 s1。論文の本文には載せていない）。方位誤差のうち `smooth_<T>s` は T 秒の移動平均で表せる成分、`constant` は系列内で一定の成分だけを正解で打ち消した場合の ATE | `python -m paper.headroom_data --split design` |
| `evaluation_margins/inference_fluctuation.json` | 許容幅 δ と大きな変化の目安 w。推論の窓の開始位置を 3・5 フレームずらして再推論したときの、補正なしの ATE の差（`ate` に対する `ate_shift_3`、`ate_shift_5`）から、δ は差の中央値、w は 95% 点 | `python -m magpdr.evaluation.fluctuation_margin` |
| `error_breakdown/` | 位置誤差の内訳（論文 5.1 節・表 2）。RoNIN と EqNIO の位置誤差のうち、方位誤差の成分（長時間の方位誤差、1 分より長い方位誤差、すべて）による分を、正解で測った診断（実現できる手法ではない）。設計データは系列ごとの値と集計、評価データは RoNIN だけで集計のみ。[README](error_breakdown/README.md) | `python -m paper.error_breakdown --split design`（論文の計算に使った速度のキャッシュが必要。評価データの分は再実行しない） |
| `ablation/` | 補正点の選び方の比較（論文 5.2 節の表 3 の元になった行。長時間平均の行は `long_term_average/`。既存の考え方に当たる規則と、評価器から特徴 G を除いたものを含む）と、提案の部品を外した結果（5.7 節の元。設計データ）。集計した値だけ。[README](ablation/README.md) | —（このリポジトリのコマンドでは再現できない） |
| `long_term_average/` | 補正点を選ばずに、直前の磁場の平均の向きを融合する方式（Wang らの考え方に倣ったもの）との比較（論文 5.2 節と表 3 の「長時間平均」の行。設計データと評価データ）。集計した値だけ。[README](long_term_average/README.md) | —（このリポジトリのコマンドでは再現できない） |
| `attitude_comparison/` | 地磁気を常に使う姿勢（VQF 9 軸、Android の rotation vector）で入力を座標に直し、学習済みのモデルで推論し直した場合の位置誤差。評価データと設計データ、RoNIN と EqNIO（論文の本文には載せていない補足）。集計した値だけ。[README](attitude_comparison/README.md) | —（rotation vector の分は、このリポジトリのコマンドでは再現できない） |
| `heading_error_analysis/` | 補正なしの長時間の方位誤差（300 秒の移動平均で表す、数分以上かけて溜まる誤差）の分布と、採用した方位補正がそれをどれだけ変えたか（論文 5.4 節）。集計と系列ごとの値。[README](heading_error_analysis/README.md) | —（このリポジトリのコマンドでは再現できない） |
| `correction_strength/` | 補正を強くする 2 つの方式の得と損（設計データと学習データ。探索的。論文 5.5 節。本文には数値だけを載せ、群ごとの表と図の元データは本文に載せていない補足）。集計、系列ごとの値、補足の図の元データ（角度の時系列だけ）。[README](correction_strength/README.md) | —（このリポジトリのコマンドでは再現できない） |
| `position_control/` | 位置補正と、位置の近さだけの照合との比較（評価データと IDOL。論文 5.6 節）。集計と系列ごとの ATE・RTE。[README](position_control/README.md) | —（提案と補正なしの値は `position_correction/` と一致。対照の評価は再現できない） |
| `revisit_gyro_drift/` | 再訪での地磁気の向きの差によるジャイロのずれの測定と、それをカルマンフィルタに加えた結果（設計データと評価データ。探索的。論文の本文には載せていない補足）。集計と系列ごとの値。[README](revisit_gyro_drift/README.md) | —（このリポジトリのコマンドでは再現できない） |
| `niloc_evaluation/` | 別の公開データ NILoc（大学の建物と事務所）の歩行 36 本での方位補正の評価（論文の表 4 の NILoc の行と 5.3 節）。**集計した値だけ**（NILoc のデータ、歩行ごとの値、座標、評価のコードは含めない）。表の行を作る値は `main_row.json`。[README](niloc_evaluation/README.md) | —（再実行していない。評価用の歩行は 1 回使用済みで、再実行すると評価の前に手順を決めた評価ではなくなる） |

IDOL の系列（`idol.json`）は、IDOL データを変換したものから計算した（[README](../README.md#データとモデルの入手先)）。位置補正の `corrected.n_updates` は、全系列で null である（系列ごとの更新数は保存していない）。更新の合計は `detection` の `n_upd` にある。位置誤差が変化しなかった系列が一度も位置を寄せなかったかどうかは、この結果からは確かめられない。
