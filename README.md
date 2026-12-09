# mag-heading-pdr

**Summary.** Code and results for the paper "Effects and Limits of Geomagnetic Heading Correction in Deep Learning-Based Pedestrian Dead Reckoning" (Haruya Sukeno and Nobuhiko Nishio, Ritsumeikan University; submitted to the Journal of Information Processing Society of Japan). The position error of deep-learning PDR (RoNIN, EqNIO) comes from speed errors and heading errors. Part of the heading error is a *long-term heading error* that accumulates over minutes (the 300 s centered moving average of the heading error; the rest is the short-term heading error). Without the magnetometer, absolute heading is unobservable, so a long-term part can remain in the output of a velocity network. On the validation data (the sequences used to choose the configuration), EqNIO has a smaller position error than RoNIN, but in this one comparison of two networks no difference in the long-term part was detectable (the interval runs from -0.06 m to +0.08 m; an exploratory diagnosis that uses ground truth). The code adds a *heading correction* that targets this part. It builds on the idea of Ma et al. (2018), shown for foot-mounted inertial navigation, that an undisturbed geomagnetic field gives heading changes that agree with the gyroscope's; here a learned evaluator checks the agreement at straight-walking moments, and only the geomagnetic headings it judges reliable are fused, with a large observation noise, in a Kalman filter. On the validation data the selected headings have a smaller error than existing rules that select among the same candidates, but no position-error difference from these rules was detected. Fusing the direction of the mean magnetic field over the preceding 300 s without selection, after Wang et al. (2022), gave a larger position error than the proposed method on the validation data, failed the non-inferiority criterion on the test data, and did not differ detectably from the proposed method there. On the test sequences, removing the long-term heading error with ground truth lowers RoNIN's median position error from 4.25 m to 3.36 m; the part that geomagnetic heading correction can remove is smaller than this (the value includes the bias of the network output), and the heading correction hardly approaches it: half of the 8 sequences whose long-term error exceeds 10° have 0 or 1 correction points. The heading correction met the non-inferiority criterion (the degradation stays within the variation caused by shifting the inference window) on the 32 test sequences and on 36 walks of NILoc, a public dataset not used in development, so it did not worsen the position error overall, and no improvement is claimed. On NILoc it acted in only one of the two buildings, and the largest degradation on a walk is 1.18 m (7.67 m among the 46 walks of the recordings made with the Tango device). Stronger corrections showed no position-error drop and degraded sequences with small drift. The *position correction* detects revisits from the sequence of place-specific magnetic disturbances and pulls the estimated position toward the earlier estimate of the same place; it lowers the position error on the RoNIN test sequences and on a second public dataset (IDOL), but on the test sequences its difference from a control that matches revisits by estimated position alone is not detectable. The RoNIN test data were also used during development, so they are not a clean hold-out. From the saved per-sequence results, the code builds the main result table with its supplementary tables and Figure 1, and the position-error breakdown for the validation data can be recomputed from cached velocities. The other analyses are given as saved aggregated values (some with per-sequence values); for NILoc, only aggregated values are given and the evaluation was not re-run. The RoNIN, IDOL and NILoc datasets, the pretrained models and the EqNIO code are not included.

## 概要

論文「深層学習PDRにおける地磁気方位補正の効果と限界」（助野 晴哉、西尾 信彦。立命館大学大学院 情報理工学研究科。情報処理学会論文誌に投稿中）のコードと結果。スマートフォンの IMU から歩行軌跡を推定する深層学習 PDR（RoNIN、EqNIO）の位置誤差は、速さの誤差と方位の誤差に分けられる。方位の誤差のうち、数分以上かけて溜まる成分を**長時間の方位誤差**（方位誤差の 300 秒の中心移動平均）、残りを**短時間の方位誤差**と呼ぶ。地磁気を使わないと絶対方位は観測できないので、長時間の方位誤差は速度の推定を改良しても残りうる。設計データでの RoNIN と EqNIO の 1 組の比較では、EqNIO の方が位置誤差は小さいが、長時間の方位誤差による分には差を検出できなかった（差の区間は -0.06 m から +0.08 m。正解を使う探索的な診断）。この誤差を対象に、屋内で地磁気を使う次の 2 つの補正を加える。職場や病院、店舗のように人が同じ建物の中を行き来し、地図や設備なしに長い時間の歩行軌跡を記録する場面を想定する。

- **方位補正**: 乱れていない地磁気から求めた向きの変化はジャイロで測った向きの変化と一致する、という Ma ら（2018。足に装着した慣性航法で示された）の考え方を使う。この原理は Ma らのもので、本論文は、この一致を直進中に学習した評価器で確かめる形にして、地磁気方位の誤差が小さいと予測した地磁気だけを、大きな観測雑音でカルマンフィルタに融合する。直進判定器（GBDT と因果 TCN）が旋回中を除き、補正点評価器（GBDT）が地磁気方位の誤差を予測する。
- **位置補正**: 地磁気の乱れは場所ごとに決まる。地磁気の鉛直成分と水平成分の大きさの並び（直前 8 m）を場所の目印にして自分の再訪を検出し、推定位置を当時の推定位置へ少しずつ寄せる。別の公開データ IDOL でも評価する。

データの呼び名は論文に合わせる: 学習データ（`train`）、設計データ（`design`。被験者が学習データと共通のテスト用の系列。構成の選定に使う）、評価データ（`test`。学習に含まれない被験者のテスト用の系列）。RoNIN の配布フォルダ名との対応は、`train_dataset_1`・`train_dataset_2` が学習データ、`seen_subjects_test_set` が設計データ、`unseen_subjects_test_set` が評価データ。

```
magpdr/          コード（data、backbones、heading、position、evaluation）
paper/           論文の表と図を作るスクリプト
results/         系列ごとの結果（方位補正・位置補正・改善余地・既存手法の参考値）、許容幅の値、保存済みの結果を整理した分析（ablation/ ほか）。各ファイルの説明は results/README.md
configs/         直進判定器・位置補正の設定。キーと論文の記号の対応は configs/README.md
tables/          主結果の表（paper.tables の出力）
external/        第三者のコードとデータの置き場所（RoNIN への修正は PATCHES.md）
```

## 結果の要約

主結果の表は [tables/main_results.md](tables/main_results.md)、位置補正の補足は [tables/position_details.md](tables/position_details.md)。

論文との対応（論文の節・表・図 → このリポジトリ）:

| 論文 | このリポジトリ |
|---|---|
| 表 1（定数と決め方） | [configs/README.md](configs/README.md)（方位補正と位置補正の定数と、設定のキーの対応） |
| 表 4（主結果） | `tables/main_results.md` の最初の表。NILoc の行は [results/niloc_evaluation/main_row.json](results/niloc_evaluation/main_row.json) の集計値をそのまま載せる。論文の表にない行（設計データの方位補正、既存手法 VQF の参考値）も載せている |
| 5.1 節・表 2（位置誤差の内訳） | [results/error_breakdown/README.md](results/error_breakdown/README.md) の表 A（`python -m paper.error_breakdown --split design` で設計データの値を再計算できる）。表 2 の「1 分より長い方位誤差」は方位誤差の 60 秒の中心移動平均。各分の割合（表 C）と EqNIO − RoNIN の差の検定（表 D。Holm 補正は長時間の分と長時間以外の分の 2 本）も同じ README |
| 5.2 節・表 3（補正点の質） | [results/ablation/README.md](results/ablation/README.md) の表 A と、その下の 2 つの詳細表（論文は表 A の 10 通りのうち 8 通りを載せる）。論文の表の「長時間平均」の行と、本文の長時間平均の方式の結果は [results/long_term_average/README.md](results/long_term_average/README.md)。特徴 G を除いた構成の、補正点の誤差の系列ごとの検定は、論文の本文に載せていない補足 |
| 5.3 節・表 4（位置誤差への影響） | `tables/main_results.md`（評価データ。変化した系列だけの結果は補助表）。NILoc は [results/niloc_evaluation/README.md](results/niloc_evaluation/README.md)（集計した値だけ。正解を作る端末の記録 46 歩行の値も本文にある） |
| 5.4 節（方位補正で直せる範囲） | [results/heading_error_analysis/README.md](results/heading_error_analysis/README.md)。長時間の方位誤差は 5.1 節と同じ移動平均（300 秒の中心移動平均。正解の速さが 0.2 m/s 以下の窓は平均に入れない）を、系列ごとの二乗平均平方根で測る。定義は 1 つ |
| 5.5 節（強く直した場合の得と損。本文は数値だけ） | [results/correction_strength/README.md](results/correction_strength/README.md)。群ごとの中央値の表と図の元データ（`figure_data_a011_2.json`。角度の時系列だけで、軌跡は位置なので載せない）は、論文の本文に載せていない補足として残してある |
| 5.6 節（位置補正と、位置の近さだけの照合との比較。照合の定義と RTE の差を含む） | [results/position_control/README.md](results/position_control/README.md) |
| 5.7 節（各部分の寄与。本文は方位補正の部品と、位置補正の D_max を外した行） | `results/ablation/README.md` の表 B（方位補正）と、表 C（位置補正の部品）の D_max を外した行。表 C のほかの行（2 回続く一致を求める条件を外した行を含む）は論文の本文に載せていない補足 |
| 図 1（全体図） | `python -m paper.figures f1` |

論文の本文には載せていない補足: `tables/position_details.md`、[results/attitude_comparison/README.md](results/attitude_comparison/README.md)、`results/headroom/` と `python -m paper.figures s1`（改善余地）、`python -m paper.figures s2`（位置補正の軌跡の例）、`results/ablation/` の表 C の D_max 以外の行と、特徴 G を除いた構成の補正点の誤差の系列ごとの検定、`results/correction_strength/` の群ごとの表と図の元データ、`results/position_control/` の誤った一致の割合と定数の選び直しの表、[results/revisit_gyro_drift/README.md](results/revisit_gyro_drift/README.md)（再訪での方位のずれの測定）、`results/long_term_average/` の窓 300 秒以外の行。各分析の README は、本文に載せた値と補足を分けて書いている。

- 位置誤差の内訳（5.1 節）: 方位誤差の成分を正解で除いて、位置誤差の内訳を調べた（正解を使う診断で、実現できる手法ではない。表 2 の「1 分より長い方位誤差」は 60 秒の中心移動平均）。評価データの RoNIN で、長時間の方位誤差を除くと位置誤差の中央値は 4.25 m から 3.36 m に、差の HL は -0.399 m [-0.694, -0.228] だった。地磁気の方位補正で下げられる幅はこれより小さい（正解で除いた量で、ネットワークの出力の偏りの分も含む）。設計データ 35 系列の合計に対する比で、長時間の分から順に除いたとき、長時間の方位誤差による分は RoNIN で 12%、EqNIO で 14%、方位誤差をすべて除いても残る速さの分は 44% と 49% で、位置誤差の大半は速さの誤差と短時間の方位誤差による。設計データで EqNIO は RoNIN より位置誤差が小さい（差の HL -0.404 m [-0.756, -0.116]、補正前の p 0.012）が、長時間の方位誤差による分の差は +0.016 m [-0.063, +0.077] で検出できず（区間は -0.06 m から +0.08 m に及ぶ）、差は長時間以外の分に現れた（-0.397 m [-0.725, -0.088]）。主の検定はこの 2 本で、Holm 補正後の p は 0.656 と 0.033。長時間以外の分のうち、60 秒から 300 秒の方位誤差による分は -0.256 m（補正前の p 0.019）で EqNIO の方が小さかった（副次の検定）。比較は RoNIN と EqNIO の 1 組だけで、設計データの被験者は RoNIN の学習データにも現れる。EqNIO がどの成分を下げたかは言えない。結論は、長時間の方位誤差を 300 秒の移動平均で表すという切れ目の置き方に依る。
- 補正点の質（5.2 節）: 設計データで、評価器が選んだ補正点の誤差の中央値は 5.1°（付属の姿勢推定を基準）で、候補から選ぶ既存の選び方（磁場の変動で選ぶ規則、残差の検定、地磁気とジャイロの向きの変化の一致を検定する規則）の 10.5° から 15.6° より小さかった。しかしこれらの選び方の位置誤差には、補正なしとの間にも提案との間にも有意な差がなかった。選ばずに直前 300 秒の平均磁場の向きを融合する方式（Wang らの考え方に倣ったもの。[results/long_term_average/README.md](results/long_term_average/README.md)）は、観測の誤差の中央値は 6.4° だったが、設計データで位置誤差が提案より大きかった（差の HL は RoNIN で +0.256 m [+0.003, +0.645]、EqNIO で +0.441 m [+0.137, +0.867]。補正前の p は 0.048 と 0.007）。窓 300 秒の設定をそのまま評価データに当てると、補正なしに対する非劣性の基準を満たさず（HL は -0.039 m [-0.154, +0.113] と +0.014 m [-0.120, +0.170]。w を超えて悪化した系列は 7 と 12、最悪は +3.55 m と +2.42 m）、提案との差は検出できなかった。評価器から、通路が主に直交する建物を仮定する特徴 G を除いて学習し直すと、誤差の中央値は 6.4° で、候補から選ぶ既存の選び方より小さく提案より大きかった。位置誤差は、補正なしに対する HL の区間の上限が RoNIN で +0.036 m と許容幅（0.0295 m）を超え、提案との差は検出できなかった（探索的な比較）。
- 位置誤差への影響（5.3 節）: 方位補正は、RoNIN と EqNIO のどちらに加えても、評価データで位置誤差の悪化を、推論の窓の区切りをずらすだけで生じる揺れ（許容幅 δ = 0.0295 m）と同程度に抑えた（補正なしに対する非劣性の基準を満たした）が、有意な改善は示せなかった（差の HL はほぼ 0）。評価データ 32 系列のうち 15 系列は変化がなく、最悪の系列は +0.15 m（EqNIO）悪化した。位置誤差が変化した系列だけで同じ計算をすると、評価データでは HL の 95% 信頼区間の上限が許容幅を下回ったが、設計データ（21 系列）では、差の HL は改善の向きだが、信頼区間の上限が +0.09 m で許容幅を超えたので、悪化が許容幅に収まるとは示せなかった（`tables/main_results.md` の補助表）。特徴 G は通路が主に直交する建物を仮定する。曲がった通路や広い空間での効果は確かめていない。構成の違う方位補正を IDOL で 1 回試した範囲では、補正なしとの位置誤差の差を検出できなかった（この試行の結果は、このリポジトリに含めていない）。
- NILoc（5.3 節、開発に使っていない別の公開データ）: 大学の建物と事務所の評価用の歩行 36 本（IMU の端末の記録。事務所 17・大学の建物 19）で、RoNIN に方位補正を加えた。許容幅は NILoc の開発用の歩行から測った δ = 0.0159 m、大きな変化の目安は w = 0.0434 m。位置誤差の中央値は補正なしの 7.43 m が 7.48 m になり、差の HL は -0.004 m [-0.973, +0.000]（正確な 95% 区間）で、非劣性の基準を満たした。改善 13・悪化 4・変化なし 19 歩行で、w を超えて悪化した歩行が 4 あり、最悪は +1.18 m。**改善は主張しない**（評価の前に決めた判定は、悪化させないこと）。補正が作用した（補正角が 0 でない）のは大学の建物の 17 歩行だけで（その HL は -1.26 m [-4.08, -0.06]）、事務所では補正点がほとんど選ばれず、位置誤差は何も変わらなかった。事務所については何も変えなかったとしか言えず、2 つの建物で確かめたとは言えない。被験者の群は 4 つなので、被験者単位の検定の p は最小でも 0.125 で、0.05 を下回ることはない（実際の p は 0.25。この値は論文の本文に載せていない）。差は一部の歩行と被験者に偏る（評価のあとの探索的な集計。改善の合計の 59% は改善が大きい 2 歩行による）。EqNIO でも同じ向きだった（全歩行の HL -0.107 m [-0.906, +0.000]）。正解を作る端末（Tango）の記録 46 歩行では、差の HL は +0.000 m で、補正が働いた 25 歩行に限ると区間の上限が +0.040 m と許容幅を超え、最も悪化した歩行は +7.67 m だった。評価用の歩行は 1 回使用済みで、このリポジトリでは再実行していない。集計した値だけを載せる（NILoc のデータの利用条件は「データとモデルの入手先」）。
- 方位補正で直せる範囲（5.4 節）: 長時間の方位誤差は 5.1 節と同じ移動平均（300 秒の中心移動平均。正解の速さが 0.2 m/s 以下の窓は平均に入れない）で求め、系列ごとの二乗平均平方根で測った。定義は 1 つである。補正なしの値の中央値は、設計データで 4.0°、評価データで 6.2° だった。評価データ（評価のあとに加えた集計）で 10° を超える 8 系列では、中央値が補正なしの 16.4° から補正後の 16.0° で、そのうち 4 系列は補正点が 0 点か 1 点だった。
- 強く直した場合（5.5 節、探索的）: 採用した設定の代わりに、観測雑音を小さくした場合と、直近 3 点の中央値に補正角を合わせ直す場合を、設計データと学習データで試した。長時間の方位誤差の大きい学習データの群では誤差が下がる傾向が見えたが、多重比較の補正後は有意でなく、位置誤差の低下を系列ごとの検定で示せた群は無かった。誤差の小さい群では位置誤差が悪化した。評価データでは試していない。
- 位置補正（5.6 節、表 4）: 評価データで RoNIN と EqNIO のどちらの位置誤差も有意に下げた。別のデータ IDOL（130 系列、3 つの建物）でも、構成を変えずに評価し、位置誤差の中央値は RoNIN で 8.83 m から 7.54 m、EqNIO で 9.11 m から 8.02 m に下がった（Holm 補正した p < 0.001）。悪化した系列も残る（表の最悪・w 超の欄）。RTE（60 秒の相対誤差）は、評価データでは RoNIN・EqNIO とも有意な差がなかった。IDOL では、RoNIN でわずかに下がり（中央値は 6.29 m から 6.26 m、HL -0.098 m、多重比較の補正前の p = 0.012）、EqNIO では有意な差がなかった（`tables/main_results.md` の RTE の補助表）。
- 位置の近さだけの照合との比較（5.6 節）: 比べる相手は、地磁気の並びの代わりに、推定位置の並びの近さで一致とみなす照合（直前 8 m の窓の補正済みの推定位置と、過去の窓の推定位置の平均距離が閾値未満なら一致。一致のあとの寄せ方は提案と同じ。定数は設計データと学習データで選び直し、学習データの RTE が有意に悪化しない定数に限った）。評価データでは、位置誤差の差（提案 − 対照）を RoNIN でも EqNIO でも検出できなかった。RTE は提案の方が大きく、差は +0.147 m（RoNIN）と +0.153 m（EqNIO）で、補正前の p は 0.008 と 0.014 だった。IDOL では RoNIN だけ提案が有意に小さかったが、被験者単位では検出できなかった。論文の本文に載せていない補足として、提案の誤った一致は位置の近さだけの照合より少ないが、提案には位置の絞り込みと距離の上限もあり、地磁気だけの働きとは言えない。
- 再訪での方位のずれの測定（論文の本文に載せていない補足、探索的）: 同じ向きの再訪の組からジャイロのずれの変化を測れたのは、設計データの 35 系列中 22 系列で、歩行時間の中央値の 1.4% だった。この測定をカルマンフィルタに加えると、設計データでは長時間の方位誤差の中央値が 4.44° から 3.70° に下がったが、Holm 補正後の p は 0.046 と境に近く、系列を 1 つずつ除くと有意でなくなる場合がある。評価データでは差を検出できなかった。検出力は低く、効果がないとは言えない。提案の構成には入れていない。
- 各部分の寄与（5.7 節、設計データ）: 方位補正から 4 m の円形平均を外すと、補正点の誤差の中央値は 5.1° から 8.7° に増え、提案を引いた位置誤差の HL は RoNIN で +0.029 m、EqNIO で +0.036 m だった（EqNIO は Holm 補正後 p 0.022 で有意）。直進判定器を外すと補正点は 231 点から 434 点に増えたが、位置誤差の差は検出できなかった（-0.015 m と -0.003 m）。評価データで直進と判定した区間の 10.52% は直進でなかった（この値の元の集計は、このリポジトリに含めていない）。位置補正では、照合の距離の上限 D_max を外すと位置誤差は RoNIN と EqNIO のどちらでも提案より有意に小さくなった（Holm 補正後 p < 0.001 と 0.006）が、w を超えて悪化した系列が EqNIO で 2 から 5 に増え、D_max は評価の前に決めたので変えていない。表は `results/ablation/README.md`。
- 論文の本文に載せていない補足: 地磁気を常に使う姿勢（VQF 9 軸、Android の rotation vector の記録のまま）で入力を座標に直し、学習済みのモデルで推論し直すと、評価データの RoNIN で位置誤差の中央値は補正なしの 4.25 m から 11.22 m と 13.69 m に悪化し、悪化した系列は 32 系列中 29 と 30 だった。集計した値だけを [results/attitude_comparison/README.md](results/attitude_comparison/README.md) に載せる。
- 追加の比較と分析（位置誤差の内訳、補正点の選び方の追加、長時間平均の方式との比較、補正の強さ、再訪での測定、位置の近さだけの照合との対照）は、設計データ・学習データを使った探索的な結果が中心である。評価データは、開発の途中の評価にも使っており、一度も見ていないデータではない（NILoc は開発に使っていないが、評価用の歩行は 1 回使用済みで、新たな確証に使えない）。地磁気とジャイロの向きの変化の一致を検定する規則は、その考え方を本論文の量に置き換えたもので、原著の実装そのものではない。長時間平均の方式も、磁場の長時間平均を基準にする部分だけを倣ったもので、Wang らの手法の全体は再実装していない。IDOL での方位補正は、構成の違う 1 回の試行だけである。評価器の目的変数と補正点の誤差の基準にした付属の姿勢推定にも、10 分の歩行で 5° から 10° のずれが残るとされる。

## 必要な環境

- Python 3.11。`pip install -r requirements.txt`。
- torch 2.13.0 は別に入れる。Linux/WSL2: `pip install torch==2.13.0`（GPU が古い場合は `--index-url https://download.pytorch.org/whl/cu126`）。Mac: 同じコマンド（MPS）。
- 図の日本語フォント（IPAexGothic など）。`PAPER_FIG_FONT=<ttf のパス>` で指定できる。

## データとモデルの入手先

次はこのリポジトリに含めない。各自が配布元から取得し、その条件に従う。

| 対象 | 入手元 | 置き場所 | 条件 |
|---|---|---|---|
| RoNIN データ | FRDR, doi:10.20383/102.0543 | リポジトリの隣の `Data/`（`train_dataset_1`、`train_dataset_2`、`seen_subjects_test_set`、`unseen_subjects_test_set`） | 非商用・研究目的の独自ライセンス |
| RoNIN 事前学習済みモデル | 同上 | `models/ronin_resnet/checkpoint_gsn_latest.pt` | 同上 |
| RoNIN コード | https://github.com/Sachini/ronin の commit `805b7f0f28bb164ce89ada9ac05a9470dbe3d715` | `external/ronin/`（[PATCHES.md](external/PATCHES.md) の修正を当てる） | GPL-3.0 |
| EqNIO コードと重み | https://github.com/RoyinaJayanth/EqNIO | `external/eqnio/`（重みは `checkpoints/Ronin_o2/checkpoint_38.pt`） | ライセンスの表示なし。同梱しない |
| IDOL データ | Zenodo, doi:10.5281/zenodo.4484093（`building1.zip`〜`building3.zip`） | `external/idol_dataset/building{1,2,3}/`（展開する） | CC BY 4.0 |
| NILoc データ | Herath ら（CVPR 2022）の配布元。このリポジトリは取得方法を案内しない（利用条件に同意して各自が入手する） | リポジトリの外 | 非営利の研究に限る。複製や変更したものを第三者に渡さない |

IDOL: S. Sun, D. Melamed, K. Kitani, "IDOL: Inertial Deep Orientation-estimation and Localization," AAAI 2021（データは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。`results/position_correction/idol.json` の系列ごとの数値は、このデータを変換したもの（単位・軸・始点の向きの合わせ、100 Hz → 200 Hz。`magpdr/data/idol_dataset.py`）から計算した。

NILoc: Herath, Caruso, Liu, Chen, Furukawa, "Neural Inertial Localization," CVPR 2022, pp. 6594–6603。データの利用条件は、**非営利の研究に限り、複製や変更したものを第三者に渡さない**ことである。このリポジトリには NILoc のデータも、歩行ごとの値・歩行の名前・座標・軌跡も含めず、方位補正の評価の**集計した値だけ**（`results/niloc_evaluation/`）を載せる。NILoc の評価のコードは含めておらず、評価用の歩行は 1 回使用済みなので、このリポジトリでは再実行していない（再実行すると、評価の前に手順を決めた評価ではなくなる）。評価の手順は [results/niloc_evaluation/README.md](results/niloc_evaluation/README.md) に書いた。

## 再現の手順

リポジトリの根で実行する。`results/ablation/`、`results/attitude_comparison/`、`results/heading_error_analysis/`、`results/correction_strength/`、`results/revisit_gyro_drift/`、`results/position_control/` は、保存済みの集計を整理した結果（集計した値と系列ごとの値）で、このリポジトリのコマンドでは再現できない。`results/niloc_evaluation/` は NILoc の集計した値だけで、評価のコードもデータも含めず、再実行していない（再現できない）。`results/error_breakdown/` の設計データの分は、下の手順 3 の 10 で再計算できる。

**1. 保存済みの結果から表と図を作る**（データ不要）

```bash
python -m paper.tables         # 主結果の表 -> tables/main_results.md・.csv、位置補正の補足 -> tables/position_details.md
python -m paper.figures all    # 図 1（全体図）と、補足の図 s1（改善余地）・s2（位置補正の軌跡の例）-> figures/
```

補足の図 s2 は、軌跡の座標の配列（`results/position_correction/trajectories_test.json`）を載せていないので、`all` では飛ばされる。評価データを使って `python -m paper.export_revisit_trajectories` で配列を作ってから `python -m paper.figures s2` で描く（`figures/s2_revisit_examples.pdf`）。強く直した場合の例の図（論文の本文からは外した）は軌跡の位置が要るので描かない。元データのうち角度の時系列だけを `results/correction_strength/figure_data_*.json` に載せる。

**2. キャッシュから評価をやり直す**（学習済みモデルと中間キャッシュが要る。設計データ）

```bash
python -m magpdr.heading.evaluate --split design --out /tmp/heading_design.json     # 方位補正
python -m magpdr.position.evaluate --split design --out /tmp/position_design.json   # 位置補正
```

`--out` を省くと、出力先は `results/heading_correction/design.json`・`results/position_correction/design.json` で、保存済みの結果を上書きする。保存済みの結果と比べるときは、上のように別の場所に書く。評価データは `--split test`、IDOL の位置補正は `--split idol`（変換と推論を済ませておく）。

**3. 生データから作り直す**（RoNIN のデータ・コード・事前学習済みモデル、EqNIO のコードと重み、IDOL のデータが要る。学習が長い）

以下は順に実行する。`Data/` は RoNIN のデータ、`<系列一覧>` は分割のフォルダにある系列フォルダの名前を 1 行に 1 つ書いたテキスト（例: `ls -d ../Data/seen_subjects_test_set/*/ | xargs -n1 basename > list_design.txt`）。

1. 速度のキャッシュ（RoNIN）: 分割ごとに `python -m magpdr.backbones.ronin_inference ../Data/<フォルダ> <系列一覧> cache/vel_<名前> --device cpu`。フォルダと名前の対応は、`train_dataset_1` → `vel_train_dataset_1`、`train_dataset_2` → `vel_train_dataset_2`、`seen_subjects_test_set` → `vel_design`、`unseen_subjects_test_set` → `vel_test`。EqNIO は `python -m magpdr.backbones.eqnio_inference o2 {design,test} --device cpu`（`cache/heading_correction/eqnio_o2/vel_{design,test}` に書く）。
2. 直進判定器の入力: `magpdr.heading.straight_detector` の `label_build`、`window_features ../Data cache/window_features 100000`（3 つ目は 1 回の実行の時間の上限 [秒]。途中で止まったら再実行し、`ALL DONE` が出るまで繰り返す）、`gait_features`、`imu_cache`、`causal_gait_features --split train design test`、`window_layout --split train design test`
3. 直進判定器の学習: `gbdt_train`、`tcn_train <シード>`（シード 0・1・2）、`select_threshold`（出力の閾値を `configs/straight_detector.json` の `threshold_p_turn` に入れる）。`gbdt_predict check`・`tcn_predict check` は、学習データだけで学習したモデルの設計データへの予測が学習時の保存値と一致することを確かめる。評価データへの適用用に `gbdt_train --final`、`tcn_train <シード> --final`、`gbdt_predict test`、`tcn_predict test`
4. 補正点評価器: `magpdr.heading.fix_evaluator` の `base_cache_builder --test`（学習・設計・評価データの基礎キャッシュ）、`base_cache --all`（姿勢を `game_rv` に固定した版）、`feature_cache`、`train`
5. カルマンフィルタの定数と許容幅: `magpdr.heading.kalman.drift_statistics`。許容幅は、`magpdr.evaluation.fluctuation_margin_infer 3` と `fluctuation_margin_infer 5`（推論窓の開始位置を 3・5 フレームずらして設計データを再推論する）のあと `magpdr.evaluation.fluctuation_margin`
6. 評価: 2 の 2 つのコマンド（`--out` を省くと保存済みの結果を上書きする）
7. IDOL: `python -m magpdr.data.idol_dataset`（`external/idol_dataset/` を RoNIN の形式に変換して `cache/idol/converted/` に書く）、`python -m magpdr.backbones.ronin_inference cache/idol/converted cache/idol/converted/list.txt cache/idol/vel_ronin --device cpu`、`python -m magpdr.backbones.eqnio_inference o2 --root cache/idol/converted --list cache/idol/converted/list.txt --out cache/idol/vel_eqnio --device cpu`、評価は `python -m magpdr.position.evaluate --split idol`
8. 既存手法（VQF 9 軸）の参考値: `python -m magpdr.backbones.vqf_attitude_inference {design,test}`、`python -m magpdr.evaluation.vqf_reference --split {design,test}`
9. 補足の図 s1（改善余地）のデータ: `python -m paper.headroom_data --split {train,design,test}`
10. 位置誤差の内訳（5.1 節・表 2）の設計データの分: `python -m paper.error_breakdown --split design`（手順 1 の速度のキャッシュと RoNIN のデータが要る。出力は既定で `results/error_breakdown/rerun_design.json` で、保存済みの結果は上書きしない）。評価データの RoNIN の値は、`results/headroom/ideal_correction_test.json` に保存済みの系列ごとの ATE から求めたもので、評価データへの再実行はしていない

手順 3 のコマンドは、引数までコードに合わせて書いたが、全工程を通して再実行して確かめてはいない。学習し直したモデルは、CUDA と CPU の違いなどで、保存済みの結果と完全には一致しない。速度のキャッシュは `--device cpu` で作る。torch を import するプロセスで lightgbm の学習をすると不具合が出た環境があるため、GBDT と TCN の学習は別のプロセスで行う。出力先のディレクトリを作らないスクリプトがあるので、`results/straight_detector/preds`、`figures` などは先に作っておく。

## ライセンス

- このリポジトリは GPL-3.0-only（[LICENSE](LICENSE)）。コード（`magpdr/`、`paper/`）は RoNIN（GPL-3.0）のコードに依存する。`configs/` の設定ファイル（定数）もコードと同じ GPL-3.0-only とする。
- ただし、`results/`（保存済みの結果を整理した分析を含む）と `tables/` の、RoNIN の系列に関する数値（ATE など）は、RoNIN のデータから計算した。GPL に優先してデータ提供元の条件に従い、**研究目的のみ**で使うこと。座標の配列・生データ・学習済みモデルは含めない。
- `results/position_correction/idol.json` と、`tables/` の IDOL の行は、IDOL データ（CC BY 4.0）から計算した数値で、上の引用と変更の明示のもとで使える。
- `results/niloc_evaluation/` と、`tables/` の NILoc の行は、NILoc のデータから計算した集計値で、NILoc の利用条件（非営利の研究に限る。複製や変更したものを第三者に渡さない）に従って**研究目的のみ**で使うこと。NILoc のデータ、歩行ごとの値、座標は含めない。

## 引用

- このリポジトリ: [CITATION.cff](CITATION.cff)
- RoNIN: S. Herath, H. Yan, Y. Furukawa, "RoNIN: Robust Neural Inertial Navigation in the Wild: Benchmark, Evaluations, & New Methods," ICRA 2020. データは研究目的のみ。
- EqNIO: R. K. Jayanth, Y. Xu, Z. Wang, E. Chatzipantazis, K. Daniilidis, D. Gehrig, "EqNIO: Subequivariant Neural Inertial Odometry," ICLR 2025.
- IDOL: S. Sun, D. Melamed, K. Kitani, "IDOL: Inertial Deep Orientation-estimation and Localization," AAAI 2021. データ: doi:10.5281/zenodo.4484093（CC BY 4.0）。
- NILoc: Herath, Caruso, Liu, Chen, Furukawa, "Neural Inertial Localization," CVPR 2022, pp. 6594–6603. データは非営利の研究に限る（上の「データとモデルの入手先」）。
- 磁場の長時間平均を方位の基準にする方式: Y. Wang, J. Kuang, Y. Li, X. Niu, "Magnetic Field-Enhanced Learning-Based Inertial Odometry for Indoor Pedestrian," IEEE Transactions on Instrumentation and Measurement, vol. 71, 2022.
- 地磁気とジャイロの向きの変化の一致で地磁気を選ぶ考え方: M. Ma, Q. Song, Y. Gu, Z. Zhou, "Use of Magnetic Field for Mitigating Gyroscope Errors for Indoor Pedestrian Positioning," Sensors 18(8), 2592 (2018).
- VQF: D. Laidig, T. Seel, "VQF: Highly accurate IMU orientation estimation with bias estimation and magnetic disturbance rejection," Information Fusion 91 (2023).
