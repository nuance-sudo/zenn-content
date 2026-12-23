---
title: "Chronos-3で富山の人流予測してみた"
emoji: "🐟"
type: "tech"
topics: ["chronos", "時系列予測", "時系列基盤モデル", "BuriKaigi", "aws"]
published: false
---

## はじめに

2026 年 12 月、Amazon から時系列予測の基盤モデル「Chronos-3」が公開されました。

過去のデータを渡すだけで、追加学習なしに未来の値を予測できます。

せっかくなので、富山市が公開している AI カメラの人流データを使って、今日の街の人通りを予測してみました。

軽量モデルの Mini なら、手元の CPU でも 26〜27 地点の 1 日分をまとめて **平均 1.66 秒** で予測できました（初期化を除く）。

## 富山市の AI カメラで何が分かるか

富山市の AI カメラは、各地点を 1 時間に何人が通ったかを記録しています。たとえば、買い物の行きと帰りに同じ場所を通ると、1 人でも 2 人分。これが今回予測する「延べ通過数」です。

https://www.city.toyama.lg.jp/business/shokogyo/1010599/1012303.html

公開 CSV には 27 地点（地点 ID `01`〜`27`）のデータが入っています。内訳は富山駅周辺の 13 地点（カメラ 24 台）と、総曲輪・西町などの中心商店街周辺の 14 地点（28 台）です。

ちなみに「総曲輪」、これで「そうがわ」と読みます。人通りよりも、読み方を当てるほうが難しいかもしれません。

![富山駅周辺（地点1〜13）](/images/kanburi-chronos3-toyama/toyama-station-cameras.png)

*富山駅周辺（地点1〜13）。出典：[富山市 AI カメラシステム](https://toyama-ai.com/toyama_aicamera/data.html)（地図データ：Map Data © Google）*

![総曲輪・西町周辺（地点14〜27）](/images/kanburi-chronos3-toyama/sogawa-cameras.png)

*総曲輪・西町周辺（地点14〜27）。出典：[富山市 AI カメラシステム](https://toyama-ai.com/toyama_aicamera/data.html)（地図データ：Map Data © Google）*

## Chronos-3 で人通りを予測する

Chronos-3 は、大量の時系列データで事前学習した予測モデルです。手元のデータで追加学習をせずに先の値を予測する方法を「ゼロショット予測」と呼びます。

前世代の Chronos-2 でも、複数の時系列をまとめて予測したり、曜日や降水予報といった外部の情報（共変量）を加えたりできました。

今回気になったのは、**手元の CPU だけで、富山の人通りをどこまで当てられるか** です。そこで、Chronos-3 の Mini・Small・Base を同じ条件で比べてみました。後半では、文章で予測を調整できる「テキストステアリング」も試します。

| 今回使ったモデル | パラメータ数 | ファイルサイズの目安 |
| --- | ---: | ---: |
| Mini | 46M | 約 93 MB |
| Small | 156M | 約 311 MB |
| Base | 473M | 約 947 MB |

### 昨日までの 28 日分で今日を予測する

[富山市 AI カメラシステム](https://toyama-ai.com/toyama_aicamera/)では、昨日のデータが今日の午前 1 時ごろに公開されます。そこで、昨日までの 28 日分（672 時間）を Chronos-3 に入力し、今日 1 日分（24 時間）を予測する設定にしました。

朝のうちに予測が出れば、たとえば飲食店の店長がランチの仕込み量を決めるときに、予約数や過去の売れ行きとあわせて参考にできそうです。

カメラの観測時間は 5 時から 24 時までです。観測していない 0〜4 時台は通過数が分からないため、実際に 0 人だった時間と区別できるよう、時刻を詰めずに欠測のまま残しました。答え合わせに使うのは 5〜23 時台の 19 時間です。

```mermaid
flowchart LR
    A["過去 28 日分の実測（11/7〜12/4）"] --> B["Chronos-3 で CPU 推論"]
    B --> C["12/5 の各時刻の中央値を予測"]
```

Chronos-3 は各時刻の通過数を確率分布で返します。今回はその中央値を予測値として使い、負になった値だけを 0 に丸めました。

### Python での実装

CPU 版の PyTorch と `chronos-forecasting` をインストールします。

```bash
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
pip install chronos-forecasting==3.0.0 transformers==5.14.1 pandas
```

まずは Mini を使い、地点ごとにその地点の通過数だけで予測してみます（単変量のゼロショット予測です）。`Chronos3Pipeline` に `device_map="cpu"` を指定すれば CPU で推論できます。欠測も `float("nan")` のまま渡せるので、観測時間外のデータを無理に埋める必要がありません。

```python
import torch
from chronos import Chronos3Pipeline

torch.set_num_threads(1)

pipeline = Chronos3Pipeline.from_pretrained(
    "amazon/chronos-3-mini",
    device_map="cpu",
    dtype=torch.float32,
)

# contexts は地点ごとの過去 28 日分（672 時間）
# 欠測は float("nan")、全枠欠測の地点は除く
# shape: (num_sites, 1, 672)
inputs = torch.tensor(contexts, dtype=torch.float32).unsqueeze(1)

with torch.inference_mode():
    outputs = pipeline.predict(
        inputs,
        prediction_length=24,  # 当日 24 時間分
        cross_learning=False,
        context_upsampling=False,
        snap_integers=False,
    )

median_idx = pipeline.quantiles.index(0.5)
# 各地点の 24 時間分の中央値を取り出し、負値は 0 に丸める
today_medians = [
    [max(0.0, v) for v in output[0, median_idx].tolist()]
    for output in outputs
]
```

## 過去 4 週平均と Chronos-3 を比べてみる

以前保存しておいた富山市の時間別の通過数に、[市の公開データベース](https://toyama-ai.com/toyama_aicamera/db/)から追加で取得した分を合わせ、2026 年のデータで予測を繰り返しました。どの日も、その日の朝に前日分のデータが届いた想定で予測しています。

### 12 月 5 日（土）の予測

土曜日に 1 時間だけ、試験出店の候補地を下見に行くなら、何時ごろがよさそうでしょうか。総曲輪フェリオ（地点17）と富山駅構内南側（地点6）で、人通りのピークを見比べてみます。

予測のずれは人数と割合で比べました。どちらも小さいほど正確です。

- **MAE（平均絶対誤差）** は予測と実測の差の絶対値を平均した値です。1 地点・1 時間あたり平均で何人ずれたかが分かります。
- **WAPE** は絶対誤差の合計を実測の合計で割って百分率（%）にした指標です。ここでは地点ごと・時刻ごとに絶対誤差を求めてから合計します。

下のグラフで地点と予測方法を切り替えると、折れ線と一緒に MAE と WAPE も変わります。オレンジの縦線は 1 時間ごとの絶対誤差です。

```html-embed
<div class="kd" lang="ja">
<div class="when">2026年12月5日（土）｜5〜23時台の通過数</div>
<input type="radio" id="kd17" name="places" aria-label="総曲輪フェリオ（地点17）" checked><input type="radio" id="kd06" name="places" aria-label="富山駅構内南側（地点6）">
<div class="places"><label for="kd17">総曲輪フェリオ（地点17）</label><label for="kd06">富山駅構内南側（地点6）</label></div>
<input type="radio" id="kdaverage" name="models" aria-label="4週平均"><input type="radio" id="kdmini" name="models" aria-label="Mini" checked><input type="radio" id="kdsmall" name="models" aria-label="Small"><input type="radio" id="kdbase" name="models" aria-label="Base">
<div class="models"><label for="kdaverage">4週平均</label><label for="kdmini">Mini</label><label for="kdsmall">Small</label><label for="kdbase">Base</label></div>

<div class="scene p17average">
<div class="stats">
<div><span>MAE</span><b>123.86 人</b></div>
<div><span>WAPE</span><b>25.98%</b></div>
</div>
<div class="leg"><i></i>実測<i></i>予測<i></i>絶対誤差</div>
<div class="plot">
<div class="guide" style="top:0.000%"><span>1,500</span></div><div class="guide" style="top:33.333%"><span>1,000</span></div><div class="guide" style="top:66.667%"><span>500</span></div><div class="guide" style="top:100.000%"><span>0</span></div>
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="総曲輪フェリオ（地点17）の実測と4週平均の予測。実測のピークは14時台、予測は14時台。">
<path d="M0 129.98V126.28 M20 126.81V123.22 M40 125.84V121.84 M60 120.03V119.04 M80 113.87V110.73 M100 80.17V89.67 M120 57.55V79.40 M140 54.74V73.22 M160 54.12V73.08 M180 28.95V64.99 M200 45.32V69.63 M220 59.58V76.03 M240 61.69V77.59 M260 91.61V91.06 M280 95.04V106.24 M300 103.84V115.08 M320 119.06V118.34 M340 122.67V123.31 M360 120.12V125.93" stroke="var(--err)" stroke-width="2" vector-effect="non-scaling-stroke" fill="none" opacity=".68"/>
<polyline points="0,129.98 20,126.81 40,125.84 60,120.03 80,113.87 100,80.17 120,57.55 140,54.74 160,54.12 180,28.95 200,45.32 220,59.58 240,61.69 260,91.61 280,95.04 300,103.84 320,119.06 340,122.67 360,120.12" fill="none" stroke="var(--ink)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
<polyline points="0,126.28 20,123.22 40,121.84 60,119.04 80,110.73 100,89.67 120,79.40 140,73.22 160,73.08 180,64.99 200,69.63 220,76.03 240,77.59 260,91.06 280,106.24 300,115.08 320,118.34 340,123.31 360,125.93" fill="none" stroke="var(--pred)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>
</svg>
<i style="left:50.000%;top:21.933%;background:var(--ink)"></i><i style="left:50.000%;top:49.233%;background:var(--pred)"></i><span class="hour" style="left:0.000%">5時</span><span class="hour mid" style="left:16.667%">8時</span><span class="hour" style="left:33.333%">11時</span><span class="hour mid" style="left:50.000%">14時</span><span class="hour" style="left:66.667%">17時</span><span class="hour mid" style="left:83.333%">20時</span><span class="hour" style="left:100.000%">23時</span>
</div>
<div class="ends">
<div>実測のピーク<b>14時台　1,171人</b></div>
<div>予測のピーク<b>14時台　762人</b></div>
</div>
<div class="note">絶対誤差の合計 2,353.2 人 ／ 実測の合計 9,057 人</div>
</div>
<div class="scene p17mini">
<div class="stats">
<div><span>MAE</span><b>67.34 人</b></div>
<div><span>WAPE</span><b>14.13%</b></div>
</div>
<div class="leg"><i></i>実測<i></i>予測<i></i>絶対誤差</div>
<div class="plot">
<div class="guide" style="top:0.000%"><span>1,500</span></div><div class="guide" style="top:33.333%"><span>1,000</span></div><div class="guide" style="top:66.667%"><span>500</span></div><div class="guide" style="top:100.000%"><span>0</span></div>
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="総曲輪フェリオ（地点17）の実測とMiniの予測。実測のピークは14時台、予測は14時台。">
<path d="M0 129.98V125.63 M20 126.81V124.73 M40 125.84V121.06 M60 120.03V117.36 M80 113.87V108.86 M100 80.17V82.17 M120 57.55V67.38 M140 54.74V54.89 M160 54.12V54.49 M180 28.95V51.00 M200 45.32V57.13 M220 59.58V67.64 M240 61.69V73.21 M260 91.61V86.47 M280 95.04V102.72 M300 103.84V113.16 M320 119.06V119.22 M340 122.67V123.53 M360 120.12V124.87" stroke="var(--err)" stroke-width="2" vector-effect="non-scaling-stroke" fill="none" opacity=".68"/>
<polyline points="0,129.98 20,126.81 40,125.84 60,120.03 80,113.87 100,80.17 120,57.55 140,54.74 160,54.12 180,28.95 200,45.32 220,59.58 240,61.69 260,91.61 280,95.04 300,103.84 320,119.06 340,122.67 360,120.12" fill="none" stroke="var(--ink)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
<polyline points="0,125.63 20,124.73 40,121.06 60,117.36 80,108.86 100,82.17 120,67.38 140,54.89 160,54.49 180,51.00 200,57.13 220,67.64 240,73.21 260,86.47 280,102.72 300,113.16 320,119.22 340,123.53 360,124.87" fill="none" stroke="var(--pred)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>
</svg>
<i style="left:50.000%;top:21.933%;background:var(--ink)"></i><i style="left:50.000%;top:38.635%;background:var(--pred)"></i><span class="hour" style="left:0.000%">5時</span><span class="hour mid" style="left:16.667%">8時</span><span class="hour" style="left:33.333%">11時</span><span class="hour mid" style="left:50.000%">14時</span><span class="hour" style="left:66.667%">17時</span><span class="hour mid" style="left:83.333%">20時</span><span class="hour" style="left:100.000%">23時</span>
</div>
<div class="ends">
<div>実測のピーク<b>14時台　1,171人</b></div>
<div>予測のピーク<b>14時台　920人</b></div>
</div>
<div class="note">絶対誤差の合計 1,279.4 人 ／ 実測の合計 9,057 人</div>
</div>
<div class="scene p17small">
<div class="stats">
<div><span>MAE</span><b>74.27 人</b></div>
<div><span>WAPE</span><b>15.58%</b></div>
</div>
<div class="leg"><i></i>実測<i></i>予測<i></i>絶対誤差</div>
<div class="plot">
<div class="guide" style="top:0.000%"><span>1,500</span></div><div class="guide" style="top:33.333%"><span>1,000</span></div><div class="guide" style="top:66.667%"><span>500</span></div><div class="guide" style="top:100.000%"><span>0</span></div>
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="総曲輪フェリオ（地点17）の実測とSmallの予測。実測のピークは14時台、予測は14時台。">
<path d="M0 129.98V127.88 M20 126.81V125.53 M40 125.84V121.06 M60 120.03V116.62 M80 113.87V109.00 M100 80.17V82.38 M120 57.55V68.57 M140 54.74V59.07 M160 54.12V58.85 M180 28.95V54.05 M200 45.32V57.64 M220 59.58V65.69 M240 61.69V71.67 M260 91.61V85.26 M280 95.04V102.29 M300 103.84V112.82 M320 119.06V120.13 M340 122.67V124.63 M360 120.12V126.46" stroke="var(--err)" stroke-width="2" vector-effect="non-scaling-stroke" fill="none" opacity=".68"/>
<polyline points="0,129.98 20,126.81 40,125.84 60,120.03 80,113.87 100,80.17 120,57.55 140,54.74 160,54.12 180,28.95 200,45.32 220,59.58 240,61.69 260,91.61 280,95.04 300,103.84 320,119.06 340,122.67 360,120.12" fill="none" stroke="var(--ink)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
<polyline points="0,127.88 20,125.53 40,121.06 60,116.62 80,109.00 100,82.38 120,68.57 140,59.07 160,58.85 180,54.05 200,57.64 220,65.69 240,71.67 260,85.26 280,102.29 300,112.82 320,120.13 340,124.63 360,126.46" fill="none" stroke="var(--pred)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>
</svg>
<i style="left:50.000%;top:21.933%;background:var(--ink)"></i><i style="left:50.000%;top:40.947%;background:var(--pred)"></i><span class="hour" style="left:0.000%">5時</span><span class="hour mid" style="left:16.667%">8時</span><span class="hour" style="left:33.333%">11時</span><span class="hour mid" style="left:50.000%">14時</span><span class="hour" style="left:66.667%">17時</span><span class="hour mid" style="left:83.333%">20時</span><span class="hour" style="left:100.000%">23時</span>
</div>
<div class="ends">
<div>実測のピーク<b>14時台　1,171人</b></div>
<div>予測のピーク<b>14時台　886人</b></div>
</div>
<div class="note">絶対誤差の合計 1,411.1 人 ／ 実測の合計 9,057 人</div>
</div>
<div class="scene p17base">
<div class="stats">
<div><span>MAE</span><b>86.80 人</b></div>
<div><span>WAPE</span><b>18.21%</b></div>
</div>
<div class="leg"><i></i>実測<i></i>予測<i></i>絶対誤差</div>
<div class="plot">
<div class="guide" style="top:0.000%"><span>1,500</span></div><div class="guide" style="top:33.333%"><span>1,000</span></div><div class="guide" style="top:66.667%"><span>500</span></div><div class="guide" style="top:100.000%"><span>0</span></div>
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="総曲輪フェリオ（地点17）の実測とBaseの予測。実測のピークは14時台、予測は14時台。">
<path d="M0 129.98V128.06 M20 126.81V125.67 M40 125.84V121.88 M60 120.03V117.51 M80 113.87V109.73 M100 80.17V84.13 M120 57.55V72.62 M140 54.74V63.69 M160 54.12V62.11 M180 28.95V57.88 M200 45.32V61.95 M220 59.58V69.34 M240 61.69V74.80 M260 91.61V88.45 M280 95.04V103.33 M300 103.84V112.62 M320 119.06V118.83 M340 122.67V123.60 M360 120.12V125.76" stroke="var(--err)" stroke-width="2" vector-effect="non-scaling-stroke" fill="none" opacity=".68"/>
<polyline points="0,129.98 20,126.81 40,125.84 60,120.03 80,113.87 100,80.17 120,57.55 140,54.74 160,54.12 180,28.95 200,45.32 220,59.58 240,61.69 260,91.61 280,95.04 300,103.84 320,119.06 340,122.67 360,120.12" fill="none" stroke="var(--ink)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
<polyline points="0,128.06 20,125.67 40,121.88 60,117.51 80,109.73 100,84.13 120,72.62 140,63.69 160,62.11 180,57.88 200,61.95 220,69.34 240,74.80 260,88.45 280,103.33 300,112.62 320,118.83 340,123.60 360,125.76" fill="none" stroke="var(--pred)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>
</svg>
<i style="left:50.000%;top:21.933%;background:var(--ink)"></i><i style="left:50.000%;top:43.847%;background:var(--pred)"></i><span class="hour" style="left:0.000%">5時</span><span class="hour mid" style="left:16.667%">8時</span><span class="hour" style="left:33.333%">11時</span><span class="hour mid" style="left:50.000%">14時</span><span class="hour" style="left:66.667%">17時</span><span class="hour mid" style="left:83.333%">20時</span><span class="hour" style="left:100.000%">23時</span>
</div>
<div class="ends">
<div>実測のピーク<b>14時台　1,171人</b></div>
<div>予測のピーク<b>14時台　842人</b></div>
</div>
<div class="note">絶対誤差の合計 1,649.1 人 ／ 実測の合計 9,057 人</div>
</div>
<div class="scene p06average">
<div class="stats">
<div><span>MAE</span><b>522.71 人</b></div>
<div><span>WAPE</span><b>46.10%</b></div>
</div>
<div class="leg"><i></i>実測<i></i>予測<i></i>絶対誤差</div>
<div class="plot">
<div class="guide" style="top:0.000%"><span>3,000</span></div><div class="guide" style="top:33.333%"><span>2,000</span></div><div class="guide" style="top:66.667%"><span>1,000</span></div><div class="guide" style="top:100.000%"><span>0</span></div>
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="富山駅構内南側（地点6）の実測と4週平均の予測。実測のピークは11時台、予測は17時台。">
<path d="M0 125.53V127.67 M20 121.09V122.55 M40 110.00V113.74 M60 101.64V113.31 M80 91.92V99.23 M100 70.14V94.50 M120 14.78V98.06 M140 46.95V97.49 M160 50.64V99.85 M180 31.72V100.85 M200 37.84V105.12 M220 67.06V96.50 M240 76.69V88.45 M260 85.18V92.77 M280 96.76V104.05 M300 100.28V100.96 M320 103.36V108.21 M340 112.33V108.57 M360 116.25V114.76" stroke="var(--err)" stroke-width="2" vector-effect="non-scaling-stroke" fill="none" opacity=".68"/>
<polyline points="0,125.53 20,121.09 40,110.00 60,101.64 80,91.92 100,70.14 120,14.78 140,46.95 160,50.64 180,31.72 200,37.84 220,67.06 240,76.69 260,85.18 280,96.76 300,100.28 320,103.36 340,112.33 360,116.25" fill="none" stroke="var(--ink)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
<polyline points="0,127.67 20,122.55 40,113.74 60,113.31 80,99.23 100,94.50 120,98.06 140,97.49 160,99.85 180,100.85 200,105.12 220,96.50 240,88.45 260,92.77 280,104.05 300,100.96 320,108.21 340,108.57 360,114.76" fill="none" stroke="var(--pred)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>
</svg>
<i style="left:33.333%;top:11.200%;background:var(--ink)"></i><i style="left:66.667%;top:67.008%;background:var(--pred)"></i><span class="hour" style="left:0.000%">5時</span><span class="hour mid" style="left:16.667%">8時</span><span class="hour" style="left:33.333%">11時</span><span class="hour mid" style="left:50.000%">14時</span><span class="hour" style="left:66.667%">17時</span><span class="hour mid" style="left:83.333%">20時</span><span class="hour" style="left:100.000%">23時</span>
</div>
<div class="ends">
<div>実測のピーク<b>11時台　2,664人</b></div>
<div>予測のピーク<b>17時台　990人</b></div>
</div>
<div class="note">絶対誤差の合計 9,931.5 人 ／ 実測の合計 21,542 人</div>
</div>
<div class="scene p06mini">
<div class="stats">
<div><span>MAE</span><b>433.36 人</b></div>
<div><span>WAPE</span><b>38.22%</b></div>
</div>
<div class="leg"><i></i>実測<i></i>予測<i></i>絶対誤差</div>
<div class="plot">
<div class="guide" style="top:0.000%"><span>3,000</span></div><div class="guide" style="top:33.333%"><span>2,000</span></div><div class="guide" style="top:66.667%"><span>1,000</span></div><div class="guide" style="top:100.000%"><span>0</span></div>
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="富山駅構内南側（地点6）の実測とMiniの予測。実測のピークは11時台、予測は17時台。">
<path d="M0 125.53V125.77 M20 121.09V123.86 M40 110.00V107.82 M60 101.64V105.21 M80 91.92V98.55 M100 70.14V89.12 M120 14.78V91.65 M140 46.95V89.20 M160 50.64V91.47 M180 31.72V94.42 M200 37.84V97.53 M220 67.06V90.27 M240 76.69V84.05 M260 85.18V87.40 M280 96.76V95.99 M300 100.28V97.81 M320 103.36V105.11 M340 112.33V108.99 M360 116.25V111.78" stroke="var(--err)" stroke-width="2" vector-effect="non-scaling-stroke" fill="none" opacity=".68"/>
<polyline points="0,125.53 20,121.09 40,110.00 60,101.64 80,91.92 100,70.14 120,14.78 140,46.95 160,50.64 180,31.72 200,37.84 220,67.06 240,76.69 260,85.18 280,96.76 300,100.28 320,103.36 340,112.33 360,116.25" fill="none" stroke="var(--ink)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
<polyline points="0,125.77 20,123.86 40,107.82 60,105.21 80,98.55 100,89.12 120,91.65 140,89.20 160,91.47 180,94.42 200,97.53 220,90.27 240,84.05 260,87.40 280,95.99 300,97.81 320,105.11 340,108.99 360,111.78" fill="none" stroke="var(--pred)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>
</svg>
<i style="left:33.333%;top:11.200%;background:var(--ink)"></i><i style="left:66.667%;top:63.672%;background:var(--pred)"></i><span class="hour" style="left:0.000%">5時</span><span class="hour mid" style="left:16.667%">8時</span><span class="hour" style="left:33.333%">11時</span><span class="hour mid" style="left:50.000%">14時</span><span class="hour" style="left:66.667%">17時</span><span class="hour mid" style="left:83.333%">20時</span><span class="hour" style="left:100.000%">23時</span>
</div>
<div class="ends">
<div>実測のピーク<b>11時台　2,664人</b></div>
<div>予測のピーク<b>17時台　1,090人</b></div>
</div>
<div class="note">絶対誤差の合計 8,233.9 人 ／ 実測の合計 21,542 人</div>
</div>
<div class="scene p06small">
<div class="stats">
<div><span>MAE</span><b>384.49 人</b></div>
<div><span>WAPE</span><b>33.91%</b></div>
</div>
<div class="leg"><i></i>実測<i></i>予測<i></i>絶対誤差</div>
<div class="plot">
<div class="guide" style="top:0.000%"><span>3,000</span></div><div class="guide" style="top:33.333%"><span>2,000</span></div><div class="guide" style="top:66.667%"><span>1,000</span></div><div class="guide" style="top:100.000%"><span>0</span></div>
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="富山駅構内南側（地点6）の実測とSmallの予測。実測のピークは11時台、予測は17時台。">
<path d="M0 125.53V123.78 M20 121.09V122.06 M40 110.00V107.70 M60 101.64V100.52 M80 91.92V92.22 M100 70.14V85.28 M120 14.78V86.50 M140 46.95V84.79 M160 50.64V88.98 M180 31.72V91.37 M200 37.84V92.81 M220 67.06V86.11 M240 76.69V83.03 M260 85.18V87.03 M280 96.76V94.94 M300 100.28V98.55 M320 103.36V106.39 M340 112.33V110.68 M360 116.25V114.40" stroke="var(--err)" stroke-width="2" vector-effect="non-scaling-stroke" fill="none" opacity=".68"/>
<polyline points="0,125.53 20,121.09 40,110.00 60,101.64 80,91.92 100,70.14 120,14.78 140,46.95 160,50.64 180,31.72 200,37.84 220,67.06 240,76.69 260,85.18 280,96.76 300,100.28 320,103.36 340,112.33 360,116.25" fill="none" stroke="var(--ink)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
<polyline points="0,123.78 20,122.06 40,107.70 60,100.52 80,92.22 100,85.28 120,86.50 140,84.79 160,88.98 180,91.37 200,92.81 220,86.11 240,83.03 260,87.03 280,94.94 300,98.55 320,106.39 340,110.68 360,114.40" fill="none" stroke="var(--pred)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>
</svg>
<i style="left:33.333%;top:11.200%;background:var(--ink)"></i><i style="left:66.667%;top:62.905%;background:var(--pred)"></i><span class="hour" style="left:0.000%">5時</span><span class="hour mid" style="left:16.667%">8時</span><span class="hour" style="left:33.333%">11時</span><span class="hour mid" style="left:50.000%">14時</span><span class="hour" style="left:66.667%">17時</span><span class="hour mid" style="left:83.333%">20時</span><span class="hour" style="left:100.000%">23時</span>
</div>
<div class="ends">
<div>実測のピーク<b>11時台　2,664人</b></div>
<div>予測のピーク<b>17時台　1,113人</b></div>
</div>
<div class="note">絶対誤差の合計 7,305.3 人 ／ 実測の合計 21,542 人</div>
</div>
<div class="scene p06base">
<div class="stats">
<div><span>MAE</span><b>360.36 人</b></div>
<div><span>WAPE</span><b>31.78%</b></div>
</div>
<div class="leg"><i></i>実測<i></i>予測<i></i>絶対誤差</div>
<div class="plot">
<div class="guide" style="top:0.000%"><span>3,000</span></div><div class="guide" style="top:33.333%"><span>2,000</span></div><div class="guide" style="top:66.667%"><span>1,000</span></div><div class="guide" style="top:100.000%"><span>0</span></div>
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="富山駅構内南側（地点6）の実測とBaseの予測。実測のピークは11時台、予測は12時台。">
<path d="M0 125.53V124.81 M20 121.09V121.81 M40 110.00V107.57 M60 101.64V102.63 M80 91.92V92.72 M100 70.14V83.15 M120 14.78V83.39 M140 46.95V80.19 M160 50.64V84.14 M180 31.72V87.04 M200 37.84V89.24 M220 67.06V85.83 M240 76.69V82.93 M260 85.18V87.72 M280 96.76V93.94 M300 100.28V95.89 M320 103.36V103.53 M340 112.33V109.62 M360 116.25V113.38" stroke="var(--err)" stroke-width="2" vector-effect="non-scaling-stroke" fill="none" opacity=".68"/>
<polyline points="0,125.53 20,121.09 40,110.00 60,101.64 80,91.92 100,70.14 120,14.78 140,46.95 160,50.64 180,31.72 200,37.84 220,67.06 240,76.69 260,85.18 280,96.76 300,100.28 320,103.36 340,112.33 360,116.25" fill="none" stroke="var(--ink)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" />
<polyline points="0,124.81 20,121.81 40,107.57 60,102.63 80,92.72 100,83.15 120,83.39 140,80.19 160,84.14 180,87.04 200,89.24 220,85.83 240,82.93 260,87.72 280,93.94 300,95.89 320,103.53 340,109.62 360,113.38" fill="none" stroke="var(--pred)" stroke-width="2.5" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-dasharray="6 4"/>
</svg>
<i style="left:33.333%;top:11.200%;background:var(--ink)"></i><i style="left:38.889%;top:60.751%;background:var(--pred)"></i><span class="hour" style="left:0.000%">5時</span><span class="hour mid" style="left:16.667%">8時</span><span class="hour" style="left:33.333%">11時</span><span class="hour mid" style="left:50.000%">14時</span><span class="hour" style="left:66.667%">17時</span><span class="hour mid" style="left:83.333%">20時</span><span class="hour" style="left:100.000%">23時</span>
</div>
<div class="ends">
<div>実測のピーク<b>11時台　2,664人</b></div>
<div>予測のピーク<b>12時台　1,177人</b></div>
</div>
<div class="note">絶対誤差の合計 6,846.8 人 ／ 実測の合計 21,542 人</div>
</div>
</div>
<style>

.kd{--bg:#f5f9fc;--ink:#122f49;--muted:#476179;--pred:#00746f;--err:#c05a2a;--line:#dae6ed;--card:#fff;color:var(--ink);background:var(--bg);padding:15px;font:14px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
[data-theme=dark] .kd{--bg:#122638;--ink:#eff7ff;--muted:#bdd2e3;--line:#324d63;--pred:#56ddc9;--err:#ffac75;--card:#1c354a}
.kd .when{font-size:14px;font-weight:700;margin-bottom:10px}
.kd input{position:absolute;opacity:0;width:1px;height:1px}
.kd .places,.kd .models{display:flex;gap:3px}
.kd .places{background:var(--line);padding:3px;border-radius:8px}
.kd label{flex:1;display:flex;align-items:center;justify-content:center;border-radius:5px;font-size:13px;font-weight:600;cursor:pointer;text-align:center;padding:6px 0;color:var(--muted)}
.kd label:hover{text-decoration:underline}
.kd .models{margin:6px 0 10px}
.kd .models label{font-size:13px;background:var(--card);border:1px solid var(--line)}
.kd .scene{display:none}
.kd .stats,.kd .ends{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.kd .stats>div{border:1px solid var(--line);border-radius:8px;background:var(--card);padding:6px 10px}
.kd .stats b{font-size:23px;letter-spacing:-.03em;display:block;line-height:1.22}
.kd .stats span,.kd .leg,.kd .note{font-size:12px;color:var(--muted)}
.kd .stats span{font-weight:600}
.kd .leg{display:flex;align-items:center;gap:5px;margin-top:10px}
.kd .leg i{display:inline-block;width:16px;border-top:3px solid var(--ink)}
.kd .leg i+i{border-top:3px dashed var(--pred);margin-left:9px}
.kd .leg i:last-of-type{background:var(--err);width:3px;height:11px;border:none}
.kd .plot{font-size:12px;position:relative;height:135px;margin:16px 14px 29px 40px;color:var(--muted)}
.kd .plot svg{position:absolute;left:0;top:0;width:100%;height:100%;overflow:visible}
.kd .plot i{position:absolute;width:8px;height:8px;transform:translate(-50%,-50%);border-radius:50%;box-shadow:0 0 0 1.5px var(--bg)}
.kd .guide{position:absolute;left:0;width:100%;border-top:1px solid var(--line)}
.kd .guide span{position:absolute;right:100%;margin-right:7px;transform:translateY(-55%)}
.kd .hour{position:absolute;top:calc(100% + 5px);transform:translateX(-50%);white-space:nowrap}
.kd .ends div{font-size:12px;color:var(--muted);border-top:1px solid var(--line);padding-top:6px}
.kd .ends b{display:block;font-size:16px;color:var(--ink)}
.kd .ends div+div b{color:var(--pred)}
.kd .note{margin-top:6px}
@media(max-width:470px){.kd{padding:10px}.kd .when{font-size:13px}.kd label,.kd .models label{font-size:12px}.kd .plot{height:120px}.kd .mid{display:none}.kd .stats b{font-size:20px}.kd .ends b{font-size:14px}.kd .stats>div{padding:6px}}
#kd17:checked~.places label[for="kd17"]{background:var(--ink);color:var(--card);border-color:var(--ink)}
#kd17:focus-visible~.places label[for="kd17"]{outline:2px solid var(--err);outline-offset:1px}
#kd06:checked~.places label[for="kd06"]{background:var(--ink);color:var(--card);border-color:var(--ink)}
#kd06:focus-visible~.places label[for="kd06"]{outline:2px solid var(--err);outline-offset:1px}
#kdaverage:checked~.models label[for="kdaverage"]{background:var(--pred);color:var(--card);border-color:var(--pred)}
#kdaverage:focus-visible~.models label[for="kdaverage"]{outline:2px solid var(--err);outline-offset:1px}
#kdmini:checked~.models label[for="kdmini"]{background:var(--pred);color:var(--card);border-color:var(--pred)}
#kdmini:focus-visible~.models label[for="kdmini"]{outline:2px solid var(--err);outline-offset:1px}
#kdsmall:checked~.models label[for="kdsmall"]{background:var(--pred);color:var(--card);border-color:var(--pred)}
#kdsmall:focus-visible~.models label[for="kdsmall"]{outline:2px solid var(--err);outline-offset:1px}
#kdbase:checked~.models label[for="kdbase"]{background:var(--pred);color:var(--card);border-color:var(--pred)}
#kdbase:focus-visible~.models label[for="kdbase"]{outline:2px solid var(--err);outline-offset:1px}
#kd17:checked~#kdaverage:checked~.p17average{display:block}
#kd17:checked~#kdmini:checked~.p17mini{display:block}
#kd17:checked~#kdsmall:checked~.p17small{display:block}
#kd17:checked~#kdbase:checked~.p17base{display:block}
#kd06:checked~#kdaverage:checked~.p06average{display:block}
#kd06:checked~#kdmini:checked~.p06mini{display:block}
#kd06:checked~#kdsmall:checked~.p06small{display:block}
#kd06:checked~#kdbase:checked~.p06base{display:block}
</style>
```

「総曲輪フェリオ（地点17）」で Mini の予測を見ると、人通りのピークは予測も実測も 14 時台でした。ところが、予測した 920 人に対して実際に通ったのは 1,171 人。14 時台のオレンジの縦線が、この 251 人のずれです。

19 時間分の絶対誤差を足すと約 1,279.4 人です。これを 19 で割ると **MAE は 67.34 人**、実測の合計 9,057 人で割って百分率にすると **WAPE は 14.13%** になります。

次に、地点を「富山駅構内南側（地点6）」へ切り替えてみてください。11 時台は実測の 2,664 人に対して Mini の予測が約 917 人と、この 1 時間だけで 1,700 人以上外しています。この日の WAPE は **38.22%** でした。4 週平均や Small・Base に切り替えると、折れ線の動きや誤差の違いも比べられます。

### 26 地点で過去 4 週平均と 3 つのモデルを比べる

富山駅では大きく外した Mini ですが、ほかの日も含めるとどうでしょうか。2026 年 11 月 1 日〜12 月 5 日のデータで、過去 4 週平均と Mini・Small・Base を比べました。

この期間は中央通り西口（地点20）の実測が欠けていたので、対象は 26 地点です。当日と前日の実測、各方式の予測がそろったのは 35 日のうち 31 日でした。1 地点の 1 時間分を 1 枠と数え、どの方式も **31 日 × 26 地点 × 19 時間の計 15,314 枠** で採点しました。

過去 4 週平均は、たとえば土曜の 14 時台なら、同じ地点の過去 4 回の土曜の 14 時台を平均します。欠測があれば、値がある 3 回分を使いました。Chronos-3 はいずれも過去 28 日分を入力し、CPU で `float32` を使って推論しました。

| 予測方法 | MAE（人） | WAPE |
| --- | ---: | ---: |
| 過去 4 週の同曜日・同時刻平均 | 68.57 | 29.25% |
| Chronos-3 Mini | 58.82 | 25.09% |
| Chronos-3 Small | 56.68 | 24.18% |
| Chronos-3 Base | 55.99 | 23.89% |

過去 4 週平均から Mini に替えると、1 地点・1 時間あたりの MAE は 68.57 人から 58.82 人に下がりました。追加学習なしで、誤差が **14.2%** 小さくなったことになります。

Small では MAE がさらに 56.68 人まで下がりました。最も誤差が小さかった Base との差は 0.69 人です。最初に試した Mini より精度がよかったので、ここからは Small に切り替えました。

## 複数地点の人通りと降水予報を使ってみる

### 雨が降り始めると人通りはどう変わるか

富山駅北口広場（地点3〜5）と、駅の反対側にある富山駅地下道南口（地点8）を比べてみます。地下道南口では、階段やエレベーターで上り下りする人も数えています。

地下道南口のすぐそばにあるマリエ富山西側（地点11）では、地上の人通りを測っています。雨が降り始めると、地上と地下でどんな違いが出るでしょうか。

2026 年 4 月 1 日〜12 月 12 日のうち、直前の 2 時間は雨が降らず、その後の 1 時間に 0.5 mm 以上降った日を選んでいます。対象は駅周辺で 47 日、商店街で 34 日です。

同じ曜日・時刻で雨が降らなかった日の通過数を基準に比べると、場所ごとの差がはっきり表れました。

| 地点 | 前 2 時間 | 降り始め | 1 時間後 | 2 時間後 |
| --- | ---: | ---: | ---: | ---: |
| 富山駅北口広場（地点3〜5） | −8.9% | −45.6% | −55.2% | −44.9% |
| マリエ富山西側（地点11） | −7.9% | −36.0% | −41.8% | −35.6% |
| 富山駅地下道南口（地点8） | +5.6% | +89.8% | +97.0% | +71.2% |
| 商店街のアーケード内（地点18・21・22） | +2.9% | +9.1% | +1.5% | +8.0% |

降り始めの 1 時間後、北口広場の人通りは雨のない日より 55.2% 減っていました。駅の南側でも、地上のマリエ富山西側は 41.8% 減っています。ところが、すぐそばの **地下道南口では 97.0% 増え、ほぼ 2 倍** になりました。

雨が降り始めた時間にマリエ富山西側で減り、地下道南口で増えたのは 47 日中 42 日。地下道の階段を下りる人は 47 日中 46 日で増えました。

降り始めからさらに 2 時間雨が降り続いた 23 日に絞ると、降り始めの 1 時間後には地下道南口の通過数が雨のない日と比べて **+138.2%** に達しました。冬（2025 年 12 月〜2026 年 3 月）に雪が降っていたときも、地下道南口は +63.2%、マリエ富山西側は −65.0% と同じ傾向です。

### 複数地点の人通りと降水予報を一緒に渡す

雨の降り始めに、地上では人通りが減り、地下道では増える。両方のデータを Chronos-3 に渡せば、この関係を予測に生かせるでしょうか。

ここまでは 1 地点ずつ、その場所の過去の通過数だけを使って予測していました。今度は、マリエ富山西側や地下道南口など、複数地点の通過数をまとめて渡す「多変量予測」を試します。曜日・土日祝・降水予報も共変量として加えました。

降水予報には、Open-Meteo のアーカイブから再取得した前日の予報（気象庁 MSM）を使いました。当日の降水量の実測値は予測に使っていません。

コードは単体予測と同じ `Chronos3Pipeline` です。`amazon/chronos-3-small` を読み込んだ `pipeline` に、各地点の時系列と共変量をひとつの辞書にまとめて渡しています。

```python
import numpy as np

pipeline = Chronos3Pipeline.from_pretrained(
    "amazon/chronos-3-small", device_map="cpu", dtype=torch.float32,
)

# 共変量はそれぞれ過去 672 時間、予測対象の 24 時間に対応する 1 次元配列
request = {
    "target": np.asarray(contexts, dtype=np.float32),  # (num_sites, 672)
    "past_covariates": {
        "dow": np.asarray(past_dow, dtype=np.float32),
        "off": np.asarray(past_is_holiday_or_weekend, dtype=np.float32),
        "rain": np.asarray(past_rain_score, dtype=np.float32),
    },
    "future_covariates": {
        "dow": np.asarray(future_dow, dtype=np.float32),
        "off": np.asarray(future_is_holiday_or_weekend, dtype=np.float32),
        "rain": np.asarray(future_rain_score, dtype=np.float32),
    },
}

with torch.inference_mode():
    (output,) = pipeline.predict(
        [request], prediction_length=24, cross_learning=False,
        context_upsampling=False, snap_integers=False,
    )

# output shape: (num_sites, num_quantiles, 24)
today_medians = output[:, pipeline.quantiles.index(0.5), :].clamp_min(0).tolist()
```

先ほどと同じ 15,314 枠で比べると、Small の WAPE は 1 地点ずつ予測したときの **24.18% から、多地点予測では 21.10%** に下がりました。降水予報を取得できなかった 11 月 9 日と 12 月 3 日は、1 地点ずつ予測した値を使っています。

続く 12 月 6〜12 日の 1 週間でも、WAPE は 23.74% から 21.47% に下がりました（3,458 枠。12 月 8 日は予報が欠けたため同じ扱いです）。

今回は複数地点をまとめて予測すると同時に、曜日・土日祝・降水予報も加えました。降水予報だけでどれほど改善したかは、この比較からは分かりません。

## お祭りのことを文章で教えたら、予測は当たるか

「今日は山王まつりだから、夕方から街なかを歩く人が増えそうだ」。こういう情報も予測に使えたら便利です。

Chronos-3 には、文章とその内容が当てはまる時間帯を渡して予測を調整する「テキストステアリング」という機能があります。富山で毎年開かれる 4 つの行事で試しました。

| 行事 | どこに人が集まる？ |
| --- | --- |
| [山王まつり](https://www.toyamashi-kankoukyoukai.jp/event/sannoumatsuri/) | 富山駅南口から歩いて約 15 分の日枝神社（ひえじんじゃ）周辺や、街なかに屋台が並びます。 |
| [北日本新聞納涼花火](https://www.info-toyama.com/events/10009) | 夜になると、市街地に近い神通川（じんづうがわ）の河川敷に見物客が集まります。 |
| [おわら風の盆](https://www.city.toyama.lg.jp/bunka/kanko/1010540/1005747.html) | 踊り手が八尾（やつお）の町を練り歩く行事です。富山駅から最寄りの越中八尾駅までは列車で 25〜30 分です。 |
| [富山マラソン](https://toyamamarathon.com/about/access/) | 高岡市をスタートし、富山市でフィニッシュ。ゴール会場から富山駅北口までは歩いて約 10 分です。 |

カメラが数えているのは富山駅や中心商店街を通る人です。たとえば、おわら風の盆で富山駅の人通りが増えるとしたら、八尾へ向かう列車に乗る前や、帰りの列車を降りたあとかもしれません。

市の職員が「駅のどこに、何時から案内係を置こうか」と考えるなら、行事の開始時刻に加えて、駅が混み始める時刻も知りたいところです。

ここからは 2025 年と 2026 年の行事開催日だけを取り出して、計 16 日、8,189 枠で比べます。

当日の朝を想定し、Chronos-3 Small に前日までの 28 日分を入力して当日 24 時間を予測します。数日続く行事の 2 日目以降には、前日の行事でどれだけ人が通ったかも入力に含まれます。

### 山王まつりの説明と時間帯を Chronos-3 に渡す

山王まつりの日は 15〜21 時台に人通りが増えると仮定しました。前の節で読み込んだ Small を使い、1 地点分のデータに定型の英文と時間帯を添えてみます。予測の先頭が当日の 0 時なので、15 時台の位置はそのまま `15` です。

```python
from chronos.chronos3.text import ForecastTexts, ItemTranslation, Statement

# history は 1 地点の 672 時間分。列は item_id（文字列）、timestamp、target
site = history["item_id"].iloc[0]
cutoff = history["timestamp"].max()  # 前日の 23 時
statement = Statement(
    "A shrine festival draws visitors to downtown streets. "
    "A temporary upward level shift occurs.",
    "level_shift",
    episodes=((15, 21),),  # 当日の 15〜21 時台（両端を含む）
)
text = ForecastTexts("h", 24, 1, {site: ItemTranslation(cutoff, (statement,))})

forecast = pipeline.predict_df(
    history, prediction_length=24, freq="h", text=text,
    cross_learning=False, symmetric_averaging=False,
    context_upsampling=False, snap_integers=False,
)
```

`ForecastTexts` には予測の間隔、長さ、テキストのバージョン、地点ごとの指示を渡します。ここでは英文を自分で用意しました。文章をベクトルに変換するため、初回は予測モデルに加えてテキスト用のモデルも読み込みます。

### 行事の説明だけを加えたら、かえって誤差が大きくなった

山王まつりの例と同じように、行事ごとに説明文と人通りが増えそうな時間帯を決め、全地点に同じ内容を渡しました。

4 行事全体で比べると、人流データだけで予測したときの MAE は 119.11 人、行事の説明を加えたときは 145.70 人でした。**1 地点・1 時間あたりのずれが、平均で約 27 人も大きくなりました**。

面白いことに、予測から実測を引いてそのまま平均すると、誤差は −0.02 人です。多く予測した分と少なく予測した分が、ほぼぴったり打ち消し合っていました。

### 「去年は何人増えたか」も伝えてみる

同じお祭りの日でも、通りによって人の増え方は違いそうです。そこで、前年の開催日に普段と比べて人通りが最も変わった 4 時間を地点ごとに選び、その時間帯と増減幅を行事の説明に書き添えました。

すると、MAE は 145.70 人から **111.38 人** に。人流データだけで予測したときの 119.11 人よりも小さくなりました。

では、去年の増減を使って、予測値を直接調整したらどうでしょうか。

人流データだけで予測した値に、前年の増減の半分を 1 時間ごとに足してみると、MAE は **103.75 人**。試した 4 行事すべてで、この方法がいちばん当たりました。

花火大会の帰りに駅が混むのは、ほんの 1 時間かもしれません。4 時間の平均にすると、その混雑のピークがぼやけてしまいます。

そこで、前年の増減を予測値に足すときも 4 時間の平均を使ったらどうなるか、別の実験で試してみました。

:::details 行事別の結果と追加の検証を見る（時間の区切り方・初開催の行事）

**前年の増減の求め方と、行事ごとの結果**

「普段」の基準は、前年の行事当日から 8 週間さかのぼり、祝日や今回の 4 行事などを除いた同じ曜日を直近から 4 日分選んで作りました。比較できる日が 3 日なら 3 日分です。各地点で時刻ごとの通過数の中央値を取ります。

前年の増減を文章にするため、まずは地点ごとに、連続する 4 時間で普段との差を平均します。その絶対値が最も大きい 4 時間を選びました。たとえば、その 4 時間が普段より平均 200 人多ければ、半分の 100 人を使います。直近 28 日間の最大値と最小値の差が 500 人なら、文章には「値幅の 0.2 倍ほど増える」と書きます。

前年実績を文章にできたのは、地点と日付の組み合わせ 431 件のうち 273 件でした。比較日が足りない場合や、比率を丸めると 0 になる場合などは、前年実績を文章で渡す 2 方式とも通常の予測値を使いました。花火の日は 17 時台以降だけを調整しています。

4 行事をまとめて比べた結果です。

| 方式 | 概要 | MAE（人） | WAPE | 平均誤差（人） |
| --- | --- | ---: | ---: | ---: |
| 通常 | 人流データのみ（Chronos-3 Small） | 119.11 | 34.93% | −63.90 |
| 行事説明の文のみ | 行事内容と増加が見込まれる時間帯を指定 | 145.70 | 42.72% | −0.02 |
| 前年実績の文のみ | 地点ごとに前年の変化が一番大きかった 4 時間の増減幅を指定 | 112.15 | 32.88% | −53.19 |
| 行事説明 ＋ 前年実績の文 | 前年実績の文に行事の説明を加える | 111.38 | 32.66% | −49.02 |
| 前年補正（数値加算） | 前年の行事当日と普段の通過数の差を時間帯ごとに求め、その半分を通常の予測値に足す | 103.75 | 30.42% | −13.25 |

行事の説明に前年実績を添えた場合、人流データだけで予測したときより 16 日中 10 日で MAE が小さくなりました。行事別に見ると、富山マラソンでは少し大きくなっています。

| 行事 | 通常 | 行事説明＋前年実績の文 | 前年補正（数値加算） |
| --- | ---: | ---: | ---: |
| 山王まつり | 191.10 | 174.79 | 167.24 |
| 北日本新聞納涼花火 | 88.16 | 80.30 | 73.04 |
| おわら風の盆 | 61.64 | 59.28 | 54.01 |
| 富山マラソン | 106.29 | 108.47 | 92.99 |

**4 時間の平均と 1 時間ごとの増減を比べる**

[同じ 4 行事を使った別の実験](https://github.com/nuance-sudo/buri-hackathon/pull/105)では、前々日までの 28 日分から 48 時間先まで予測し、後半の 24 時間を採点しました。予測の条件が変わるので、ここでは次の表の中だけで比べます。

| 前年の増減の伝え方 | MAE（人） |
| --- | ---: |
| 4 時間の平均を文章で伝える | 119.32 |
| 同じ文章に行事の説明を加える | 118.60 |
| 同じ 4 時間に文章と同じ変化量を数値で足す | 116.11 |
| 1 時間ごとに前年の増減の半分を足す | 101.07 |

この実験では、4 時間分の増減を文章で伝える方法と、同じ増減を数値で足す方法の MAE の差は約 3 人でした。ところが、数値で足す時間の単位を 4 時間から 1 時間に変えると、MAE はさらに約 15 人小さくなりました。どの時間に人が集中するかを残せたことが、精度の差につながったのかもしれません。

**前年の実績がない初開催の行事ではどうだったか**

初開催なら前年の増減は使えません。そこで、富山での初開催を含む[候補 10 件の初日を振り返り](https://github.com/nuance-sudo/buri-hackathon/pull/106)、地点ごとに文章で指示を加えてみました。

開催中の 66 枠をまとめて計算すると、WAPE は 29.15% から 24.99% に下がりました。ところが、行事ごとに WAPE を出して 10 件を同じ重みで平均すると、38.37% から 39.76% に上がりました。

通過数の多い行事ほど全体の WAPE に強く影響します。しかも、実際に開催されたと事後に確認できたのは 10 件のうち 3 件です。初開催の行事に文章がどれだけ役立つかは、今のところ判断を保留しています。

:::

ただ、去年の人通りだけでは分からないこともあります。たとえば、今年は花火の打ち上げ数が増えて、終了時刻も遅くなったらどうでしょう。駅に集まる人数も、混み始める時間も、去年とは変わりそうです。

次は、Grok Bot で X の告知からイベントの規模や開催時間を拾って、Chronos-3 に伝えたら予測がどう変わるか試してみたいです。

## CPU での推論時間と Lambda の費用

毎朝、前日分のデータが届いたら何秒で予測できるでしょうか。ローカルの CPU で、1 日分の 26〜27 地点をまとめて予測しました。

| モデル | 計測条件 | 初期化後の推論時間（1 日分の平均） |
| --- | --- | ---: |
| Mini | 2026 年 10 月 1 日〜12 月 5 日の 66 日分 | 1.66 秒 |
| Small | 3 スレッド、42 日分 | 3.97 秒 |

Mini はライブラリとダウンロード済みの重みを読み込む初期化に 4.55 秒、66 日分の推論に合計 109.44 秒かかりました。データの読み込みと集計を含めたピーク時のメモリ使用量（RSS）は 745 MiB でした。

AWS Lambda で Small を毎朝 1 回動かす場合も試算しました。東京リージョンでメモリを 3,008 MB に設定し、1 回の実行時間を平均 60 秒と仮定すると、30 日分の計算料は **約 0.09 ドル** です。実際のアプリで行うデータ取得や再試行、午後の再予測は含めていません。

## まとめ

富山のデータで追加学習をせず、昨日までの 28 日分を Chronos-3 Mini に渡すだけで、26 地点全体の MAE は過去 4 週平均より 14.2% 小さくなりました。

北口広場と地下道南口で見られた逆の動きは、「富山駅前」とひとくくりにすると見落としてしまいそうです。予測では、複数地点の通過数をまとめて、曜日・土日祝・降水予報も一緒に渡すと、1 地点ずつ予測したときより誤差が小さくなりました。

一方、お祭りの内容と人が増えそうな時間帯を全地点に一律で伝えると、かえって誤差が大きくなりました。毎年開かれる 4 行事で一番役に立ったのは、前年の同じ場所で、何時に、普段より何人増えたり減ったりしたかという記録でした。

今回試した人流予測を組み込んだ Web アプリ「[勘ぶり。（KANBURI）](https://github.com/nuance-sudo/buri-hackathon)」を、2027 年 1 月 9 日の [BuriKaigi 2027 ハッカソン](https://toyama-eng.connpass.com/event/414926/) で展示する予定です。

よかったら、会場で実際に触ってみてください！

---

## データ出典・ライセンス

今回の検証は非商用の研究として行いました。以下の公開データを加工し、時系列予測に Chronos-3 を使いました。

- [富山市 AI カメラ人流データ](https://www.city.toyama.lg.jp/business/shokogyo/1010599/1012303.html)（富山市「AIカメラを活用した人流データの計測について」の公開統計）
- [気象庁 過去の気象データ・ダウンロード](https://www.data.jma.go.jp/risk/obsdl/)（気象観測）
- [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)（今回の再検証では気象庁 MSM の予報を使用、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- [Amazon Chronos-3](https://huggingface.co/collections/amazon/chronos-3-models)（Apache 2.0）
