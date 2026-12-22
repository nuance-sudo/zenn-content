---
title: "Chronos-3で富山の人流予測してみた"
emoji: "🐟"
type: "tech"
topics: ["chronos", "時系列予測", "python", "富山", "aws"]
published: false
---

## はじめに

2026 年 12 月、Amazon が時系列予測の基盤モデル「Chronos-3」をオープンソースで公開しました。事前学習済みのモデルに過去の数値を渡せば、追加学習なしで先の値を予測できます。小さなモデルなら CPU でも動きます。

せっかくなので、富山市が公開している AI カメラの人流データで試してみました。富山駅周辺や中心商店街で、昨日までの人通りから今日 1 日の人通りをどれくらい当てられるでしょうか。

---

## 富山市の AI カメラで何が分かるか

今回使った「富山市 AI カメラシステム」のデータには、各地点を 1 時間に何人が通ったかが記録されています。同じ人が何度も通れば、そのたびに数える「延べ通過数」です。
富山市は出店場所の検討やイベントの効果測定などに役立ててもらうため、このデータを公開しています。

https://www.city.toyama.lg.jp/business/shokogyo/1010599/1012303.html

カメラの設置場所は富山駅周辺の 13 地点（24 台）と、総曲輪・西町などの中心商店街周辺の 14 地点（28 台）です。ちなみに、総曲輪は「そうがわ」と読みます。県外の人にはなかなかの初見殺しです。

市の公式ページには「28か所52台」とありますが、公開 CSV で取得できる地点 ID は `01`〜`27` です。今回はこの **27 地点・52 台** のデータを使いました。

多くの地点では推定した年代や性別、滞留時間も分かります。駅構内や地下道では進行方向や階段・エレベーターの上り下りも記録されています。

[富山駅周辺と総曲輪・西町周辺の観測地点を見る（富山市 AI カメラシステム）](https://toyama-ai.com/toyama_aicamera/data.html)

---

## Chronos-3 と Chronos-2 の違い

Chronos-3 は大量の時系列データで事前学習したモデルで、ライセンスは Apache 2.0 です。手元のデータで追加学習せずに、過去の数値から先の値を予測することを「ゼロショット予測」と呼びます。

今回の人流データでいうと、富山駅の 1 地点の通過数だけを使うのが「単変量予測」、富山駅や総曲輪など複数の地点の通過数をまとめて扱うのが「多変量予測」です。

2025 年 10 月に公開された Chronos-2 は、すでにこの両方に対応していました。CPU でゼロショット予測ができ、曜日や降水予報といった情報を「共変量」として加えることもできました。

Chronos-3 で特に気になったのは、軽量な Tiny と Mini がより大きな Chronos-2 をベンチマークで上回ったことです。もうひとつ試してみたかったのが、文章で予測を調整できる「テキストによる予測ステアリング」です。

| 項目 | Chronos-2 | Chronos-3 |
| --- | --- | --- |
| モデルサイズ | 2 種類（28M / 120M） | 5 種類（Tiny 25M / Mini 46M / Small 156M / Base 473M / Large 1.5B） |
| ゼロショット精度 | 当時の最高水準（SOTA） | 最小の Tiny（25M）と Mini（46M）が主要 3 ベンチマークすべてで Chronos-2（120M）を上回る |
| CPU / GPU 推論 | CPU・GPU 両対応 | CPU・GPU 両対応（Tiny / Mini / Small が CPU 向け、Base / Large は GPU 推奨） |
| 多変量・共変量予測 | 対応 | 対応（過去の外部要因と、将来についてすでに分かっている要因を渡せる） |
| テキストによる予測ステアリング | 非対応 | 対応（イベントや予定などを文章で渡して予測を調整できる） |
| 集約予測（合計・最大・最小） | 非対応 | 対応 |
| 最大コンテキスト長 | 8,192 ステップ | 32,768 ステップ（4 倍） |
| 予測分位点 | 21 水準（0.01〜0.99） | 103 水準（0.001〜0.999） |
| ファインチューニング | 対応 | 現時点では未対応（ゼロショット利用） |

モデルのファイルサイズは Tiny が約 50 MB、Mini が約 93 MB です。どちらも GPU を用意せずに、手元の CPU で気軽に試せます。

テキストによる予測ステアリングでは、「来週イベントがある」「祝日で動きが変わる」といった、数値にしにくい予定を予測に反映できます。後半では富山の年次行事で実際に試した結果も紹介します。

| Chronos-3 のモデル | パラメータ数 | ファイルサイズの目安 | 今回の用途 |
| --- | ---: | ---: | --- |
| `chronos-3-tiny` | 25M | 約 50 MB | — |
| `chronos-3-mini` | 46M | 約 93 MB | 最初のバックテスト |
| `chronos-3-small` | 156M | 約 311 MB | 降水予報・年次行事の検証 |
| `chronos-3-base` | 473M | 約 947 MB | Mini・Small との精度比較 |
| `chronos-3-large` | 1.5B | 約 3.0 GB | — |

---

## CPU でゼロショット予測を試す

「ゼロショット」の「ゼロ」は今回でいえば富山のデータでモデルを追加学習する回数です。予測のたびに、過去の通過数をコンテキストとして渡します。

### 昨日までの 28 日分で今日を予測する

[富山市 AI カメラシステム](https://toyama-ai.com/toyama_aicamera/)では、昨日のデータが今日の午前 1 時ごろに公開されます。そこで、昨日までの 28 日分（672 時間）を Chronos-3 に入力し、今日 1 日分（24 時間）の通過数を予測します。

カメラが観測するのは 5 時から 24 時までです。観測していない 0〜4 時台を「0 人」として扱うと、実際に誰も通らなかった時間と区別できません。そこで、時刻を詰めずに欠測のまま残しました。答え合わせをするのは **5〜23 時台の 19 時間** です。

```mermaid
flowchart LR
    A["過去 28 日分の実測（11/13〜12/10）"] --> B["Chronos-3 で CPU 推論"]
    B --> C["12/11 の各時刻の中央値を予測"]
```

Chronos-3 は各時刻の通過数を確率分布で返します。今回はその中央値を予測値に使い、負の値だけを 0 に丸めました。

### Python での実装

CPU 版の PyTorch と `chronos-forecasting` をインストールします。

```bash
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
pip install chronos-forecasting==3.0.0 transformers==5.14.1
```

まずは地点ごとに、その地点の通過数だけを使って予測します。これが単変量のゼロショット予測です。`Chronos3Pipeline` に `device_map="cpu"` を指定すると、CPU で推論できます。欠測は `math.nan` のまま渡せるので、実際のデータを扱うときにはかなり助かります。

```python
import torch
from chronos import Chronos3Pipeline

torch.set_num_threads(1)

pipeline = Chronos3Pipeline.from_pretrained(
    "amazon/chronos-3-small",
    device_map="cpu",
    dtype=torch.float32,
)

# contexts: 地点ごとの過去 28 日分（672 時間）。欠測は float("nan")、全枠欠測の地点は除く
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

複数の地点をまとめて予測するときも、同じ `Chronos3Pipeline` を使えます。各地点の通過数に加えて、曜日・土日祝・降水予報を共変量として辞書にまとめて渡します。

```python
import numpy as np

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

### CPU での推論時間と Lambda の費用

ローカルの CPU（AMD EPYC 9V74、1 スレッド、`float32`）で Chronos-3 Mini のバックテストをしてみました。対象は 2026 年 10 月 1 日〜12 月 5 日の 66 日間です。1 日ごとに 26〜27 地点の通過数をまとめて予測しました。

- モデルの初期化に 4.55 秒かかりました。ライブラリとダウンロード済みの重みを読み込む時間も含みます。
- 66 日分の推論にかかった時間は合計 109.44 秒、**1 日あたり平均 1.66 秒** でした。
- データの読み込みと集計も含めたピーク時のメモリ使用量（RSS）は 745 MiB でした。

前日分のデータが公開されたあとに、その日の人通りをまとめて予測するなら、実行は毎朝 1 回で済みます。AWS Lambda（東京リージョン、メモリ 3,008 MB）で `chronos-3-small` を動かす場合、1 回の実行時間を平均 60 秒とすると、30 日分の計算料は約 0.09 ドルです。

### AI エージェントから予測を呼び出す

CPU だけで動く Lambda 関数としてデプロイできるのは大きな利点です。定期バッチにも、AI エージェントが使うツール（Tool Use / MCP など）にも組み込みやすくなります。

たとえば「明日雨が降ったらこの通りの人通りはどうなる？」「条件を変えて予測して」といった質問や依頼に応じて、エージェントが Lambda を呼び出すとします。呼び出したときだけ Lambda が起動して課金されるので、GPU を常時起動しておく必要がなく、待機中の費用も気になりません。

今回のローカル CPU では、初期化後の推論は Mini で平均 1.66 秒、Small でも平均 3.97 秒（3 スレッド、42 日分）でした。対話の途中で使える速さです。

LLM だけに時系列の予測を任せると、もっともらしい数字を作ってしまいがちです。条件の整理と結果の解釈を LLM に任せ、数値の予測には Lambda 上の Chronos-3 を使うと、役割を分けやすくなります。

---

## 予測してみた結果

2026 年の人流データを使って、前日までの 28 日分から当日 24 時間の通過数を予測してみました。以前保存しておいた富山市の時間別の通過数に、[市の公開データベース](https://toyama-ai.com/toyama_aicamera/db/)から追加で取得した分を合わせています。

前日の夜に予測する場合、使える実測値は前々日分までです。今回は当日の朝に前日分が届いたと仮定して、予測し直しました。

### MAE と WAPE の見方

予測のずれを人数と割合の両方で比べました。どちらも値が小さいほど正確です。

- **MAE（平均絶対誤差）** は 1 地点・1 時間あたり平均で何人ずれたかを表します。予測が実測を上回ったときも下回ったときも、差の絶対値を取って平均します。
- **WAPE** は絶対誤差の合計を実測の合計で割り、百分率で表したものです。同じ 20 人のずれでも、人通りの多い駅と静かな通りでは意味が違います。WAPE を使うと、人通りの規模を考慮して比べられます。

まずは 12 月 5 日（土）の予測です。地点と予測方法を切り替えると、折れ線と一緒に MAE と WAPE も変わります。オレンジの縦線が 1 時間ごとの絶対誤差です。

```html-embed
<div class="kd" lang="ja">
<div class="when">2026年12月5日（土）｜5〜23時台の通過数</div>
<input type="radio" id="kd17" name="places" aria-label="総曲輪フェリオ北西側" checked><input type="radio" id="kd06" name="places" aria-label="富山駅構内・南側">
<div class="places"><label for="kd17">総曲輪フェリオ北西側</label><label for="kd06">富山駅構内・南側</label></div>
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
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="総曲輪フェリオ北西側の実測と4週平均の予測。実測のピークは14時台、予測は14時台。">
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
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="総曲輪フェリオ北西側の実測とMiniの予測。実測のピークは14時台、予測は14時台。">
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
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="総曲輪フェリオ北西側の実測とSmallの予測。実測のピークは14時台、予測は14時台。">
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
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="総曲輪フェリオ北西側の実測とBaseの予測。実測のピークは14時台、予測は14時台。">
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
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="富山駅構内・南側の実測と4週平均の予測。実測のピークは11時台、予測は17時台。">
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
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="富山駅構内・南側の実測とMiniの予測。実測のピークは11時台、予測は17時台。">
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
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="富山駅構内・南側の実測とSmallの予測。実測のピークは11時台、予測は17時台。">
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
<svg viewBox="0 0 360 132" preserveAspectRatio="none" role="img" aria-label="富山駅構内・南側の実測とBaseの予測。実測のピークは11時台、予測は12時台。">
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

総曲輪フェリオ北西側で Mini の予測を見てみます。人通りが一番多かったのは 14 時台で、ピークの時刻は予測どおりです。ただ、実際に通ったのは 1,171 人。予測は 920 人で、250 人ほど少なく見積もっていました。

この日の絶対誤差を 19 時間分足すと約 1,279.4 人です。これを 19 で割ると MAE は 67.34 人、実測の合計 9,057 人で割って百分率にすると WAPE は 14.13% になります。

一方、富山駅構内（南側）に切り替えると、11 時台の実測は 2,664 人、Mini の予測は約 917 人でした。この 1 時間だけで 1,700 人以上外しています。この日の WAPE は 38.22% でした。

### 1. ゼロショット予測と過去 4 週平均の比較

ほかの日や地点も含めるとどうでしょうか。2026 年 11 月 1 日〜12 月 5 日のデータで比べてみました。この期間は中央通り西口（地点 20）の実測が欠けていたため、対象は 27 地点のうち 26 地点です。

ここでは 1 地点の 1 時間分を「1 枠」と数えます。当日・前日・前週の同じ時刻の実測値と、すべての方式の予測値がそろった 13,832 枠（28 日 × 26 地点 × 19 時間）を使いました。

| 予測方法 | MAE（人） | WAPE | 平均誤差（予測 − 実測） |
| --- | ---: | ---: | ---: |
| 前週の同じ時刻 | 82.48 | 35.70% | +13.35 |
| 過去 4 週の同曜日・同時刻平均（A） | 66.98 | 28.98% | +24.41 |
| 過去 4 週平均 ＋ 前日の同時刻（B） | 64.44 | 27.88% | +20.09 |
| Chronos-3 Mini（ゼロショット） | 57.44 | 24.86% | +4.24 |

A は過去 4 週のうち、実測値がある週だけで平均しました。B は A と前日の同時刻の実測値を組み合わせたものです。両者をどの割合で混ぜるかは、前日までの 56 日分のデータで決めました。

MAE は過去 4 週平均で 66.98 人、Mini で 57.44 人でした。追加学習なしの Mini で、誤差が 14.2% 小さくなったことになります。地点ごとに見ても、**26 地点すべてで Mini の MAE が過去 4 週平均を下回りました**。人通りの多い富山駅構内（南側）では、1 時間あたりの MAE が 243.16 人から 177.87 人に下がっています。

表の右端は予測値から実測値を引いて、符号を残したまま平均した値です。実測より何人多く予測したかを見ると、1 地点・1 時間あたり過去 4 週平均で 24.41 人、Mini で 4.24 人でした。

ちなみに、朝まで待って前日分を入れると、どれくらい変わるのでしょうか。同じ Mini で、前々日までの 28 日分から 48 時間先までを予測し、後半の 24 時間を採点する方法も試しました。

同じ 13,832 枠で比べると、前日分まで使うことで **MAE は 60.69 人から 57.44 人に、WAPE は 26.26% から 24.86% に下がりました**。

### 2. Mini・Small・Base のサイズ比較

次に、同じ期間でモデルのサイズを変えてみました。どのモデルも過去 28 日分を入力し、CPU で `float32` を使って推論しました。予測値には補正を加えていません。

今回は前週の同時刻の実測値が欠けていても、当日と前日の実測値に加えて、3 モデルの予測値がそろえば比較できます。対象が 15,314 枠（31 日 × 26 地点 × 19 時間）に増えたため、Mini の MAE と WAPE も先ほどの表とは異なります。

| モデル | MAE（人） | WAPE | 備考 |
| --- | ---: | ---: | --- |
| Chronos-3 Mini | 58.82 | 25.09% | 最初に試したモデル |
| Chronos-3 Small | 56.68 | 24.18% | Mini より MAE が 3.64% 減少（26 地点中 20 地点で改善） |
| Chronos-3 Base | 55.99 | 23.89% | Small より MAE が 0.69 人小さい |

一番誤差が小さかったのは Base でした。とはいえ、Small との MAE の差は 1 地点・1 時間あたり 0.69 人。CPU で毎日動かすことも考えて、ここからの検証には Chronos-3 Small を使いました。

### 3. 降水予報と地点別補正の効果

雨や雪の日には、人通りが減る場所もあれば、逆に増える場所もあります。降水予報を使ううえで重要なのは、この違いです。

まず、実際に雨が降り始めたときの人通りを調べました。2026 年 4 月 1 日〜12 月 12 日のうち、直前の 2 時間は雨が降らず、その後の 1 時間に 0.5 mm 以上降った日を選びました。対象は駅周辺で 47 日、商店街で 34 日です。

同じ曜日・時刻で雨が降らなかった日と比べると、場所によって人通りの変化がくっきり分かれました。

| 地点 | 前 2 時間 | 降り始め | 1 時間後 | 2 時間後 |
| --- | ---: | ---: | ---: | ---: |
| 北口広場（03〜05） | −8.9% | −45.6% | −55.2% | −44.9% |
| マリエ富山西側（11） | −7.9% | −36.0% | −41.8% | −35.6% |
| 富山駅地下道南口（08） | +5.6% | +89.8% | +97.0% | +71.2% |
| 商店街（アーケード内側 18・21・22） | +2.9% | +9.1% | +1.5% | +8.0% |

北口広場やマリエ富山西側では人通りが大きく減ったのに、すぐ近くの **富山駅地下道南口ではほぼ 2 倍** に増えました。降り始めにマリエ富山西側で減り、地下道南口で増えたのは 47 日中 42 日です。地下道南口の階段を下りる人は 46 日で増えました。

その後も 2 時間雨が降り続いた 23 日に絞ってみます。降り始めから 1 時間後には、地下道南口の通過数は雨のない日に比べて +138.2% でした。冬（2025 年 12 月〜2026 年 3 月）に雪が降っていたときも、地下道南口は +63.2%、マリエ富山西側は −65.0% でした。

ただし、カメラで数えているのは延べ通過数です。一人ひとりが実際に経路を変えたかどうかは追跡していません。

「雨が降ればどこでも人通りが減る」と考えると、地下道のような場所ではかえって大きく外してしまいます。そこで、曜日・土日祝・降水予報を共変量として渡し、複数の地点をまとめて予測しました。さらに、過去のデータから降水量に応じた倍率を地点ごとに求め、予測値に掛ける「地点別補正」も試しました。

予測には Open-Meteo のアーカイブから再取得した前日の降水予報（気象庁 MSM）を使いました。予報を取得できなかった 11 月 9 日、12 月 3 日、12 月 8 日は、多地点予測と地点別補正のどちらにも Small 単体の予測値を使っています。

| 方式 | 11/1〜12/5 の WAPE（15,314 枠） | 12/6〜12/12 の WAPE（3,458 枠） |
| --- | ---: | ---: |
| Chronos-3 Small 単体（ゼロショット） | 24.18% | 23.74% |
| Small 多地点（曜日・土日祝・降水予報） | 21.10% | 21.47% |
| Small 多地点 ＋ 地点別補正 | 21.34% | 21.68% |
| 参考　Small ＋ LightGBM ＋ 地点別補正 | 21.86% | 22.45% |

どちらの期間も、WAPE が最も小さかったのは **地点別補正を加える前の Small の多地点予測** でした。補正を加えると、かえって少し誤差が大きくなりました。複数地点の同時予測と、曜日・土日祝・降水予報の追加を一度に試したので、それぞれがどの程度精度に影響したかは、この表だけでは分かりません。

では、雨が降りそうな時間帯だけに絞るとどうでしょうか。1 時間に 0.5 mm 以上の降水が予報されていた枠で比べてみました。

11 月 1 日〜12 月 5 日（1,898 枠）は、地点別補正を加えると WAPE が 25.30% から 24.84% に下がりました。ところが、続く 1 週間（468 枠）は 22.64% から 24.40% に上がりました。雨の予報が出たときだけ補正するのがよいかどうかは、もう少し期間を延ばして試したいところです。

#### 26 地点の通過数を合計した場合

最後に、26 地点の通過数を 1 時間ごとに合計してから誤差率を出してみました。対象は 2026 年 11 月 1 日〜12 月 12 日のうち、38 日間の 722 時間分です。

合計すると、ある地点で多く予測した分と別の地点で少なく予測した分が打ち消し合います。そこで、地点ごとに絶対誤差を求めた先ほどの WAPE とは分けて、誤差率と絶対誤差率の中央値をそれぞれ求めました。

| 予測方法 | 絶対誤差率の中央値 | 誤差率の中央値 |
| --- | ---: | ---: |
| 過去 4 週の同曜日・同時刻平均 | 15.59% | +10.23% |
| Chronos-3 Small（ゼロショット） | 11.64% | +0.07% |
| Small 多地点（曜日・土日祝・降水予報） | 9.72% | −0.22% |
| Small 多地点 ＋ 地点別補正 | 10.12% | +1.36% |

---

## 富山の年次行事でテキストステアリングを試す

Chronos-3 の目玉機能のひとつが、イベントや祝日の情報を文章で渡して予測を調整する「テキストによる予測ステアリング」です。

せっかくなので、山王まつり、北日本新聞納涼花火、おわら風の盆、富山マラソンの 4 行事で試してみました。対象は 2025 年と 2026 年の計 16 日、8,189 枠です。

ここでも Chronos-3 Small に前日までの 28 日分を入力し、当日 24 時間を予測しました。数日続く行事の 2 日目以降には、前日の行事でどれだけ人が通ったかも入力に含まれます。

### 行事の情報を予測にどう反映するか

テキストで予測を調整するときは、定型の英文と、その内容が当てはまる時間帯を `ForecastTexts` で渡しました。この方法を、人流データだけを使う通常の予測や、前年の増減を数値で加算する方法と比べました。

前年の行事で人通りが普段より何人増減したかを知るには、まず「普段」の人通りを決める必要があります。そこで、前年の行事当日から 8 週間さかのぼり、行事当日と同じ曜日を直近 4 日分選びました。祝日や今回の 4 行事などは除き、比較できる日が 3 日しかないときは 3 日分で計算しました。

こうして選んだ日の通過数を時間帯ごとに集計し、その中央値を普段の人通りとしました。

| 方式 | 概要 | MAE（人） | WAPE | バイアス（人） |
| --- | --- | ---: | ---: | ---: |
| 通常 | 人流データのみ（Chronos-3 Small） | 119.11 | 34.93% | −63.90 |
| 行事説明の文のみ | 行事内容と増加が見込まれる時間帯を指定 | 145.70 | 42.72% | −0.02 |
| 前年実績の文のみ | 地点ごとに前年の変化が一番大きかった 4 時間の増減幅を指定 | 112.15 | 32.88% | −53.19 |
| 行事説明 ＋ 前年実績の文 | 上記 2 つを合わせた文章を指定 | 111.38 | 32.66% | −49.02 |
| 前年補正（数値加算） | 前年の行事当日と普段の通過数の差を時間帯ごとに求め、その半分を通常の予測値に足す | 103.75 | 30.42% | −13.25 |

前年実績を文章で伝えるときは、地点ごとに、前年の行事で普段との差が最も大きかった連続 4 時間を選びました。その 4 時間の差を平均し、半分にしました。これを直近 28 日間の通過数の最大値と最小値の差で割ったものが、文章に入れた比率です。

地点と日付の組み合わせ 431 件のうち、前年実績を文章にできたのは 273 件でした。前年の比較日が足りなかったり、変化が小さくて比率を丸めると 0 になったりした場合は、前年実績を文章で渡す 2 つの方式とも、通常の予測値を使いました。花火の日は 17 時台以降だけを調整しています。

### 行事ごとの MAE（人）

| 行事 | 通常 | 行事説明＋前年実績の文 | 前年補正（数値加算） |
| --- | ---: | ---: | ---: |
| 山王まつり | 191.10 | 174.79 | 167.24 |
| 北日本新聞納涼花火 | 88.16 | 80.30 | 73.04 |
| おわら風の盆 | 61.64 | 59.28 | 54.01 |
| 富山マラソン | 106.29 | 108.47 | 92.99 |

### 試して分かったこと

行事の説明文だけを全地点に一律で渡すと、MAE は 119.11 人から 145.70 人に悪化しました。面白いのはこれだけ外しても平均誤差（表の「バイアス」）は −0.02 人とほぼゼロだったことです。多く予測した分と少なく予測した分が、ちょうど打ち消し合っていました。

行事の説明に前年実績の文章も加えると、通常の予測に比べて MAE は 6.5% 小さくなりました。日別に比べると、改善したのは 16 日中 10 日です。行事別に見ると、富山マラソンでは逆に少し悪化しています。

**4 行事すべてで MAE が最も小さかった** のは、前年の増減の半分を数値で足すシンプルな方法でした。

ただし、今回は文章と数値で、渡した情報の細かさが違います。文章では 4 時間分の変化を 1 つの比率にまとめましたが、数値では 1 時間ごとにその時間帯の増減を反映できました。

初開催のイベントや急な予定変更のように、前年に同じ実績がない場面では、テキストステアリングが役に立つかもしれません。

---

## まとめ

富山市の AI カメラのデータで Chronos-3 を試してみて、次の 4 点が印象に残りました。

1. 富山のデータで追加学習をしなくても、過去 28 日分を渡すだけで過去 4 週平均を上回る精度が出ました。
2. 軽量な Mini と Small は精度が高く、CPU だけでも実用的でした。AWS Lambda の CPU で動くので、定期バッチにも AI エージェントのツールにも組み込みやすいです。
3. 雨の影響は場所によって異なります。曜日・土日祝・降水予報を使った多地点予測で誤差は小さくなりましたが、地点別補正を加えてさらに改善するかは期間によって変わりました。
4. 前年実績がある定例行事では、シンプルな数値補正に軍配が上がりました。文章で手軽に予測を調整できるテキストステアリングも、ほかの場面で試す価値がありそうです。

ちなみに、今回試した人流予測を組み込んだ Web アプリ「勘ぶり。（KANBURI）」を、2027 年 1 月 9 日の [BuriKaigi 2027 ハッカソン](https://toyama-eng.connpass.com/event/414926/) で展示する予定です。

---

## データ出典・ライセンス

今回の検証は非商用の研究として行いました。以下の公開データを加工し、時系列予測に Chronos-3 を使いました。

- [富山市 AI カメラ人流データ](https://www.city.toyama.lg.jp/business/shokogyo/1010599/1012303.html)（富山市「AIカメラを活用した人流データの計測について」の公開統計）
- [気象庁 過去の気象データ・ダウンロード](https://www.data.jma.go.jp/risk/obsdl/)（気象観測）
- [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)（今回の再検証では気象庁 MSM の予報を使用、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）
- [Amazon Chronos-3](https://huggingface.co/collections/amazon/chronos-3-models)（Apache 2.0）
