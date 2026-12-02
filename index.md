# ML / Math Learning Notes

機械学習・深層学習の数理的な理解を目的とした学習ノート、ゼミ発表資料、論文紹介資料、およびデータ分析・技術検証の成果をまとめています。

[ポートフォリオサイト](https://sophqft.github.io/ml-math-learning-notes/) ｜ [GitHubリポジトリ](https://github.com/sophQFT/ml-math-learning-notes) ｜ [Zenn](https://zenn.dev/soph)

数式・実装・発表資料を通じて、深層学習と数理統計・確率論・統計力学のつながりを学んでいます。VAE・DDPM・DSPy・最適化アルゴリズムの資料はPDFのみを掲載しています。

## データ分析・技術検証

### 観光経路推薦アルゴリズム

観光的魅力と走行快適性を考慮した経路推薦のプロジェクトです。公開された地理空間データの統合・道路ネットワークの構築、所要時間と道路評価に基づく制約付き経路推薦、感度分析による評価対象道路の選定を扱っています。三重県鳥羽市の119組の出発地・目的地について、最短時間・観光優先・走行快適の3種類の経路を比較でき、分析条件・検証結果・手法の限界は詳細解説にまとめています。

[GitHub・ソースコード](https://github.com/sophQFT/geospatial-route-recommendation) ｜ [詳細解説](https://sophqft.github.io/geospatial-route-recommendation/) ｜ [推薦経路を閲覧](https://sophqft.github.io/geospatial-route-recommendation/route_explorer.html)

### DSPyによるAIエージェントのツール利用最適化

ReActで数値計算・統計分析・単位変換のツールを使うエージェントを構築し、最終回答に加えてツール選択・必要性・引数・タスク達成度を実行履歴から評価しました。Judge LMのスコアとフィードバックを用い、GEPAによる指示文の最適化前後を全22問で比較しています。複数の処理を必要とする問題での改善傾向と評価手法の限界を考察した小規模検証で、未知問題への汎化性能は未確認です。

[PDFを閲覧（18ページ）](https://sophqft.github.io/ml-math-learning-notes/slides/dspy/dspy.pdf)

- [DSPy公式ドキュメント](https://dspy.ai/)
- [GEPAによる最適化](https://dspy.ai/current/tutorials/gepa_ai_program/)

訂正：13ページの数値例「0.9、1.0、0.7、1.0」の単純平均は 0.900 です。PDFの「0.895」は誤記です。

## 生成モデル

### 変分オートエンコーダ（VAE）

自己符号化器からVAEへの拡張を、潜在変数モデルと確率分布の観点から解説しています。変分推論、ELBOの導出、再パラメータ化、再構成誤差とKLダイバージェンスの関係を整理し、PyTorchによるMNISTの画像生成・再構成と2次元潜在空間の可視化を通じて理論と実装を対応づけています。

[PDFを閲覧（25ページ）](https://sophqft.github.io/ml-math-learning-notes/slides/vae/vae_mnist.pdf)

- [Kingma & Welling, Auto-Encoding Variational Bayes (2013)](https://arxiv.org/abs/1312.6114)

### 拡散モデル（DDPM）の理論

マルコフ過程とガウス分布の再生性に基づく順過程の導出から、条件付き事後分布、ELBOの分解、逆過程の学習までを整理しています。ガウス分布間のKLダイバージェンスからノイズ予測の損失関数を導き、簡略化した学習目的関数との違いやスコアマッチングとの関係も解説しています。

[PDFを閲覧（42ページ）](https://sophqft.github.io/ml-math-learning-notes/slides/ddpm/ddpm_seminar.pdf)

- [Ho, Jain & Abbeel, Denoising Diffusion Probabilistic Models (2020)](https://arxiv.org/abs/2006.11239)
- [5ページのスコア場の図の出典：Song & Ermon, Generative Modeling by Estimating Gradients of the Data Distribution (2019), Figure 2](https://arxiv.org/abs/1907.05600)

## 論文紹介

### LLMのハルシネーション検出：Spilled Energy

追加学習なしでLLMの誤答を検出する論文（Minut, Dewidar & Masi）の紹介資料です。1ステップ予測をlogit energyとmarginal energyで書き直してエネルギーベースモデルとして解釈し、本来一致すべき2量のズレを検出スコアとする導出を5ステップで整理しています。既存手法（logit confidence・probe classifier）との比較、回答トークンの特定やプーリングを含む実用手順、合成算術タスク・実世界9ベンチマークでの実験、手法の限界と実装チェックリストも扱います。

[PDFを閲覧（27ページ）](https://sophqft.github.io/ml-math-learning-notes/slides/paper-reading/spilled-energy-llm/spilled-energy-llm.pdf) ｜ [LaTeXソース](https://github.com/sophQFT/ml-math-learning-notes/tree/main/slides/paper-reading/spilled-energy-llm)

- [原論文（arXiv）](https://arxiv.org/abs/2602.18671)

## 深層学習

### ソフトマックス回帰とボルツマン分布

Dive into Deep Learning 4.1〜4.3節の輪読ゼミ資料です。線形モデルからのソフトマックス関数の導出、ボルツマン分布・分配関数との対応、最尤推定による交差エントロピー損失、情報量・情報エントロピーによる解釈を扱っています。PyTorchによるFashion-MNISTの読み込み・ミニバッチ・可視化と、Classifier基底クラス・精度計算の実装も整理しています。

[PDFを閲覧（48ページ）](https://sophqft.github.io/ml-math-learning-notes/slides/d2l-softmax-regression/softmax-regression-d2l.pdf) ｜ [LaTeXソース](https://github.com/sophQFT/ml-math-learning-notes/tree/main/slides/d2l-softmax-regression)

### CNN：全結合層から畳み込み層へ

Dive into Deep Learning 7.1〜7.3節の輪読ゼミ資料です。平行移動不変性と局所性という帰納バイアスを全結合層に課し、重み共有をもつ畳み込み層が導かれる過程とチャネルの扱いを整理しています。相互相関演算（corr2d）・畳み込み層のPyTorch実装、エッジ検出、カーネルの学習、パディングとストライドも扱っています。

[PDFを閲覧（26ページ）](https://sophqft.github.io/ml-math-learning-notes/slides/d2l-cnn/d2l-cnn.pdf) ｜ [LaTeXソース](https://github.com/sophQFT/ml-math-learning-notes/tree/main/slides/d2l-cnn)

### 深層学習の最適化アルゴリズム：モメンタム・AdaGrad・RMSProp

2026年7月22日・輪読ゼミ発表資料・PDF 32ページ（表紙・節扉込み）

ミニバッチSGDを出発点として、モメンタム・AdaGrad・RMSPropの更新式と数理的背景を整理した資料です。悪条件の2次凸関数を固有方向に分解したモメンタムの解析、AdaGradの成分別学習率、RMSPropの勾配二乗の指数移動平均を解説しています。同じ目的関数上で勾配降下法と3手法の更新軌道を可視化し、その挙動も比較しています。

[PDFを閲覧（32ページ）](https://sophqft.github.io/ml-math-learning-notes/slides/d2l-optimization/optimize_algorithm.pdf)

訂正：PDF 19ページ（スライド16/27）の「勾配分散」は「勾配二乗の累積和」です。26ページ（22/27）のEMAでは、初期値 `s₀ = 0` のもと、有限時刻 `t` の勾配二乗にかかる重みの総和は `1 − γᵗ`（`0 < γ < 1`）で、1になるのは `t → ∞` の極限です。

## 数学・物理学

### 数理統計学ノート

久保川『現代数理統計学の基礎』の行間を補足したノートです。標本分布と不偏推定量、ヘルマート行列による標本平均と標本分散の独立性・t分布の導出、確率変数列の収束、中心極限定理などを、省略されがちな計算を補いながら整理しています。

[PDFを閲覧](https://sophqft.github.io/ml-math-learning-notes/notes/statistics/kubokawa-math-statistics/pdf/kubokawa-math-statistics-notes.pdf) ｜ [LaTeXソース](https://github.com/sophQFT/ml-math-learning-notes/tree/main/notes/statistics/kubokawa-math-statistics)

<details>
<summary>扱う内容</summary>

- §1 統計量・標本分布と推定量：統計量と標本分布、推定量と不偏性、標本平均・標本分散・不偏分散。
- §2 標本平均・標本分散の独立性とt分布：ヘルマート行列を用いた独立性の証明とt分布の導出。
- §3 確率変数列の収束と漸近理論：確率収束と大数の弱法則、分布収束と中心極限定理、スラツキーの定理などの収束の諸結果、順序統計量。

</details>

### 熱力学・統計力学ノート

初学者でも磁性体の相転移まで理解できるよう、教科書の導出を補足したノートです。エントロピーの公理的導入、ルジャンドル変換と自由エネルギー、カノニカル分布から、磁性体・強磁性イジング模型の平均場近似、相転移と自発的対称性の破れまでを整理しています。分配関数・自由エネルギー・平均場近似を、深層学習やエネルギーベースモデルを理解する基礎として位置づけています。

[PDFを閲覧（40ページ）](https://sophqft.github.io/ml-math-learning-notes/notes/statistical-mechanics/thermo-stat-mech/thermo-stat-mech-notes.pdf) ｜ [資料フォルダ](https://github.com/sophQFT/ml-math-learning-notes/tree/main/notes/statistical-mechanics/thermo-stat-mech)

<details>
<summary>扱う内容</summary>

- 第1章 熱力学関数：断熱的到達可能性によるエントロピーの公理的導入（加法性・示量性・凹性）、基本関係式、ルジャンドル変換、ヘルムホルツ／ギッブス自由エネルギー、磁化と磁場を共役変数とする磁性体の熱力学。
- 第2章 カノニカル分布：分配関数の計算（鞍点法に対応する近似を含む）。
- 第3章 相互作用がない電子系の磁性：ディラック方程式の非相対論的近似からのパウリ項（ゼーマン相互作用）の導出、スピンと磁気モーメントの符号、常磁性の統計力学的扱い。
- 第4章 強磁性イジング模型：平均場近似、自己無撞着方程式、相転移と自発的対称性の破れ。

</details>

## 技術記事

### ヘルマート行列で示す標本平均と不偏分散の独立性とt分布

正規母集団における標本平均と不偏分散の独立性を、ヘルマート行列による直交変換で証明し、t分布の導入まで整理した記事です。数理統計学ノートの§2に対応しています。

[Zenn記事を閲覧](https://zenn.dev/soph/articles/53c0c74bf90e06) ｜ [関連ノート（PDF）](https://sophqft.github.io/ml-math-learning-notes/notes/statistics/kubokawa-math-statistics/pdf/02-normal-sample-distribution-and-independence.pdf)

## リポジトリ構成

```text
.
├── notes/
│   ├── statistics/
│   │   └── kubokawa-math-statistics/   # 数理統計ノート（LaTeX + 章別PDF）
│   ├── statistical-mechanics/
│   │   └── thermo-stat-mech/           # 熱力学・統計力学ノート
│   └── machine-learning/               # 機械学習の数理ノート（準備中）
├── slides/
│   ├── d2l-softmax-regression/         # D2L輪読: ソフトマックス回帰
│   ├── d2l-cnn/                        # D2L輪読: CNN
│   ├── d2l-optimization/               # 最適化アルゴリズム（PDFのみ）
│   ├── vae/                            # VAEの理論とMNIST（PDFのみ）
│   ├── ddpm/                           # 拡散モデルの理論（PDFのみ）
│   ├── dspy/                           # LLMエージェントの評価・最適化（PDFのみ）
│   └── paper-reading/
│       └── spilled-energy-llm/         # 論文紹介: Spilled Energy in LLMs
├── notebooks/                          # 数値実験ノートブック（準備中）
│   ├── softmax-temperature/            #   softmax温度パラメータの可視化（予定）
│   └── clt-simulation/                 #   中心極限定理のシミュレーション（予定）
└── articles/                           # 記事原稿（準備中）
```

## この資料について

このリポジトリは学習・発表資料および技術検証の成果を整理したものです。内容には誤りを含む可能性があります。関連文献・出典は各資料内または本ページを参照してください。
