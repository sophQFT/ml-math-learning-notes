# ML / Math Learning Notes

機械学習・深層学習を、数理統計・確率論・統計力学の観点から理解するために作成している学習ノート・ゼミ発表資料・論文紹介資料と、実装・技術検証の成果をまとめたリポジトリです。

📄 **Portfolio Site:** https://sophqft.github.io/ml-math-learning-notes/

単にモデルを利用するだけでなく、数式・実装・発表資料を通じて、その背後にある考え方を理解することを目的としています。特に、softmax とボルツマン分布の対応、Energy-Based Model、LLM のハルシネーション検出など、深層学習と統計力学・数理統計との接続に関心があります。

主に以下の内容を整理しています。

* 数理統計学・統計力学の行間補足ノート
* Dive into Deep Learning 輪読ゼミ用の発表資料
* 論文紹介資料
* 生成モデル（VAE・DDPM）の理論と実装例
* LLM エージェントの評価・最適化に関する技術検証
* 地理空間データ分析・経路推薦の関連プロジェクト
* Python / PyTorch による数値実験ノートブック（準備中）

VAE・DDPM・DSPyの3資料はPDFのみを掲載しています。

## Applied Projects — 実装・分析

### Geospatial Route Recommendation

観光的魅力と走行快適性を考慮した経路推薦のプロジェクトです。公開データを用いた道路ネットワークの構築、所要時間と道路評価を考慮した制約付き経路推薦アルゴリズムの設計・実装、感度分析による評価対象道路の選定を扱っています。

三重県鳥羽市の119組の出発地・目的地について、最短時間・観光優先・走行快適の3種類の推薦経路を比較できます。分析条件、検証結果、手法の限界は、独立したリポジトリと詳細解説にまとめています。

* [GitHub Repository](https://github.com/sophQFT/geospatial-route-recommendation)
* [Technical Report（詳細解説）](https://sophqft.github.io/geospatial-route-recommendation/)
* [Route Explorer](https://sophqft.github.io/geospatial-route-recommendation/route_explorer.html)

**Keywords:** Geospatial Data Analysis, Graph Algorithms, Mathematical Optimization, Recommendation, Sensitivity Analysis, Python

---

### DSPy: AI Agent Tool-Use Optimization

DSPyによるAIエージェントのツール利用最適化をまとめた技術検証資料（18ページ）です。
ReActを用いて数値計算・統計分析・単位変換の3種類のツールを利用するエージェントを構築し、最終回答に加えてツール選択・必要性・引数・タスク達成度を実行履歴から評価しています。Judge LMのスコアとフィードバックを用い、GEPAによる指示文の最適化前後を比較しました。

全22問の小規模な検証を通じて、複数の処理を必要とする問題における改善傾向と評価手法の限界を考察しています。未知問題への汎化性能は未確認です。

* [View PDF](slides/dspy/dspy.pdf)
* 関連資料：[DSPy公式ドキュメント](https://dspy.ai/)、[GEPAによる最適化](https://dspy.ai/current/tutorials/gepa_ai_program/)

資料補足：13ページの数値例「0.9、1.0、0.7、1.0」の単純平均は **0.900** です（PDFの「0.895」は誤記）。

**Keywords:** DSPy, ReAct, GEPA, LLM Agents, Prompt Optimization, LLM-as-a-Judge

## Generative Models — 生成モデル

### Variational Autoencoder (VAE)

変分オートエンコーダの理論とMNISTによる実装例を整理した発表資料（25ページ）です。
自己符号化器からVAEへの拡張を、潜在変数と確率分布の観点から説明し、変分推論、再パラメータ化、ELBOの導出、再構成誤差とKLダイバージェンスの関係を扱っています。

PyTorchによるMNISTの再構成・画像生成の例と、2次元潜在空間の可視化を通じて、数理モデルと実装の対応を説明しています。

* [View PDF](slides/vae/vae_mnist.pdf)
* 関連論文：Kingma & Welling, [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) (2013)

**Keywords:** VAE, Variational Inference, ELBO, KL Divergence, Reparameterization Trick, PyTorch, MNIST

---

### Denoising Diffusion Probabilistic Models (DDPM)

拡散モデルの理論的背景と学習目的関数の導出を整理した発表資料（42ページ）です。
マルコフ過程とガウス分布の再生性に基づく順過程の導出から、条件付き事後分布の計算、ELBOの分解、逆過程の学習までを段階的に説明しています。

特に、ガウス分布間のKLダイバージェンスからノイズ予測の損失関数を導く過程、簡略化した学習目的関数との違い、ノイズ予測とスコアマッチングの関係を扱っています。

* [View PDF](slides/ddpm/ddpm_seminar.pdf)
* 関連論文：Ho, Jain & Abbeel, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (2020)
* 5ページのスコア場の図の出典：Song & Ermon, [Generative Modeling by Estimating Gradients of the Data Distribution](https://arxiv.org/abs/1907.05600) (2019), Figure 2

**Keywords:** DDPM, Diffusion Models, Markov Process, ELBO, Gaussian Distribution, Score Matching

## Selected Works

各資料の PDF は、上記 Portfolio Site（GitHub Pages）からも閲覧できます。

### Paper Reading: Spilled Energy in Large Language Models

追加学習なしで LLM の誤答（ハルシネーション）を検出する論文（Minut, Dewidar & Masi, ICLR 2026）の紹介資料です。
LLM の 1 ステップ予測を logit energy と marginal energy で書き直して Energy-Based Model として解釈し、本来一致すべき 2 量のズレ（spilled energy）を検出スコアとするまでの導出を 5 ステップで整理しています。

logit confidence や probe classifier など既存手法との違い、exact answer token の重要性や pooling を含む実用パイプライン、合成算術タスク・実世界 9 ベンチマークでの実験、手法の限界と実装チェックリストまで扱います。

* [Slide folder](slides/paper-reading/spilled-energy-llm/)
* [View PDF](https://sophqft.github.io/ml-math-learning-notes/slides/paper-reading/spilled-energy-llm/spilled-energy-llm.pdf)

**Keywords:** LLM, Hallucination Detection, Energy-Based Model, Softmax, Logit, Uncertainty Estimation

---

### Thermodynamics and Statistical Mechanics Notes

熱力学・統計力学を初めて学ぶ読者でも、磁性体の相転移を理解できるように作成した行間補足ノート（40ページ）です。教科書が省略しがちな導出を、できるだけ省かずに埋めることを主眼としています。

* **第1章 熱力学関数** — 断熱的到達可能性によるエントロピーの公理的導入（加法性・示量性・凹性）、基本関係式、ルジャンドル変換の詳説、ヘルムホルツ／ギッブスの自由エネルギー、磁化と磁場を共役変数とする磁性体の熱力学
* **第2章 カノニカル分布** — 分配関数の計算（鞍点法に対応する近似を含む）
* **第3章 相互作用がない電子系の磁性** — ディラック方程式の非相対論的近似からのパウリ項（ゼーマン相互作用）の導出、スピンと磁気モーメントの符号の注意、常磁性の統計力学的扱い
* **第4章 強磁性 Ising モデル** — 平均場近似、自己無撞着方程式、相転移と自発的対称性の破れ

* [Notes folder](notes/statistical-mechanics/thermo-stat-mech/)
* [View PDF](https://sophqft.github.io/ml-math-learning-notes/notes/statistical-mechanics/thermo-stat-mech/thermo-stat-mech-notes.pdf)

**Keywords:** Thermodynamics, Statistical Mechanics, Entropy, Legendre Transform, Canonical Distribution, Ising Model, Mean-Field Approximation, Phase Transition, Spontaneous Symmetry Breaking

---

### Softmax Regression and Boltzmann Distribution

Dive into Deep Learning 4.1〜4.3 節の輪読ゼミ発表資料（48ページ）です。
線形モデルからソフトマックス関数を導き、ボルツマン分布・分配関数との対応、最尤推定からの交差エントロピー損失の導出、情報量・情報エントロピーによる解釈までを整理しています。

後半では、PyTorch による Fashion-MNIST の読み込み・ミニバッチ・可視化と、Classifier 基底クラス・精度（accuracy）計算の実装を扱っています。

* [Slide folder](slides/d2l-softmax-regression/)
* [View PDF](https://sophqft.github.io/ml-math-learning-notes/slides/d2l-softmax-regression/softmax-regression-d2l.pdf)

**Keywords:** Softmax Regression, Cross Entropy, Boltzmann Distribution, Partition Function, PyTorch, Fashion-MNIST

---

### CNN: From Fully Connected Layers to Convolution

Dive into Deep Learning 7.1〜7.3 節の輪読ゼミ発表資料（26ページ）です。
全結合層に平行移動不変性と局所性という帰納バイアスの制約を課すと畳み込み層が導かれることを式変形で示し、チャネルの扱いまで整理しています。

後半では、相互相関演算と `corr2d`・畳み込み層の PyTorch 実装、エッジ検出の例、カーネルの学習、パディングとストライドを扱っています。

* [Slide folder](slides/d2l-cnn/)
* [View PDF](https://sophqft.github.io/ml-math-learning-notes/slides/d2l-cnn/d2l-cnn.pdf)

**Keywords:** CNN, Convolution, Inductive Bias, Translation Invariance, Locality, Weight Sharing, PyTorch

---

### Mathematical Statistics Notes

久保川『現代数理統計学の基礎』を学習する中で作成した行間補足ノート（14ページ＋章別PDF）です。

* **§1 統計量・標本分布と推定量** — 統計量と標本分布、推定量と不偏性、標本平均・標本分散・不偏分散
* **§2 標本平均・標本分散の独立性と t 分布** — ヘルマート行列を用いた独立性の証明と t 分布の導出
* **§3 確率変数列の収束と漸近理論** — 確率収束と大数の弱法則、分布収束と中心極限定理、スラツキーの定理などの収束の諸結果、順序統計量

* [Notes folder](notes/statistics/kubokawa-math-statistics/)
* [View PDF](https://sophqft.github.io/ml-math-learning-notes/notes/statistics/kubokawa-math-statistics/pdf/kubokawa-math-statistics-notes.pdf)

**Keywords:** Mathematical Statistics, Sampling Distribution, Unbiased Estimator, Helmert Matrix, Central Limit Theorem, Slutsky's Theorem, Order Statistics

---

### Article: ヘルマート行列で示す標本平均と不偏分散の独立性と t 分布

ヘルマート行列を用いて、正規母集団における標本平均と不偏分散の独立性、および t 分布の導入を整理した Zenn 記事です。上記の数理統計ノート §2 と対応しています。

* [Zenn Article](https://zenn.dev/soph/articles/53c0c74bf90e06)
* [PDF Notes](https://sophqft.github.io/ml-math-learning-notes/notes/statistics/kubokawa-math-statistics/pdf/02-normal-sample-distribution-and-independence.pdf)

**Keywords:** Helmert Matrix, t Distribution, Normal Distribution, Independence

## Repository Structure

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

## Technical Skills Demonstrated

* 数式を用いた機械学習・深層学習の理解（数理統計・確率論・統計力学との接続）
* 論文の数式展開を追い、発表資料として整理する力
* LaTeX / Beamer による数式資料の作成
* PyTorch を用いた基礎的な実装（スライド内のコード。数値実験ノートブックは順次追加予定）
* 生成モデルの学習目的関数の導出と、数理モデル・実装の対応の説明
* LLM エージェントの実行履歴に基づく評価指標の設計と指示文の最適化
* 地理空間データ分析・制約付き経路推薦・感度分析（関連リポジトリ）
* GitHub / Zenn を用いた学習内容の継続的な発信

## Disclaimer

このリポジトリは学習・発表資料および技術検証の成果を整理したものです。内容には誤りを含む可能性があります。関連文献・出典は各資料内または本READMEを参照してください。
