# ai_live2d — 無料で作る Live2D 風アニメーションツール

1枚のキャラクター画像 → パーツ自動分割 → ブラウザでパララックス表示

---

## 全体構成

```
ai_live2d/
├── requirements.txt          # Python 依存ライブラリ
├── part_splitter/            # ステップ1: Python パーツ分割
│   ├── splitter.py           # メイン: SAM でセグメンテーション
│   ├── smoother.py           # 境界スムージング処理
│   └── utils.py              # ラベル推定・JSON 出力
└── web_viewer/               # ステップ2: ブラウザ表示 (PixiJS)
    ├── index.html
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    └── src/
        ├── main.ts           # エントリーポイント
        ├── PartsViewer.ts    # PixiJS ビューワ本体
        └── types.ts          # 型定義
```

---

## ステップ1: パーツ分割 (Python)

### 必要ライブラリのインストール

```bash
# 1. Python 仮想環境を作成
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. PyTorch（CPU版）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# GPU (CUDA 12.1) を使う場合:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Segment Anything Model (SAM)
pip install git+https://github.com/facebookresearch/segment-anything.git

# 4. その他の依存ライブラリ
pip install -r requirements.txt
```

### SAM チェックポイントのダウンロード

```bash
# ViT-H (高品質, ~2.5 GB) — 推奨
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# ViT-B (軽量, ~375 MB) — GPU なし環境向け
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

### 実行コマンド

```bash
# ViT-H チェックポイントを使う場合（GPU あり）
python -m part_splitter.splitter \
  --image   character.png \
  --output  output/ \
  --checkpoint sam_vit_h_4b8939.pth \
  --model-type vit_h \
  --device  cuda

# CPU のみの環境（ViT-B を推奨）
python -m part_splitter.splitter \
  --image   character.png \
  --output  output/ \
  --checkpoint sam_vit_b_01ec64.pth \
  --model-type vit_b \
  --device  cpu
```

### 出力ファイル

```
output/
├── parts.json          # 各パーツの座標・ラベル情報
├── hair_back.png       # 後ろ髪 (透過PNG)
├── face.png            # 顔
├── eye_l.png           # 左目
├── eye_r.png           # 右目
├── mouth.png           # 口
├── body.png            # 体
└── ...
```

#### parts.json スキーマ

```json
{
  "parts": [
    {
      "label":    "eye_l",
      "file":     "eye_l.png",
      "bbox":     { "x": 120, "y": 80, "w": 60, "h": 40 },
      "centroid": { "x": 150, "y": 100 },
      "canvas":   { "w": 512, "h": 768 },
      "order":    7
    }
  ]
}
```

| フィールド | 説明 |
|---|---|
| `label`    | パーツ名 (hair_back / face / eye_l / mouth 等) |
| `file`     | PNG ファイル名 |
| `bbox`     | 元画像上の切り出し領域 (px) |
| `centroid` | 元画像上の重心座標 (px) |
| `canvas`   | 元画像のサイズ |
| `order`    | レイヤー順 (小さいほど奥) |

---

## ステップ2: ブラウザ表示 (PixiJS)

### セットアップ

```bash
cd web_viewer
npm install
```

### parts/ ディレクトリを配置

```bash
# ステップ1の出力を web_viewer に配置
cp -r ../output web_viewer/public/parts
```

### 開発サーバー起動

```bash
npm run dev
# → http://localhost:5173 をブラウザで開く
```

### 本番ビルド

```bash
npm run build
# → dist/ に成果物が出力される
```

### 動作

| 機能 | 説明 |
|---|---|
| パーツ配置 | `parts.json` の `bbox` 座標を元に正確な位置に表示 |
| パララックス | マウス移動に応じて各レイヤーが奥行きに応じた量だけ移動 |
| メッシュ | 各パーツに `SimpleMesh` を張り、将来の頂点変形に対応 |
| タッチ対応 | スマートフォン・タブレットのタッチにも対応 |

### レイヤー深度テーブル

| ラベル      | depth | 最大移動量 |
|------------|-------|-----------|
| background | 0.00  | 0 px      |
| hair_back  | 0.05  | 8 px      |
| body       | 0.08  | 10 px     |
| face       | 0.12  | 14 px     |
| eye        | 0.18  | 22 px     |
| hair_front | 0.15  | 18 px     |
| accessory  | 0.20  | 24 px     |

`depth` と `maxOffset` は `PartsViewer.ts` の `LAYER_CONFIGS` 配列で自由にカスタマイズ可能です。

---

## 使用ライブラリ (全て無料・OSS)

| ライブラリ | 用途 | ライセンス |
|---|---|---|
| [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything) | キャラクターパーツのセグメンテーション | Apache 2.0 |
| [PyTorch](https://pytorch.org/) | SAM の推論バックエンド | BSD |
| [OpenCV](https://opencv.org/) | 画像処理・モルフォロジー演算 | Apache 2.0 |
| [Pillow](https://python-pillow.org/) | 透過 PNG の保存 | HPND |
| [SciPy](https://scipy.org/) | Gaussian フィルタリング | BSD |
| [PixiJS](https://pixijs.com/) | WebGL レンダリング・メッシュ | MIT |
| [Vite](https://vitejs.dev/) | フロントエンドビルドツール | MIT |
| [TypeScript](https://www.typescriptlang.org/) | 型安全な JavaScript | Apache 2.0 |
