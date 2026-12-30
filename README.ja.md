# ComfyUI-NatuPy（日本語）

[English README](README.md)

成人キャラクター向けの軽量 FEM 胸部物理モデル **[NatuPy](https://github.com/mino-minomushi/NatuPy)**（MIT ライセンス・19 点変位応答）を、ComfyUI の動画生成ワークフロー（MiniMax-H3 / `ComfyUI-Mie-Tela`・Wan・LTX・HunyuanVideo など全般）へ組み込むカスタムノードパックです。

> **対象範囲と注意事項**
> - **成人キャラクター限定**：NatuPy は大人の体のみを対象としています（`adult=True`）。全ノードで `confirm_adult_character=True` の明示確認が必要であり、プロンプト自動ゲートには未成年・年齢曖昧語を強制素通りさせるガードを内蔵しています。
> - **FEM 近似モデル（人実測ではありません）**：医療判断や衣料品の性能根拠には使用できません。NatuPy 本体の仕様上、`sports` 条件は激しい走行で揺れが小さく出すぎる傾向があり、FEM 比較済みは `softness=1.0, damping=1.0` のみです。

---

## 主な特徴（自動判定＋元プロンプトを壊さない mL 物理再現）

1. **人物・画角・年齢の自動判定（`NatuPyPromptGateAndInject`）**：
   - 日英プロンプトをゼロ VRAM・1 ms 未満で解析し、**未成年関連語／風景・動物・物体のみ／目元・手元・背面のみ／仰向け・逆立ち** などの対象外プロンプトは **一切改変せず素通り（`applied=False`）** します。
   - 対象となる成人人物プロンプトでは、指定 `mL`（`100.0〜984.55 mL`）で NatuPy を実計算し、**生数値・数式（`mm / mL / G / FEM`）を一切書かずに** カメラ描写・布地のしわ・慣性遅れの映像言語へ自動翻訳して結合します（生数値を貼ると動画モデルの追従が崩れる検証結果に基づく設計）。
   - `applied (BOOLEAN)` 出力を `NatuPyPhysicsWarpV2V.enable_gate` に繋ぐことで、V2V ワープ側も連動して自動スキップできます。
2. **元プロンプトを壊さずに `mL` 差を再現する 2 段階セルフ・リファイン V2V（`NatuPyPhysicsWarpV2V`）**：
   - **動画入力時（`B >= 3` フレーム）**：Stage 1 でユーザーのプロンプト通りに生成した動画を受け取り、その動画自身の胸郭移動をサブピクセル追跡 → 60Hz 以上へアップサンプルして NatuPy へ入力 → **可動 12 点＋固定アンカー 19 点の局所 2D 薄板スプライン（TPS）ワープ** を胸部マスク内だけに適用します。
   - 出力される `images` とソフトな **`bust_mask`** をそのまま Stage 2 低デノイズ V2V（`denoise 0.35〜0.65`）へ **元のプロンプトのまま** 渡すことで、キャラクター・服装・背景・手足・音声（Stage 1 音声保持）を壊さずに指定 `mL` の物理応答だけを載せられます。
   - **静止画入力時（`B == 1` フレーム）**：1 枚の参照画像から GrabCut＋胸郭移動＋NatuPy TPS ワープによる `N` フレームのキャンバス動画を生成します。
   - **4 段階の自動領域検出**：① OpenPose / DWPose の `POSE_KEYPOINT` JSON → ② OpenCV Haar 正面/横顔カスケード → ③ 依存ゼロの肌領域＋体幹コントラスト推定 → ④ 手動正規化座標（`roi_mode="manual"`）に対応し、横向き（右/左）と正面の両方をサポートします。

---

## 同梱ノード一覧（カテゴリ：`NatuPy/Physics`）

- **`NatuPy: Physics Simulator (mL)`**（`NatuPySimulate`）：`100.0〜984.55 mL` の任意値を NatuPy 公式 9 バケットへ補間（`interpolate` / `nearest` / `strict`）して 120 Hz で計算。
- **`NatuPy: Auto-Gated Prompt Physics (Text)`**（`NatuPyPromptGateAndInject`）：日英自動判定ゲート＋生数値ゼロの映像言語翻訳（任意でローカル LLM 整形にも対応）。
- **`NatuPy: Physics Warp V2V (Self-Refine / Canvas)`**（`NatuPyPhysicsWarpV2V`）：動画セルフ・リファイン追跡ワープ＆静止画キャンバス生成＋`bust_mask`・デバッグ可視化出力。
- **`NatuPy: Motion Waveform Preview`**（`NatuPyMotionPreview`）：`matplotlib` 不要の 3 段波形プレビュー（胸郭 `Y`・`N3/U3/B3 dY`・前方 `dZ`）を `PreviewImage` 向けに描画。

![NatuPy 波形プレビュー例（450 mL 補間・none・縄跳び）](docs/motion_preview_example.png)

---

## インストール

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/OWNER/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

*(Windows Portable 版 ComfyUI では `..\..\..\python_embeded\python.exe -m pip install -r requirements.txt` を実行してください。)*

再起動後、ノードメニューの **`NatuPy/Physics`** から利用できます。作例ワークフローは `examples/` 配下の 2 本を ComfyUI へドラッグ＆ドロップしてください。

---

## MiniMax-H3 / `tela` Canvas V2V 併用時の音声ヒント

MiniMax-H3 の `--canvas` 途中デノイズ（`denoise 0.58〜0.72`）で無音キャンバスから同時に音声生成（`--audio generate`）を行うと持続うなり音が出る場合があります。
- **2 段階セルフ・リファイン**：Stage 1 動画のクリーン音声を保持して Stage 2 映像へ再多重化してください。
- **静止画キャンバス**：Pass 1 を `--audio none` で生成し、Pass 2 で `tela --dub`（映像無劣化コピー＋音声再生成）を実行すると解消します。

---

## ライセンス・謝辞

- **ComfyUI-NatuPy**：[MIT License](LICENSE)
- **NatuPy 本体**：[MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE)（`Copyright (c) 2026 るー (@ru__ru__ru__ru)`）。詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
