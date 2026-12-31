# ComfyUI-NatuPy（日本語）

[English README](README.md)

成人キャラクター向けの軽量 FEM 胸部物理モデル **[NatuPy](https://github.com/mino-minomushi/NatuPy)**（MIT ライセンス・19 点変位応答）を、**4 層 Pure-CPU ONNX 知覚アーキテクチャ**（合計 `31.77 MB`・Apache-2.0・**PyTorch 不要**・OpenCV 4/5 両対応）で統合するカスタムノードパック（`v0.3.0`・全 7 ノード）です。

> **対象範囲と安全ガイドライン**
> - **成人 AI 生成／CG キャラクター限定**：NatuPy は大人の体のみを対象としています（`adult=True`）。`NatuPyPhysicsWarpV2V` では **`confirm_adult_character=True` と `confirm_generated_or_cg=True` の両方**（初期値はいずれも `False`）の明示確認が必須です。
> - **共通のフェイルクローズド未成年ガード**：`NatuPyPromptGateAndInject`（`rule_plus_llm` 出力再検査含む）と `NatuPyPhysicsWarpV2V` の双方で `check_minor_guard` を強制実行します。
> - **FEM 近似モデル（人実測ではありません）**：医療判断や衣料品性能の根拠には使用できません。

---

## v0.3.0 4 層アーキテクチャ（Haar / LBP / HOG / GrabCut を完全撤去）

1. **Layer 1 — 知覚 (`natupy_comfy/perception/`)**：
   - **自動キャッシュ Pure-CPU ONNX (`OnnxCpuBackend`, 合計 `31.77 MB`, Apache-2.0)**：
     - 検出：`YOLOX-nano`（HumanArt+COCO, `3.72 MB`, SHA-256 検証）
     - 姿勢：`RTMPose-s`（Body7 `256×192` SimCC COCO-17, `21.89 MB`, SHA-256 検証）
     - 人物マスク：**Person-ROI クロップ `PP-HumanSegV2-Lite FP32`**（`6.16 MB`, `192×192`, `1.45×` 拡張枠＋中心連結成分抽出で遠景誤検出ゼロ）
     - 初回利用時に HTTPS 経由で `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models` へアトミック保存・SHA-256 検証し、`NATUPY_OFFLINE=1` / `--offline` では通信を一切行いません。Layer 1 終了直後に全 ONNX セッションを明示解放します。
   - **ComfyUI 外部 Pose/Mask ゼロダウンロード直結パス (`ExternalPassthroughBackend`)**：
     - `pose_keypoints` / `pose_keypoints_json`（COCO-17 / OpenPose-18 / Body-25 / WholeBody-133）接続時は YOLOX と RTMPose を完全にスキップします。
     - さらに外部 `person_mask`（`MASK`）を接続（または `bg_lock_mode="external_only"` / `"off"`）すると、**`onnxruntime` の import すら行わず完全ゼロダウンロード**で動作します。
   - **手動 ROI (`ManualPerceptionBackend`)**：基準アンカー付きマルチパッチ追従（マルチスケールズーム・FB チェック・ロスト時ラッチ）を維持し、任意の ROI `PP-HumanSegV2-Lite` マットに対応します。
2. **Layer 2 — 時系列・運動学・ケイデンス (`natupy_comfy/temporal/`)**：
   - ショット分割 (`shots.py`)、視点非依存 1 対 1 トラックレット結合＋3 フレーム持続フィルタ (`tracklet.py`)、境界安全 `ppm(t)`（`hip_conf >= 0.45` かつ `hip_y <= 0.92 * H`）・連続 `yaw(t)`・**肩反転による真の 180° 背面抑制**・腕上げ `w_pose` (`kinematics.py`)、RANSAC カメラ補償 (`camera.py`)、前景 2/3 コマ保持検出 (`cadence.py`)、実 COCO-17 肘/手首カプセル遮蔽 (`occlusion.py`)、6 トリガー低信頼ゼロ減衰ステートマシン (`fail_closed.py`, `τ_down=4f`, `τ_up=6f`, `<0.02 -> 0.0`)。
3. **Layer 3 — 物理 (`natupy_comfy/physics.py`)**：両側 (`L`/`R`) ベクトル化 NatuPy FEM ステッパー（変更なし）。
4. **Layer 4 — ワープ＆合成 (`natupy_comfy/warp/` + `composite.py`)**：
   - 正規化 TPS (`tps.py`)、`AlphaROI` 直接入力の決定的 `distanceTransform` `bg_lock`（**GrabCut / YCrCb 肌色救済 / GMM / RNG ゼロ**、マット崩壊時は無マスクワープせずスキップ）(`bg_lock.py`)、IEEE-754 + float64 4 隅 `det J >= 0.20` ガード (`jacobian.py`)、ハイブリッド遮蔽リマップ＋保持フレーム再利用 (`render.py`)、`AlphaROI` ＋ Telea 静止画キャンバス (`still.py`)、遅延 1× Stage-2 合成 (`composite.py`)。

### 任意・マルチショット セマンティックアドバイザー (`natupy_comfy/advisor.py`)
- 既定 `enabled=False`（通信ゼロ）。有効化時は**全対象ショットを検査**します（最大 `max_shots_budget=16`）。
- いずれか 1 ショットでも `possible_under_18` が閾値（既定 `0.20`、`safety_strict=True` 時 `0.10`）を超えた場合は**動画全体をハード Veto**。鎧／非生物／衣装上限／遮蔽慎重フラグはショット単位で独立適用されます。
- **`safety_strict=True`（`--advisor-safety-strict`）**：接続エラー・タイムアウト・不正 JSON・予算超過の未検査ショットが存在する場合に全ショットをフェイルクローズド停止し、`garment_support=="uncertain"` を慎重遮蔽扱いします。

---

## インストール・オフライン運用・CLI

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

キャッシュ探索順：`--model-dir` / `model_dir` → `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models`。オフライン時は `NATUPY_OFFLINE=1` または `--offline` を指定してください。

```bash
# 1 コマンド Pure-CPU CLI（初回のみ 31.77 MB Apache-2.0 ONNX を自動キャッシュ）
natupy-warp input.mp4 -o output.mp4 --guide-out verify.mp4 \
  --volume 534.21 --condition none --warp-mode additive \
  --confirm-adult --confirm-cg

# 外部 pose + person_mask による完全オフライン・ゼロダウンロード実行
natupy-warp input.mp4 -o output.mp4 \
  --pose-json pose.json --person-mask person_matte.mp4 --offline \
  --volume 400 --condition bra --confirm-adult --confirm-cg

# マルチショットアドバイザー（厳格フェイルクローズド）
natupy-warp input.mp4 -o output.mp4 \
  --advisor-url http://127.0.0.1:8080 --advisor-safety-strict \
  --volume 400 --condition bra --confirm-adult --confirm-cg
```

---

## ライセンス・謝辞

- **ComfyUI-NatuPy**：[MIT License](LICENSE)
- **NatuPy 本体**：[MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE)（`Copyright (c) 2026 るー (@ru__ru__ru__ru)`）
- **自動キャッシュ ONNX モデル**（リポジトリ非同梱・Apache-2.0）：`YOLOX-nano HumanArt` / `RTMPose-s Body7` / `PP-HumanSegV2-Lite FP32`。データセット注記を含む詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
