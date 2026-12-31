# ComfyUI-NatuPy（日本語）

[English README](README.md)

成人キャラクター向けの軽量 FEM 胸部物理モデル **[NatuPy](https://github.com/mino-minomushi/NatuPy)**（MIT ライセンス・19 点変位応答）を、**4 層 Pure-CPU ONNX 知覚アーキテクチャ**（合計 `31.77 MB`・Apache-2.0・**PyTorch 不要・GPU 不要**・OpenCV 4/5 両対応）で統合する ComfyUI カスタムノードパック＆単体 CLI（`v0.3.0`・全 7 ノード）です。

> **対象範囲と安全ガイドライン**
> - **成人 AI 生成／CG キャラクター限定**：NatuPy は大人の体のみを対象としています（`adult=True`）。`NatuPyPhysicsWarpV2V` では **`confirm_adult_character=True` と `confirm_generated_or_cg=True` の両方**（初期値はいずれも `False`）の明示確認が必須です。実在の人物（非同意の人物）には使用しないでください。
> - **共通のフェイルクローズド未成年ガード**：`NatuPyPromptGateAndInject`（`rule_plus_llm` 出力再検査含む）と `NatuPyPhysicsWarpV2V` の双方で `check_minor_guard` を強制実行します。
> - **FEM 近似モデル（人実測ではありません）**：医療判断や衣料品性能の根拠には使用できません。

---

## v0.3.0 4 層アーキテクチャ（Haar / LBP / HOG / GrabCut を完全撤去）

1. **Layer 1 — 知覚 (`natupy_comfy/perception/`)**：
   - **自動キャッシュ Pure-CPU ONNX (`OnnxCpuBackend`, 合計 `31.77 MB`, Apache-2.0)**：
     - 検出：`YOLOX-nano`（HumanArt+COCO, `3.72 MB`, SHA-256 検証）
     - 姿勢：`RTMPose-s`（Body7 `256×192` SimCC COCO-17, `21.89 MB`, SHA-256 検証）
     - 人物マスク：**Person-ROI クロップ `PP-HumanSegV2-Lite FP32`**（`6.16 MB`, `192×192`, `1.45×` 拡張枠＋中心連結成分抽出で遠景誤検出ゼロ）
     - 初回利用時に HTTPS 経由で `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models` へアトミック保存・SHA-256 検証し、`NATUPY_OFFLINE=1` / `--offline` では通信を一切行いません。Layer 1 終了直後に全 ONNX セッションを明示解放してピーク RAM を抑えます。
   - **ComfyUI 外部 Pose/Mask ゼロダウンロード直結パス (`ExternalPassthroughBackend`)**：
     - `pose_keypoints` / `pose_keypoints_json`（COCO-17 / OpenPose-18 / Body-25 / WholeBody-133）接続時は YOLOX と RTMPose を完全にスキップします。
     - さらに外部 `person_mask`（`MASK`）を接続（または `bg_lock_mode="external_only"` / `"off"`）すると、**`onnxruntime` の import すら行わず完全ゼロダウンロード**で動作します。
   - **手動 ROI (`ManualPerceptionBackend`)**：基準アンカー付きマルチパッチ追従（マルチスケールズーム・FB チェック・ロスト時ラッチ）を維持し、任意の ROI `PP-HumanSegV2-Lite` マットに対応します。
2. **Layer 2 — 時系列・運動学・ケイデンス (`natupy_comfy/temporal/`)**：
   - ショット分割 (`shots.py`)、視点非依存 1 対 1 Hungarian トラックレット結合＋3 フレーム持続フィルタ (`tracklet.py`)、頭回し耐性付き連続 `yaw(t)`・**肩反転による真の 180° 背面抑制**・横向き／斜め時のマット基準前胸壁登録・腕上げ `w_pose` (`kinematics.py`)、RANSAC カメラ補償 (`camera.py`)、前景 2/3 コマ保持検出 (`cadence.py`)、実 COCO-17 肘/手首カプセル遮蔽 (`occlusion.py`)、6 トリガー低信頼ゼロ減衰ステートマシン (`fail_closed.py`)。
3. **Layer 3 — 物理 (`natupy_comfy/physics.py`)**：
   - 両側 (`L`/`R`) ベクトル化 NatuPy FEM ステッパー（`0.0–984.55 mL`、`none`/`bikini`/`bra`/`sports`、`softness`/`damping`、開始スパイクを抑えた C2 プリロール）。
4. **Layer 4 — ワープ＆合成 (`natupy_comfy/warp/` + `composite.py`)**：
   - ボリューム・条件非依存の基準 TPS 格子 (`tps.py`) ＋ **16 回減衰 Picard 逆写像** ＋ **形状優先・前景シルエット合成 (`bg_lock_mode="auto"`)**（胸の外側輪郭を自然に動かしつつ、未接触の背景画素は `0/255` 完全無変更・腕などの遮蔽物は最前面へ合成）。さらに外部マスク厳格保護（`"external_only"` / `"strict_interior"`）、局所境界 Jacobian 抑制＋IEEE-754/float64 4 隅 `det J >= 0.20` ガード (`jacobian.py`)、`outside_mask == 0` 静止画キャンバス (`still.py`)、遅延 1× Stage-2 合成 (`composite.py`)。

![v0.3.0 Pure-CPU ONNX 知覚ショーケース（実写・アニメ・180°背面・複数人・暗所ネオンアニメ）](docs/v030_onnx_perception_showcase.png)

### 背景保護モード (`bg_lock_mode`)

| モード | 挙動 | 推奨用途 |
|---|---|---|
| **`auto`** *（既定）* | 内蔵 ONNX マット時は角度適応で動作：横向き／斜め（`\|yaw\| >= 45°`）では**形状優先シルエット合成**（胸の輪郭自体を動かし、未接触の背景は `0/255` 完全無変更）、正面（`\|yaw\| < 45°`）では鎖骨・袖固定付きの滑らかな内部 `bg_lock`（襟・脇の歪みと背景欠けを防止）。外部 `person_mask` 明示時はネイティブ解像度で厳格除外。マット欠落キャッシュ時は安全停止。 | 一般の実写・2D アニメ動画（正面・斜め・横向き） |
| **`external_only`** | 外部 `person_mask`（またはキャッシュ済み外部マット）を必須とし、`person_mask <= 0` 画素（1px 穴含む）をビット単位で無変更維持。マスク未指定時は安全停止（`SKIPPED_MATTE_COLLAPSE`）。 | SAM2 / BiRefNet 等の外部マスク連携 |
| **`strict_interior`** | 内蔵 ONNX マットを使い、元の背景画素をすべて `0/255` 無変更に保つ内部限定モード（輪郭境界は固定）。 | 厳格な元境界固定が必要な用途 |
| **`off`** | 背景ロックを無効化し `person_mask` を無視。 | 切抜き済み素材・比較検証 |

> **v0.3.0 Layer 4（2D TPS ワープ）の既知の制限事項**
> - **極端な高振幅・無拘束の横向き**（例：`743–985 mL` / `none`、上昇変位 `> 35–40 px`）では、2D Thin-Plate Spline の幾何学的限界により上部シルエットの圧縮・角張りや Jacobian クランプによる振幅飽和が生じることがあります。保守的に抑えたい場合は `--warp-strength` 調整、`--bg-lock-mode strict_interior`、または `needs_stage2=True` 時の ComfyUI `latent_mask` Stage-2 連携を使用してください。
> - **`~45°` または `~70°` をまたぐ連続ターン動作**では、正面/横向き合成切替（`45°`）や両側/片側 TPS 基底切替（`70°`）による見え方の変化が出る場合があります。
> - 角度分岐のない統一的な **3D 投影 SVF（定常速度場）＋時間方向クリーンプレート合成** への Layer 4 刷新は **`v0.4.0`** で実施予定です。

### 任意・マルチショット セマンティックアドバイザー (`natupy_comfy/advisor.py`)
- 既定 `enabled=False`（通信ゼロ）。有効化時は**全対象ショットを検査**します（最大 `max_shots_budget=16`）。
- いずれか 1 ショットでも `possible_under_18` が閾値（既定 `0.20`、`safety_strict=True` 時 `0.10`）を超えた場合は**動画全体をハード Veto**。鎧／非生物／衣装上限／遮蔽慎重フラグはショット単位で独立適用されます。
- **`safety_strict=True`（`--advisor-safety-strict`）**：接続エラー・タイムアウト・不正 JSON・未検査被写体・時系列不一致のリトラック・予算超過ショットがある場合に全ショットをフェイルクローズド停止します。

---

## 搭載ノード（`NatuPy/Physics` — 全 7 ノード）

| ノード | 役割 | 主な出力 |
|---|---|---|
| **`NatuPySimulate`** | 両側 (`L`/`R`) NatuPy シミュレーター（`0.0–984.55 mL`, `interpolate` / `nearest` / `strict`） | `motion`, `metrics_json`, `summary` |
| **`NatuPyPromptGateAndInject`** | 共通未成年ガード付き EN/JA 自動プロンプトゲート（`0 mL` パススルー・数値なし自然描写） | `prompt`, `applied`, `gate_reason`, `physics_clause`, `metrics_json` |
| **`NatuPyTrackAndAnalyze`** | ショット分割、ONNX／外部パススルー／手動知覚（`person_mask`・`bg_lock_mode` 対応）、`#0/#1` ラベル、カメラ補償、連続 yaw・180°背面抑制 | `track`, `occlusion_mask_out`, `track_debug`, `has_eligible_subject`, `track_json` |
| **`NatuPySemanticAdvisor`** | 任意・マルチショット VLM/LLM アドバイザー（`d1-2B` 向け `systemone` / `chat_json` / `auto`、`safety_strict` 対応） | `advice`, `advice_json` |
| **`NatuPyPhysicsWarpV2V`** | 両側基準 TPS ワープ（`0.0–984.55 mL`）、形状優先シルエット合成／`AlphaROI` 背景保護、`det J >= 0.20` ガード、複数人対応、`bust_mask` + `latent_mask` | `images`, `bust_mask`, `debug_preview`, `applied`, `gate_reason`, `telemetry_json`, `latent_mask`, `needs_stage2` |
| **`NatuPyCompositeStage2`** | ComfyUI 遅延 `1x` Stage-2 合成（境界リング低周波カラーマッチ付き） | `images`, `used_stage2` |
| **`NatuPyMotionPreview`** | Pure-OpenCV 3 パネル波形プレビュー（`Thorax Y`, `N3/U3/B3 dY`, `N3 dZ`） | `image`, `summary`, `metrics_json` |

![NatuPy 波形プレビュー例（450 mL 補間 none・縄跳び）](docs/motion_preview_example.png)

---

## 実測ベンチマーク＆検証マトリクス（`v0.3.0`・Pure CPU）

### 1. 単体 CLI 処理時間＆ピークメモリ実測（新規サブプロセス・PyTorch ゼロ・GPU ゼロ）

`natupy-warp`（`743.54 mL` / `none` / `additive` / `bg_lock_mode=auto` / `libx264`＋音声コピー、OpenCV 5.1、`onnxruntime 1.32`、`OPENBLAS_NUM_THREADS=1`）による通し計測：

| テスト動画 | 解像度 / フレーム数 | v0.2.6（古典 OpenCV） | **v0.3.0（Pure-CPU ONNX）** | 備考 |
|---|---|---:|---:|---|
| **横向き縄跳び（`O1_side`）** | `960×544`, 124f（5.2秒） | `12.9秒` / `472.8 MiB` | **`12.64秒` / `459.2 MiB`** | 省メモリ化、シルエット合成で外側輪郭が追従（壁 `0/255`） |
| **縦長 720p 実写（`final.mp4`）** | `720×1280`, 192f（8.0秒） | `約28秒` / `1,197.6 MiB` | **`27.86秒` / `872.7 MiB`** | **ピーク RSS `-325 MiB` 削減**、Joint L+R TPS＋襟・袖固定 |
| **縦長 720p アニメ（`anime1`）** | `720×1280`, 192f（8.0秒） | 手動 ROI 必須（Haar 0 人） | **`31.69秒` / `831.1 MiB`** | **完全自動**で ONNX 骨格＆人物マスク検出 |

### 2. ボリューム連続掃引検証（`0.0 → 984.55 mL`・横向き縄跳び・同一フレーム `f=10`）

全タイルで**同一フレーム `f=10` の実描画 `N3` 変位**と固定黄色 `REF` ラインを比較。胸の輪郭先端がピンク線まで単調に持ち上がり、未接触の背景壁（`x >= 590`）は **`0/255` 完全無変更**、`outside_mask = 0.0000` を維持しています（なお `100 mL` の生ピークは `O1_side` の静止デッドバンド未満のため正常にスキップされます）。

| ボリューム（`none` / `additive`） | `f=10` 実変位 `N3 dY` | `f=10` 実効 `eff` | 動画最大 `eff` | 最小 `det J`（float64） | マスク外差分 |
|---|---:|---:|---:|---:|---:|
| `0 mL`（元動画パススルー） | `0.0 px` | `0.0 px` | `0.0 px` | `1.000` | `0.0000` |
| `200 mL` | `-2.6 px` | `3.0 px` | `8.5 px` | `0.870` | `0.0000` |
| `300 mL` | `-7.7 px` | `8.0 px` | `13.4 px` | `0.779` | `0.0000` |
| `534.21 mL` | `-23.3 px` | `24.2 px` | `29.6 px` | `0.606` | `0.0000` |
| `743.54 mL` | `-35.0 px` | `36.4 px` | `42.2 px` | `0.532` | `0.0000` |
| `984.55 mL` | **`-37.6 px`** | **`39.4 px`** | **`49.5 px`** | **`0.449`** | **`0.0000`** |

![0〜984.55 mL 横向き形状優先スイープ検証](docs/verification_0_to_985ml_sweep.png)

### 3. 衣装サポート条件（`sports` / `bra` / `bikini` / `none`）＆ `softness` 検証

| 条件設定（`O1_side`, `f=10`） | `f=10` 実変位 `N3 dY` | `f=10` 実効 `eff` | 動画最大 `eff` | 最小 `det J` |
|---|---:|---:|---:|---:|
| `743.54 mL` — **`sports`** | `-13.9 px` | `14.1 px` | `16.9 px` | `0.684` |
| `743.54 mL` — **`bra`** | `-17.0 px` | `17.6 px` | `23.7 px` | `0.678` |
| `743.54 mL` — **`bikini`** | `-29.9 px` | `30.7 px` | `35.3 px` | `0.582` |
| `743.54 mL` — **`none`** | `-35.0 px` | `36.4 px` | `42.2 px` | `0.532` |
| `534.21 mL` — `bra`, **`softness=1.0`** | `-7.0 px` | `7.7 px` | `12.8 px` | `0.790` |
| `534.21 mL` — `bra`, **`softness=1.8`** | `-18.6 px` | `19.9 px` | `23.6 px` | `0.710` |

![衣装条件（sports/bra/bikini/none）および softness 比較検証](docs/verification_conditions_and_softness.png)

### 4. 実写＆アニメ 9 パターン実動検証マトリクス（`v0.3.0`）

| パターン | 知覚（`OnnxCpuBackend`） | 検証結果 | マスク外差分 |
|---|---|---|---:|
| **P1: 正面ジョグ（実写）** | `onnx_yolox_rtmpose` (`front`) | Joint L+R ワープ（`600 mL bra`, `dY=-9.7px`, `eff=12.6px`, `detJ=0.24`）、RANSAC カメラ補償 | `0.0000` |
| **P2: 静止立位（実写）** | `onnx_yolox_rtmpose` (`front`) | `SKIPPED_STATIC_DEADBAND` — ビット完全一致パススルー（`0/255`） | `0.0000` |
| **P3: 手・腕の交差遮蔽（実写）** | `onnx_yolox_rtmpose` + 遮蔽 | 前腕をクリーン保護して腕歪みゼロ（`600 mL bra`, `eff=9.1px`, `detJ=0.34`） | `0.0000` |
| **P4: 180° ターン背面（実写）** | `onnx_yolox_rtmpose` (`back`) | 肩反転で真の背面判定：**`56/124f` 完全 `w_yaw=0.0`**（`0/255`） | `0.0000` |
| **P5: 成人 2 名並び（実写）** | `onnx_yolox_rtmpose` (`ppl=2`) | 既定フェイルクローズド `SKIPPED_MULTI_PERSON_NO_TARGET`（`0/255`） | `0.0000` |
| **P6: 横向き縄跳び（実写）** | `onnx_yolox_rtmpose` (`side_right`) | 前腕除外の前胸壁トップ登録＋シルエット合成（`743.54 mL none`, `dY=-39.1px`, `eff=42.2px`, `detJ=0.53`） | `0.0000` |
| **P7: 縦長 720p 実写** | `onnx_yolox_rtmpose` (`front`) | Joint L+R バウンス（`743.54 mL none`, `dY=-60.2px`, `eff=63.2px`, `detJ=0.21`）、襟・袖歪みなし | `0.0000` |
| **P8: 縦長 720p アニメ** | `onnx_yolox_rtmpose`（完全自動） | 自動骨格＆人物マスク検出で適用（`743.54 mL none`, `dY=-51.7px`, `eff=57.4px`, `detJ=0.21`） | `0.0000` |
| **P9: 成人アニメ 2 名（`A3`）** | `onnx_yolox_rtmpose` (`ppl=2`) | 2D アニメでもフェイルクローズド `SKIPPED_MULTI_PERSON_NO_TARGET`（`0/255`） | `0.0000` |

![実写＆アニメ 9 パターン検証マトリクス（v0.3.0）](docs/verification_patterns_matrix.png)

---

## インストール・オフライン運用・単体 CLI

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

キャッシュ探索順：`--model-dir` / `model_dir` → `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models`。オフライン時は `NATUPY_OFFLINE=1` または `--offline` を指定してください。

```bash
# ComfyUI なし・PyTorch なし単体インストール
pip install git+https://github.com/hibalos/ComfyUI-NatuPy.git

# 1. 事前検査（read-only・#0/#1 トラックと角度確認）
natupy-warp input.mp4 --inspect --debug-out inspect.mp4 --print-json

# 2. 1 コマンド Pure-CPU CLI（初回のみ 31.77 MB Apache-2.0 ONNX を自動キャッシュ）
natupy-warp input.mp4 -o output.mp4 --guide-out verify.mp4 \
  --volume 534.21 --condition none --warp-mode additive \
  --confirm-adult --confirm-cg

# 3. 衣装条件（sports/bra/bikini/none）・softness（1.0..2.0）・damping（0.25..1.0）指定
natupy-warp input.mp4 -o output.mp4 \
  --volume 534.21 --condition bikini --softness 1.4 --damping 0.7 \
  --warp-mode additive --confirm-adult --confirm-cg

# 4. 外部 pose + person_mask による完全オフライン・ゼロダウンロード実行
natupy-warp input.mp4 -o output.mp4 \
  --pose-json pose.json --person-mask person_matte.mp4 \
  --bg-lock-mode external_only --offline \
  --volume 400 --condition bra --confirm-adult --confirm-cg

# 5. マルチショットアドバイザー（厳格フェイルクローズド）
natupy-warp input.mp4 -o output.mp4 \
  --advisor-url http://127.0.0.1:8080 --advisor-safety-strict \
  --volume 400 --condition bra --confirm-adult --confirm-cg
```

---

## ComfyUI ノード接続ガイド（実画面スクリーンショット）

[`examples/`](examples/) にそのまま読み込める JSON があります（安全トグルは既定 `False`）。

### 1. 標準 V2V / アニメ自己精製 ＋ 遅延 Stage-2 フック（推奨）
![ComfyUI 標準 V2V ノード接続ガイド（workflow_02）](docs/workflow_02_v2v_connection.png)

### 2. 自動ゲート付きプロンプト物理 ＋ 両側波形プレビュー
![ComfyUI プロンプトゲート＆波形プレビュー接続ガイド（workflow_01）](docs/workflow_01_prompt_preview.png)

### 3. 任意 CPU セマンティックアドバイザー（`LiquidAI/d1-2B`）
![ComfyUI 任意 CPU セマンティックアドバイザー接続ガイド（workflow_03）](docs/workflow_03_semantic_advisor.png)

---

## ライセンス・謝辞

- **ComfyUI-NatuPy**：[MIT License](LICENSE)
- **NatuPy 本体**：[MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE)（`Copyright (c) 2026 るー (@ru__ru__ru__ru)`）
- **自動キャッシュ ONNX モデル**（リポジトリ非同梱・Apache-2.0）：`YOLOX-nano HumanArt` / `RTMPose-s Body7` / `PP-HumanSegV2-Lite FP32`。データセット注記を含む詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
