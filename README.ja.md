# ComfyUI-NatuPy（日本語）

[English README](README.md)

成人キャラクター向けの軽量 FEM 胸部物理モデル **[NatuPy](https://github.com/mino-minomushi/NatuPy)**（MIT ライセンス・19 点変位応答）を、**4 層 Pure-CPU ONNX 知覚＋統一 3D 投影微分同相 SVF ワープ構成**（合計 `31.77 MB`・Apache-2.0・**PyTorch 不要・GPU 不要**・OpenCV 4/5 両対応）で統合する ComfyUI カスタムノードパック＆単体 CLI（`v0.4.3`・全 7 ノード）です。

> **対象範囲と安全ガイドライン**
> - **成人 AI 生成／CG キャラクター限定**：NatuPy は大人の体のみを対象としています（`adult=True`）。`NatuPyPhysicsWarpV2V` では **`confirm_adult_character=True` と `confirm_generated_or_cg=True` の両方**（初期値はいずれも `False`）の明示確認が必須です。実在の人物（非同意の人物）には使用しないでください。
> - **共通のフェイルクローズド未成年ガード**：`NatuPyPromptGateAndInject`（`rule_plus_llm` 出力再検査含む）と `NatuPyPhysicsWarpV2V` の双方で `check_minor_guard` を強制実行します。
> - **FEM 近似モデル（人実測ではありません）**：医療判断や衣料品性能の根拠には使用できません。

---

## `v0.4.3` の主な改善点（上流 NatuPy `v0.2.0` 同期・物理数値安全性強化）

- **上流 NatuPy `v0.2.0` 固定ピン同期 (`pyproject.toml`, `requirements.txt`, `natupy_comfy/physics.py`, `THIRD_PARTY_NOTICES.md`)**：
  - 依存ピン・導入案内・ライセンス表記を上流 **[NatuPy `v0.2.0`](https://github.com/mino-minomushi/NatuPy)**（`631e85f1375da1ba3989e86978b3cffb07093d74`）へ完全同期し、クリーン環境（`pip` / `uv`）での実インストールと全 36 組の `data/*.json` ロードを確認済み。
- **姿勢→ドライブ変換の `v0.2.0` パリティ修正・入力検証 (`natupy_comfy/physics.py`)**：
  - `_drive_from_poses_fast` を上流 `drive_from_poses(..., loop=False)` に整合（`n=3` を含む非ループ端点スプライン境界条件、`fps` / `h^2` 範囲検査、shape・有限値・ベクトル化右手系正規直交検査、180°曖昧回転の除算前 `ValueError` 送出、出力有限値検査）。
- **高速ベクトル化ステッパーのオーバーフロー保護＆回帰テスト (`natupy_comfy/physics.py`, `tests/test_natupy_v020_parity.py`)**：
  - 高速経路 `_step_arrays_batch` と低体積・低減衰（`vol <= 200 mL`, `damping < 0.5`）向け `h <= 0.001s` 安定化を維持しつつ、`float64` 昇格、実効 `max_substeps`・`sample_indices` 境界検証、全フレーム対象の二乗ノルム／力学／readout／`400_bra` オーバーフロー保護、NumPy 2.x 互換 `np.linalg.solve` フォールバックを追加。
  - 公式 9 体積×4 条件×左右＝72 組の `SwayModel.bake()` パリティ（誤差 `< 1e-13 m`）および異常入力拒否の回帰テストを追加し、実動画スモーク含む **607 件全通過・警告 0 件**（実動画 V2V・静止画アクティビティとも `v0.4.2` 比 `max_abs_diff = 0/255`）。

---

## `v0.4.2` の主な改善点（2パスストリーミング省メモリ・4K Clean-Plate・合成エッジ改善・CI 自動化）

- **CLI 完全 2パスストリーミング化＆外部マスク O(1) メモリ動作 (`cli.py`, `temporal/pipeline.py`, `warp/pipeline.py`, `temporal/shots.py`)**：
  - 全フレーム一括デコードを廃し、Pass 1a（逐次デコード・カット判定・メモリ上限付きチャンク RTMPose・ORT セッション解放）→ Pass 1b（選択済み適格トラックのみ遅延 `PP-HumanSegV2-Lite`＋`uint8 AlphaROI` 圧縮・即解放）→ Pass 2（逐次デコード・単調クリーンプレート読込・3D-SVF ワープ・`ffmpeg` パイプ直結）へ刷新。
  - 720p 192f の NatuPy CLI プロセス Peak RSS を **-61〜65% 削減**（`~867–976 MiB → 340.8 MiB` ONNX auto / `266–277 MiB` 外部 `--person-mask` / `248.2 MiB` `bg_lock=off`）、1080p 192f も **`476.6 MiB`** で安定完走。
  - 外部 `person_mask` / `occlusion_mask` も O(1) メモリ化（4 フレーム有界 LRU＋フレーム単位非有限性 fail-closed 伝播・`_LazyStreamAlphaROI`・`_OccMaskStream`・`_LazyMergedOccView`）。
  - VFR 厳密シーケンシャル読込、MP4/MOV edit-list preroll（`D` フラグ）除外＋コンテナ `format=start_time` 基準の動画初期遅延音声同期（`sf=0` 含む）、入力側 `-t` 音声トリム、I/O 時間のみ監視の ffmpeg ウォッチドッグ、FFmpeg/OpenCV 間の奇数解像度黒枠パディング一致を実装。
- **4K Clean-Plate 前段ストリップ読込＆飽和直前ハイライト対策 (`warp/clean_plate.py`)**：
  - 露出ゲイン前段のフルフレーム float32 コピーを撤廃し、4K 8f の `tracemalloc` ピークを **-85.5%〜-86.3% 削減**（`255.5 → 37.0 MiB` moving / `257.3 → 35.3 MiB` static、境界一致ストリップ `dilate`・`BORDER_REPLICATE` 補間一致）。
  - Pass B / Pass C の `exp_std` 予測式にクリッピング考慮 `min(1.0, ref / g)`（`k <= 64` ビットマスク＋`k > 64` 有界再走査）を導入し、飽和直前（`0.96–0.97`）ハイライトでの誤棄却を改善。
- **ワープ高速化＆合成エッジ改善 (`warp/render.py`, `warp/clean_plate.py`)**：
  - 4ch `(c, w)` 統合 pull-push ピラミッド、タイト bbox 静的コントロール検査、単一確保 `uint8→float32` 変換、フルドメイン pull-push 再利用により Layer 4 Total **`8.679 ms/frame`**（`-9.9%` vs `v0.4.1`）、正面 `S1_front` ワープも短縮（in-mem `4.21s → 3.70s` / CLI `13.79s → 12.15s`）。
  - 除染フォールバック境界（`w_den_raw >= 0.015`）を対称スムーズランプ（`0.015..0.025`）で連続化し、`interior_holes` と `active_src_mask` を整合（unmasked 参照と差分 `0.0`）。
- **GitHub Actions CI・ゼロ警告・3 ワークフローオフライン E2E (`.github/workflows/ci.yml`, `nodes.py`, `perception/protocol.py`, `tests/test_v042_phase1.py`)**：
  - Python 3.10 / 3.12 CI で全テスト・`v0.4.1` 精度ゲート・高速ベンチマークを `-W error::RuntimeWarning -W error::ResourceWarning` で自動実行。全 588 テスト（実動画スモーク 4 件含む）で **0 failed / 0 skipped / 0 警告** を達成。

| 指標 (`v0.4.1` → **`v0.4.2`**) | `v0.4.1` | **`v0.4.2`** | 変化 |
|---|---:|---:|---:|
| 720p 192f CLI Peak RSS（NatuPy プロセス, ONNX auto） | ~867–976 MiB | **340.8 MiB** | **-61〜65%** |
| 1080p 192f CLI Peak RSS（NatuPy プロセス, ONNX auto） | — | **476.6 MiB** | 1080p 安定完走 |
| 4K 8f 露出ゲイン `tracemalloc`（moving / static） | 255.5 / 257.3 MiB | **37.0 / 35.3 MiB** | **-85.5% / -86.3%** |
| 実動画 7 クリップ CLI Peak RSS（`O1` + `S1`–`S6`） | 503–522 MiB | **315–329 MiB** | **-36〜37%** |
| Layer 4 Total（`--suite full`, 48f @ 512×512） | 9.629 ms/f | **8.679 ms/f** | **-9.9%** |
| 正面 / 側面 FEM 12 点 MeanEPE（マスク外 `0`） | 3.318 / 4.633 mm | **3.318 / 4.633 mm** | 完全維持 |

---

## `v0.4.1` の主な改善点（高速化・FEM 精度向上・堅牢化）

- **3D-SVF FEM 12 点精度＆横向き再現性の大幅改善 (`surface3d.py`)**：正面共分散ブロック不変・狭義 SPD・全容積単調性・yaw 連続性・遠景壁 `0/255` 保護を維持しつつ 3D 楕円体・3 ゾーン重み・`Q0_lo` 下極共分散を最適化し、正面 MeanEPE **-47.3%**（`6.298 → 3.318 mm`）・側面 MeanEPE **-29.3%**（`6.555 → 4.633 mm`、側面 `U3` **11.6×** 改善、`B3/U3 = 2.035` vs GT `2.128`）を達成。
- **Layer 4 `2.25×` 高速化＆省メモリ化 (`clean_plate.py`, `render.py`, `jacobian.py`, `pipeline.py`, `surface3d.py`)**：分離 2-pass SIMD バイリニア、事前 `dec_eff` ゲート＋正確 `7×7` 4×4-cubic `active_src_mask`＋`pad=13` クロップ除染、融合局所 Jacobian ダンピング＋float32 丸め誤差上界ガード、静的ショットのマスク遅延確保、128K 画素ストリップ分割フル解像度露出検証（4K でも Pass C 増分 `36–38 MiB` tracemalloc）を導入。
- **知覚・時系列・安全性の堅牢化**：SimCC サブピクセル精密化＋非有限軸ガード、緩やかなカメラパン保持（`0.02 px/f` デッドバンド）、手動追従遮蔽復帰の NCC 検証、パディングソース領域の連続値ソフト遮蔽除外、非有限直接プレートのソース領域フォールバック、順序不変な露出ゲイン＋予測輝度変化による静的コントロール保護、壁時計 HTTPS ダウンロードタイムアウト監視、EN/JA 未成年ガード強化。
- **再現可能な CPU ベンチマークスイート（[`benchmarks/natupy_bench.py`](benchmarks/natupy_bench.py)）**：`v0.4.0` vs `v0.4.1`（`--suite full`, 48f @ 512×512）：

| 指標（`benchmarks/natupy_bench.py --suite full`, 48f @ 512×512） | `v0.4.0` | **`v0.4.1`** | 改善幅 |
|---|---:|---:|---:|
| 正面 0° FEM 12 点 MeanEPE (mm) | 6.298 | **3.318** | **-47.3%** |
| 側面 90° FEM 12 点 MeanEPE (mm) | 6.555 | **4.633** | **-29.3%** |
| 側面 90° `U3` (mm, GT `7.695`) / `B3/U3` (GT `2.128`) | 0.506 / 21.96 | **5.854 / 2.035** | **11.6×** / 誤差 4.4% |
| Anime Lineart `LapSharpRatio`（マスク外 `0`） | 0.5880 | **0.8436** | **+43.5%** |
| 時間ジッタ `dy_mae` (px, `corr = 1.0000`) | 0.0128 | **0.0088** | **-31.3%** |
| **Layer 4 Total 処理時間 (ms/frame)** | 20.661 | **9.178** | **2.25× 高速化** |
| Still Canvas 処理時間 (ms/frame) | 57.358 | **17.039** | **3.37× 高速化** |
| Full Suite 所要時間 / Peak RSS | 12.28s / 1415 MiB | **5.90s / 1055 MiB** | **2.08× / -25.5%** |

---

## v0.4.0 4 層アーキテクチャ（統一 3D 投影 SVF 刷新・Haar / 2D TPS / Telea 完全撤去）

1. **Layer 1 — 知覚 (`natupy_comfy/perception/`)**：
   - **自動キャッシュ Pure-CPU ONNX (`OnnxCpuBackend`, 合計 `31.77 MB`, Apache-2.0)**：
     - 検出：`YOLOX-nano`（HumanArt+COCO, `3.72 MB`, SHA-256 検証）
     - 姿勢：`RTMPose-s`（Body7 `256×192` SimCC COCO-17, `21.89 MB`, SHA-256 検証）
     - 人物マスク：**Person-ROI クロップ `PP-HumanSegV2-Lite FP32`**（`6.16 MB`, `192×192`, `1.45×` 拡張枠＋中心連結成分抽出で遠景誤検出ゼロ）
     - 初回利用時に HTTPS 経由で `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models` へアトミック保存・SHA-256 検証します。`HTTPS_PROXY` 環境での安全な HTTPS CONNECT トンネリングと透過型 TUN / Fake-IP DNS 向けオプトイン `NATUPY_ALLOW_PROXY_DNS=1` に対応しつつ、直接接続時の SSRF パブリック IP ピン留め・HTTPS 限定リダイレクト検証・厳格 TLS 検証を維持します。`NATUPY_OFFLINE=1` / `--offline` では通信を一切行いません。Layer 1 終了直後に全 ONNX セッションを明示解放してピーク RAM を抑えます。
   - **ComfyUI 外部 Pose/Mask ゼロダウンロード直結パス (`ExternalPassthroughBackend`)**：
     - `pose_keypoints` / `pose_keypoints_json`（COCO-17 / OpenPose-18 / Body-25 / WholeBody-133）接続時は YOLOX と RTMPose を完全にスキップします。
     - さらに外部 `person_mask`（`MASK`）を接続（または `bg_lock_mode="external_only"` / `"off"`）すると、**`onnxruntime` の import すら行わず完全ゼロダウンロード**で動作します。
   - **手動 ROI (`ManualPerceptionBackend`)**：基準アンカー付きマルチパッチ追従（マルチスケールズーム・FB チェック・ロスト時ラッチ）を維持し、任意の ROI `PP-HumanSegV2-Lite` マットに対応します。
2. **Layer 2 — 時系列・運動学・ケイデンス (`natupy_comfy/temporal/`)**：
   - ショット分割 (`shots.py`)、視点非依存 1 対 1 Hungarian トラックレット結合＋3 フレーム持続フィルタ (`tracklet.py`)、頭回し耐性付き連続 `yaw(t)`・**肩反転による真の 180° 背面抑制**・横向き／斜め時のマット基準前胸壁登録・腕上げ `w_pose` (`kinematics.py`)、RANSAC カメラ補償＋ショット累積移動量 (`cam_cum_dx`/`cam_cum_dy`) (`camera.py`)、前景 2/3 コマ保持検出 (`cadence.py`)、実 COCO-17 肘/手首カプセル遮蔽 (`occlusion.py`)、6 トリガー低信頼ゼロ減衰ステートマシン (`fail_closed.py`)。
3. **Layer 3 — 物理 (`natupy_comfy/physics.py`)**：
   - 両側 (`L`/`R`) ベクトル化 NatuPy FEM ステッパー（`0.0–984.55 mL`、`none`/`bikini`/`bra`/`sports`、`softness`/`damping`、開始スパイクを抑えた C2 プリロール）。
4. **Layer 4 — 統一 3D 投影微分同相 SVF ワープ＆2 層クリーンプレート合成 (`natupy_comfy/warp/` + `composite.py`)**：
   - **角度閾値によるモード切替を完全撤廃**：yaw と chest_tilt は 3D 回転行列 `R(yaw, tilt)` と 3D 半球外向き法線可視性 (`surface3d.py`, `tps.py`、25 mm 3D 深度ヒステリシスで正面ジッター反転ゼロ) のみを通じて連続反映され、旧 `45°`/`56.7°`/`70°` の切替段差と横向きの角張り・ビーク現象を解消しました（`20 mm` 標準連続性スイープ `±100°` 全域で `max Δfield <= 0.27 mm / 0.1°`）。
   - **解剖学的 3D 胸壁ヒンジ回転ドーム＋微分同相 SVF (`surface3d.py`, `svf.py`)**：NatuPy 19 点肋骨付着境界に厳密拘束された 3D 楕円体（画面座標ピンなしで標準基準検証上の鎖骨・正面袖変位 `0.00 mm`）、`C^∞` soft-Z 左右ブレンド、6 段 scaling-and-squaring SVF 積分（`φ⁻¹ = exp(-v)`、Pure CPU **`0.43 ms/frame`** キャッシュ時 / `1.14 ms/frame` コールド時）＋ `C^2` 厳密単調な発散・せん断ソフトニー（`10×` 合成極限入力でも粗格子 SVF `min_det_j >= 0.31`）。
   - **2 層クリーンプレート復元＆統一プリマルチプライ合成 (`clean_plate.py`, `render.py`)**：Tier-1（既定 `sample_stride=1`・上限 `max_samples=24` 適応サンプリング、パン拡張キャンバス・Welford 分散棄却・局所露出追従・`all_confirmed_adults` / `target_track=K` 両対応のフレーム単位傍観者マスク＆拡張枠除外〔長期検出欠落を含む未カバーフレームは Tier-1 対象外〕・崩壊フレーム除外・`cam_motion_known=True` 時のみ有効のカメラ補償済みショットモザイク）＋ Tier-2（侵食背景ガウシアン pull-push ピラミッド、`cv2.INPAINT_TELEA` による前景にじみを完全排除）。自動推定遮蔽物は距離変換で滑らかに減衰させて二重輪郭継ぎ目を防ぎ、外部遮蔽マットは最前面に合成します。動画 (`pipeline.py`) と静止画 I2V (`still.py`、内蔵マットの `strict_interior` では `alpha < 0.50` の元背景を厳格保護、外部ソフトマスク指定時は `strict_external` として `alpha == 0` を厳格固定) で同一の SVF エンジンを共有します。
   - **境界クリップ対応 Jacobian 安全ネット＆ひずみテレメトリ (`jacobian.py`, `render.py`, `composite.py`)**：フレーム端減衰＋実際の float32 `cv2.remap` 座標に対する無条件 IEEE-754/float64 4 隅 `det J >= 0.20` 検証、全 VAE ストライドでの `latent_mask` 外部マスク厳格除外、方向性ひずみ指標（`peak_strain_ratio`, `min_singular_value`, `max_singular_value`, `unobserved_disocc_frac`, `warp_engine="svf_3d_v040"`）、遅延 `1×` Stage-2 合成。

![v0.3.0 Pure-CPU ONNX 知覚ショーケース（実写・アニメ・180°背面・複数人・暗所ネオンアニメ）](docs/v030_onnx_perception_showcase.png)

### 背景保護モード (`bg_lock_mode`)

| モード | 挙動 | 推奨用途 |
|---|---|---|
| **`auto`** *（既定）* | **全角度統一 3D SVF プリマルチプライ合成 (`unified_3d_svf`)**：正面・斜め・横向き・連続ターン全域を**角度切替なし**で連続処理し、2 層クリーンプレート上で胸の輪郭を丸く自然に動かしつつ、未接触背景は `0/255` 完全無変更・3D 肋骨境界で襟や袖の引きずりを防止します。外部 `person_mask` 明示時はネイティブ解像度（1px 穴含む）で厳格除外。マット欠落キャッシュ時は安全停止。 | 一般の実写・2D アニメ動画（正面・斜め・横向き・ターン） |
| **`external_only`** | 外部 `person_mask`（またはキャッシュ済み外部マット）を必須とし、`person_mask <= 0` 画素（1px 穴含む）をビット単位で無変更維持。マスク未指定時は安全停止（`SKIPPED_MATTE_COLLAPSE`）。 | SAM2 / BiRefNet 等の外部マスク連携 |
| **`strict_interior`** | 内蔵 ONNX マットを使い、元の背景画素をすべて `0/255` 無変更に保つ内部限定モード（輪郭境界は固定）。 | 厳格な元境界固定が必要な用途 |
| **`off`** | 背景ロックを無効化し `person_mask` を無視。 | 切抜き済み素材・比較検証 |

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
| **`NatuPyPhysicsWarpV2V`** | 全角度統一 3D 投影微分同相 SVF ワープ（`0.0–984.55 mL`、角度切替なし）、2 層クリーンプレート合成／`AlphaROI` 背景保護、`det J >= 0.20` ガード、複数人対応、`bust_mask` + ひずみ/露出 `latent_mask` | `images`, `bust_mask`, `debug_preview`, `applied`, `gate_reason`, `telemetry_json`, `latent_mask`, `needs_stage2` |
| **`NatuPyCompositeStage2`** | ComfyUI 遅延 `1x` Stage-2 合成（境界リング低周波カラーマッチ付き） | `images`, `used_stage2` |
| **`NatuPyMotionPreview`** | Pure-OpenCV 3 パネル波形プレビュー（`Thorax Y`, `N3/U3/B3 dY`, `N3 dZ`） | `image`, `summary`, `metrics_json` |

![NatuPy 波形プレビュー例（450 mL 補間 none・縄跳び）](docs/motion_preview_example.png)

---

## 実測ベンチマーク＆検証マトリクス（`v0.4.0`・Pure CPU）

### 1. 単体 CLI 処理時間＆ピークメモリ実測（新規サブプロセス・PyTorch ゼロ・GPU ゼロ）

`natupy-warp`（`743.54 mL` / `none` / `additive` / `bg_lock_mode=auto` / `libx264`＋音声コピー、OpenCV 5.1、`onnxruntime 1.32`、`OPENBLAS_NUM_THREADS=1`）による通し計測。Layer 4 `build_3d_svf_field`（`56×56`, `n_steps=6`）は Pure CPU で **`0.430 ms/frame`**（キャッシュ時、`1.142 ms/frame` コールド時）です：

| テスト動画 | 解像度 / フレーム数 | v0.3.0（2D TPS + Telea） | **v0.4.0（3D SVF + クリーンプレート）** | 備考 |
|---|---|---:|---:|---|
| **横向き縄跳び（`O1_side`）** | `960×544`, 124f（5.2秒） | `12.64秒` / `459.2 MiB` | **`13.63秒` / `451.1 MiB`** | 省メモリ化、丸い凸輪郭・二重輪郭ゼロ・クリップ後 `detJ>=0.205`・壁 `0/255` |
| **縦長 720p 実写（`final.mp4`）** | `720×1280`, 192f（8.0秒） | `27.86秒` / `872.7 MiB` | **`26.41秒` / `896.1 MiB`** | 高速化、統一 3D SVF・襟/袖歪みなし・クリップ後 `detJ>=0.203` |
| **縦長 720p アニメ（`anime1`）** | `720×1280`, 192f（8.0秒） | `31.69秒` / `831.1 MiB` | **`27.48秒` / `878.9 MiB`** | **処理時間 `-13%`**、完全自動 ONNX＋統一 3D SVF・クリップ後 `detJ>=0.201` |

### 2. ボリューム連続掃引検証（`0.0 → 984.55 mL`・横向き縄跳び・同一フレーム `f=10`）

全タイルで**同一フレーム `f=10` の実描画 `N3` 変位**と固定黄色 `REF` ラインを比較。胸の輪郭先端が丸い凸形状のままピンク線まで単調に持ち上がり、未接触の背景壁（`x >= 590`）は **`0/255` 完全無変更**、`outside_mask = 0.0000` を維持しています（なお `100 mL` の生ピークは `O1_side` の静止デッドバンド未満のため正常にスキップされます）。

| ボリューム（`none` / `additive`） | `f=10` 実変位 `N3 dY` | `f=10` 実効 `eff` | 動画最大 `eff` | 最小 `det J`（float64） | マスク外差分 |
|---|---:|---:|---:|---:|---:|
| `0 mL`（元動画パススルー） | `0.0 px` | `0.0 px` | `0.0 px` | `1.000` | `0.0000` |
| `200 mL` | `-2.9 px` | `3.2 px` | `10.7 px` | `0.425` | `0.0000` |
| `300 mL` | `-8.9 px` | `9.5 px` | `16.5 px` | `0.210` | `0.0000` |
| `534.21 mL` | `-24.6 px` | `27.5 px` | `31.9 px` | `0.205` | `0.0000` |
| `743.54 mL` | `-29.0 px` | `33.4 px` | `33.6 px` | `0.205` | `0.0000` |
| `984.55 mL` | **`-29.9 px`** | **`34.2 px`** | **`34.2 px`** | **`0.205`** | **`0.0000`** |

![0〜984.55 mL 横向き 3D-SVF 単調スイープ検証](docs/verification_0_to_985ml_sweep.png)

### 3. 衣装サポート条件（`sports` / `bra` / `bikini` / `none`）＆ `softness` 検証

| 条件設定（`O1_side`, `f=10`） | `f=10` 実変位 `N3 dY` | `f=10` 実効 `eff` | 動画最大 `eff` | 最小 `det J` |
|---|---:|---:|---:|---:|
| `743.54 mL` — **`sports`** | `-13.6 px` | `14.6 px` | `15.9 px` | `0.228` |
| `743.54 mL` — **`bra`** | `-19.1 px` | `20.8 px` | `24.9 px` | `0.205` |
| `743.54 mL` — **`bikini`** | `-27.0 px` | `30.4 px` | `32.5 px` | `0.204` |
| `743.54 mL` — **`none`** | `-29.0 px` | `33.4 px` | `33.6 px` | `0.205` |
| `534.21 mL` — `bra`, **`softness=1.0`** | `-7.6 px` | `8.1 px` | `12.3 px` | `0.278` |
| `534.21 mL` — `bra`, **`softness=1.8`** | `-19.8 px` | `21.7 px` | `21.7 px` | `0.224` |

![衣装条件（sports/bra/bikini/none）および softness 比較検証](docs/verification_conditions_and_softness.png)

### 4. 実写＆アニメ 9 パターン実動検証マトリクス（`v0.4.0`）

| パターン | 知覚（`OnnxCpuBackend`） | 検証結果 | マスク外差分 |
|---|---|---|---:|
| **P1: 正面ジョグ（実写）** | `onnx_yolox_rtmpose` (`front`) | 統一 3D SVF（`600 mL bra`, `dY=-10.1px`, `eff=10.9px`, `detJ=0.29`）、RANSAC カメラ補償 | `0.0000` |
| **P2: 静止立位（実写）** | `onnx_yolox_rtmpose` (`front`) | `SKIPPED_STATIC_DEADBAND` — ビット完全一致パススルー（`0/255`） | `0.0000` |
| **P3: 手・腕の交差遮蔽（実写）** | `onnx_yolox_rtmpose` + 遮蔽 | 前腕をクリーン保護して腕歪みゼロ（`600 mL bra`, `dY=-7.7px`, `eff=8.5px`, `detJ=0.55`） | `0.0000` |
| **P4: 180° ターン背面（実写）** | `onnx_yolox_rtmpose` (`back`) | 角度切替なし連続ターン＋肩反転背面抑制：**`56/124f` 完全 `w_yaw=0.0`**（`0/255`, `detJ=0.22`） | `0.0000` |
| **P5: 成人 2 名並び（実写）** | `onnx_yolox_rtmpose` (`ppl=2`) | 既定フェイルクローズド `SKIPPED_MULTI_PERSON_NO_TARGET`（`0/255`） | `0.0000` |
| **P6: 横向き縄跳び（実写）** | `onnx_yolox_rtmpose` (`side_right`) | 丸い凸輪郭 3D ヒンジ回転 SVF＋2 層クリーンプレート（`743.54 mL none`, `dY=-29.4px`, `eff=33.6px`, `detJ=0.205`, 壁 `0/255`） | `0.0000` |
| **P7: 縦長 720p 実写** | `onnx_yolox_rtmpose` (`front`) | 統一 3D SVF バウンス（`743.54 mL none`, `dY=-46.9px`, `eff=53.8px`, `detJ=0.203`）、襟・袖歪みなし | `0.0000` |
| **P8: 縦長 720p アニメ** | `onnx_yolox_rtmpose`（完全自動） | 自動骨格＆人物マスク検出＋統一 3D SVF（`743.54 mL none`, `dY=-41.6px`, `eff=47.9px`, `detJ=0.201`） | `0.0000` |
| **P9: 成人アニメ 2 名（`A3`）** | `onnx_yolox_rtmpose` (`ppl=2`) | 2D アニメでもフェイルクローズド `SKIPPED_MULTI_PERSON_NO_TARGET`（`0/255`） | `0.0000` |

![実写＆アニメ 9 パターン検証マトリクス（v0.4.0）](docs/verification_patterns_matrix.png)

---

## インストール・オフライン運用・単体 CLI

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

キャッシュ探索順：`--model-dir` / `model_dir` → `$NATUPY_MODEL_DIR` → `$XDG_CACHE_HOME/natupy/models` → `~/.cache/natupy/models`。オフライン時は `NATUPY_OFFLINE=1` または `--offline` を指定してください。`HTTPS_PROXY` 設定時は安全にプロキシ経由で取得し、透過型 TUN / Fake-IP DNS 環境では `NATUPY_ALLOW_PROXY_DNS=1` を指定できます（HTTPS 限定・厳格 TLS・SHA-256 検証は常に強制）。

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
