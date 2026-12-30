# ComfyUI-NatuPy（日本語）

[English README](README.md)

成人キャラクター向けの軽量 FEM 胸部物理モデル **[NatuPy](https://github.com/mino-minomushi/NatuPy)**（MIT ライセンス・19 点変位応答）を ComfyUI の動画生成ワークフロー（MiniMax-H3 / `ComfyUI-Mie-Tela`・Wan・LTX・HunyuanVideo など）へ統合するカスタムノードパック（`v0.2.5`・全 7 ノード）です。

> **対象範囲と安全ガイドライン**
> - **成人 AI 生成／CG キャラクター限定**：NatuPy は大人の体のみを対象としています（`adult=True`）。`NatuPyPhysicsWarpV2V` では **`confirm_adult_character=True` と `confirm_generated_or_cg=True` の両方**（初期値はいずれも `False`）の明示確認が必須であり、実在人物の無断加工ではなく AI 生成・CG・アニメキャラクター用途に限定されます。
> - **共通のフェイルクローズド未成年ガード**：`NatuPyPromptGateAndInject`（`rule_plus_llm` の LLM 出力再検査を含む）と `NatuPyPhysicsWarpV2V` の双方で共通ガード `check_minor_guard` を実行し、18 歳未満の数字／英語スペル年齢・ハイフン付き学校表現・成人語併記時の混合未成年語を強制ブロックします。
> - **FEM 近似モデル（人実測ではありません）**：医療判断や衣料品性能の根拠には使用できません。

---

## v0.2 アーキテクチャ（デフォルト純 2.5D ワープ ＋ 損傷時のみ遅延 Stage-2 修復）

1. **ショット分割・両側シミュレーション・高速正規化 TPS ワープ**：
   - `NatuPyTrackAndAnalyze` がカット境界を自動分割（カット跨ぎゼロ）、複数人物時のフェイルクローズド判定（`target_track < 0` で自動スキップ）、実写顔（Haar）・アニメ／イラスト顔（同梱 MIT `lbpcascade_animeface.xml`＋弱 Haar 調停）・全身（HOG）・茶髪／ポニーテール分離付き肌領域フォールバックの自動検出、横向きでも崩れない垂直基準の `px_per_mm`、連続 `yaw(t)`、腕上げガード、カメラ補償 3D 胸郭ドライブ、SNR ゲート付き既存揺れ観測、遮蔽マスク（外部 `MASK` または内蔵前腕カプセル＋DIS 外れ値）を出力します。
   - `NatuPyPhysicsWarpV2V` は **`side="L"` と `side="R"` の両側**をショット毎に独立シミュレーションし、横向き速度を `R(yaw)^T` で前後 `drive[2]` へ正しく回転（カメラ側乳房のみ描画、正面・斜めは両側独立投影）。自動モードと **`roi_mode="manual"` の双方**で GrabCut 背景ロック（`bg_lock`）を適用し（手動モードはユーザー指定 `manual_chest_x` を保持し、`view_angle="auto"` の既定は `"front"`）、事前計算した正規化 TPS 基底＋変位場テーパリング（アルファ二重輪郭なし）＋ **`det J >= 0.2` ヤコビアン反転ガード**＋残差デジューム（`warp_mode="residual"`）＋静止デッドバンド（ビット同一素通り）を適用します。
2. **損傷駆動の遅延（Lazy）Stage-2 合成（`NatuPyCompositeStage2`）**：
   - `needs_stage2` は固定ピクセル閾値ではなく、**実際のワープ損傷**（`det J` クランプ発生・遮蔽解除ホール面積 `> 4%`・横顔シルエット破綻・静止画キャンバス `B == 1`）時のみ `True` になります。
   - `NatuPyCompositeStage2` は ComfyUI の `check_lazy_status` により `needs_stage2=False` 時は Stage-2 V2V 枝を実行せずスキップします。実行時はマスク外縁リングの低周波色合わせ後に `1x` 等倍合成し、背景・遮蔽物を一切汚しません。（※遅延 Stage-2 枝に直接 `PreviewImage` を繋がないでください。）
3. **任意のゼロ VRAM セマンティックアドバイザー（`NatuPySemanticAdvisor`）**：
   - 標準ライブラリ `urllib.request` のみで動作（依存追加ゼロ・重み同梱ゼロ・リダイレクト/プロキシ無効・1 MiB 応答上限・既定は `127.0.0.1` ループバック限定、トークン等はサーバー側環境変数 `NATUPY_ADVISOR_API_KEY` / `NATUPY_ALLOW_REMOTE_ADVISOR=1` 経由）。
   - **単調拒否（`final = min(rules, advice)`）** のみ許可：鎧／厚手コート・非生物・低閾値安全拒否を衣服判定より先に独立評価して保持し、衣服可動域の縮小（`sports` / `bra` / `bikini` のみ、`none` は決して推定しない）、接触遮蔽時の慎重フェード切替のみ行い、未起動時はルール結果へ無劣化フォールバックします。

---

## 同梱 7 ノード（カテゴリ：`NatuPy/Physics`）

- **`NatuPySimulate`**：両側（`L`＋`R`）対応の NatuPy `mL` 物理シミュレーター（`0.0〜984.55 mL`、`0〜100 mL` は `100 mL` 基準の線形補間）。
- **`NatuPyPromptGateAndInject`**：日英自動判定ゲート（共通未成年ガード＋`0 mL` 素通り＋任意 `allow_male_subjects` 成人男性大胸筋ユーモア描写＋LLM 出力再検査）＋生数値ゼロの映像言語翻訳。
- **`NatuPyTrackAndAnalyze`**：ショット分割・`#0/#1` 番号ラベル付き複数人物保護（任意 `track_all_people=True`）・カメラ補償・連続 `yaw`・既存揺れ観測・遮蔽マスク解析。
- **`NatuPySemanticAdvisor`**：任意の外付け軽量 VLM/LLM アドバイザー（`d1-2B` `/v1/systemone`・OpenAI 互換 `/v1/chat/completions`・`auto`）。
- **`NatuPyPhysicsWarpV2V`**：両側正規化 TPS ワープ（`0.0〜984.55 mL`）、`det J >= 0.2` ガード、ハイブリッド遮蔽リマップ、任意 `multi_person_mode="all_confirmed_adults"`＋人物別 `per_track_volumes_json`（例 `{"0": 0, "1": 635}`）、`bust_mask`＋`latent_mask`・`needs_stage2` 出力。
- **`NatuPyCompositeStage2`**：ComfyUI Lazy 対応の `1x` Stage-2 色合わせ合成ノード。
- **`NatuPyMotionPreview`**：Pure-OpenCV 3 段波形プレビュー描画ノード。

---

## ノード接続ガイド（ComfyUI 実画面スクショ）

`examples/` 配下のワークフロー JSON は、そのまま ComfyUI のキャンバスへドラッグ＆ドロップして読み込めます。実行前に `confirm_adult_character`（および `NatuPyPhysicsWarpV2V` の `confirm_generated_or_cg`）を成人 AI／CG 映像の確認後に `true` へ切り替えてください。

### 1. 基本構成：動画・アニメ自動追従ワープ ＋ 遅延 Stage-2 合成（推奨）
- **JSON**: [examples/workflow_02_self_refine_v2v.json](examples/workflow_02_self_refine_v2v.json)
- **接続手順**:
  1. 左端の `IMAGE` Reroute へ、動画フレーム（VHS `LoadVideo` や T2V の `VAEDecode` 出力）または静止画（`LoadImage`）を接続し、**`NatuPyTrackAndAnalyze.images`** と **`NatuPyPhysicsWarpV2V.images`** の両方へ分岐します。
  2. `NatuPyTrackAndAnalyze.track` → `NatuPyPhysicsWarpV2V.track`（実写顔・アニメ顔・全身・遮蔽・カメラ移動を自動解析）。
  3. 任意で `NatuPyPromptGateAndInject` の `prompt` → `NatuPyPhysicsWarpV2V.prompt`、`applied` → `enable_gate` を接続するとプロンプト側からも自動ゲート連動します。
  4. `NatuPyPhysicsWarpV2V` の `images` / `bust_mask` / `needs_stage2` → `NatuPyCompositeStage2` の `base_images` / `composite_mask` / `needs_stage2` → `PreviewImage`（または動画保存ノード）へ接続します。
  5. **通常は `stage2_images` 未接続のまま（純 2.5D 高速モード）で完結**します。Stage-2 V2V サンプラーを繋ぐ場合のみ `latent_mask` をサンプラーへ渡し、その出力を `stage2_images` へ接続してください（※遅延 Stage-2 枝に直接 `PreviewImage` を繋がないでください）。

![ComfyUI 標準 V2V ノード接続例（workflow_02）](docs/workflow_02_v2v_connection.png)

### 2. プロンプト自動強化 ＋ 両側波形プレビュー
- **JSON**: [examples/workflow_01_gated_prompt_physics.json](examples/workflow_01_gated_prompt_physics.json)
- **接続手順**:
  - 上段：`NatuPyPromptGateAndInject.prompt`（`STRING`）をお使いの T2V／V2V テキストエンコーダーへ接続（日英自動判定・生数値ゼロの映像表現へ変換）。
  - 下段：`NatuPySimulate.motion` → `NatuPyMotionPreview.motion` → `PreviewImage` で指定 `mL`・衣装条件の物理応答波形を事前確認できます。

![ComfyUI プロンプト連携・波形プレビュー接続例（workflow_01）](docs/workflow_01_prompt_preview.png)

### 3. 任意オプション：ゼロ VRAM CPU アドバイザー（`d1-2B`）連携
- **JSON**: [examples/workflow_03_semantic_advisor_d1.json](examples/workflow_03_semantic_advisor_d1.json)
- **接続手順**:
  - `IMAGE` を `NatuPyTrackAndAnalyze`・`NatuPySemanticAdvisor`・`NatuPyPhysicsWarpV2V` の 3 ノードへ分岐し、`NatuPyTrackAndAnalyze.track` を `NatuPySemanticAdvisor.track` と `NatuPyPhysicsWarpV2V.track` へ、`NatuPySemanticAdvisor.advice` を `NatuPyPhysicsWarpV2V.advice` へ接続します（未起動時は `use_rules` で無劣化フォールバック）。

![ComfyUI 任意 CPU アドバイザー連携例（workflow_03）](docs/workflow_03_semantic_advisor.png)

---

## 実動画パターンの検証結果（`v0.2.1`・全 8 パターン）

`pip install -r requirements.txt`（`opencv-python 4.x`）の標準構成・外部ポーズ JSON なし・CPU のみで、`960x544`（`24 fps`・124 フレーム）の多様な実生成動画を検証済みです。全パターンで **4 隅ピクセル `det J >= 0.20`（画素反転ゼロ）** と **マスク外差分 `0.0000`** を満たしています（Haar / HOG が同梱されない Debian 版 OpenCV や OpenCV 5.0 環境では自動でフォールバック追従します）。

### 1. `0.0 → 984.55 mL` 連続スイープ（横向き縄跳び・胸部拡大）
- **`0 mL`（`residual` 既定）**：元動画の既存揺れを逆位相で抑制（制振、`per_track_volumes_json` 内でも同様）。
- **`0 mL`（`additive`）**：完全ビット同一素通り（`per_track_volumes_json` で特定人物を完全無変化にする用途向け）。
- **`100 → 984.55 mL`（`none`）**：4 隅 `det J >= 0.20` と `outside_mask = 0.0000` を保ったまま、実効ピーク変位 `eff`（`0.0 → 3.4 → 13.0 → 30.4 → 37.4 → 38.8 px`）と胸部 ROI の `p95` 差分（`0.0 → 6.4 → 14.6 → 28.3 → 29.6 → 35.4`）が全領域で単調増加します。

![0〜984.55 mL 横向き胸部拡大スイープ](docs/verification_0_to_985ml_sweep.png)

### 2. 多様パターン検証マトリクス

| パターン | 検出・ゲート（`opencv-python 4.x`） | 検証された挙動 | マスク外差分 |
|---|---|---|---:|
| **P1: 正面ジョギング（移動カメラ）** | `opencv_haar`（正面） | 両側 L+R 独立ワープ（`400 → 744 mL` 単調増加）、RANSAC カメラ補償 | `0.0000` |
| **P2: 静止立ち姿** | `opencv_haar`（正面） | 静止デッドバンドで既定 `bra` `residual` を自動スキップ（完全ビット同一素通り） | `0.0000` |
| **P3: 手が胸元を横切る遮蔽** | `opencv_haar`＋DIS オクルージョン | 胸前の腕を自動赤マスクで保護、腕が開くと滑らかに再開 | `0.0000` |
| **P4: 正面 → 180° 背面 → 正面** | `opencv_haar`＋HOG ブリッジ＋顔向き判定 | ドリフトなし追従＋顔肌連続性による背面区間の `w_yaw → 0.0` ベストエフォート減衰（逆光の明るい髪等で一部残存するため、完全な背面無効化には DWPose 等のポーズ入力推奨） | `0.0000` |
| **P5: 実動画 2 人同時** | `opencv_haar`（`ppl=2`） | 既定は `#0/#1` ラベル表示＋安全スキップ／`all_confirmed_adults` で `#0=0mL`（`additive` 無変化）・`#1=744mL` の個別適用 | `0.0000` |
| **P6: 成人男性大胸筋ユーモア版** | `allow_male_subjects=True`（`opencv_haar` 横向き） | 既定は男性単体スキップ／明示 ON で大胸筋ユーモア描写＋横向きワープ（未成年ガードは変わらず厳格） | `0.0000` |
| **P7: シーンカット混在（3 カット）** | `detect_shot_cuts`（`shots=3`） | カット跨ぎゼロ：非人物（`0.0000`）→ 正面ジョグ（適用）→ 静止（`0.0000`） | `0.0000` |
| **P8: 非人物動画** | 自動ゲート（`ppl=0`） | 安全スキップ（完全ビット同一） | `0.0000` |

![多様 6 パターン検証マトリクス](docs/verification_patterns_matrix.png)

---

## インストールと任意の CPU `d1-2B` 連携

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/hibalos/ComfyUI-NatuPy.git
cd ComfyUI-NatuPy
pip install -r requirements.txt
```

### スタンドアロン CLI（ComfyUI・PyTorch 不要）
物理計算・追従・安全ゲート・ワープ本体は ComfyUI にも PyTorch にも依存せず CPU 単体で動作します。`pip install -e .`（または `python -m natupy_comfy.cli`）で、既存 MP4 動画や静止画をターミナルからそのまま処理できます（`ffmpeg` がある環境では音声も無劣化コピーされます）：

```bash
# 1. 事前確認のみ（#0/#1 ラベル・検出人数・向きの確認、ワープなし）
natupy-warp input.mp4 --inspect --debug-out inspect.mp4 --print-json

# 2. 動画への物理ワープ適用（補助線・ヒートマップ・同期波形付き検証動画も同時出力）
natupy-warp input.mp4 -o output.mp4 --guide-out verify.mp4 \
  --volume 534.21 --condition none --warp-mode additive \
  --confirm-adult --confirm-cg

# 3. 2 人同時の個別 mL 指定（#0 は additive 0 mL 無変化、#1 のみ 743.54 mL 適用）
natupy-warp two_adults.mp4 -o output.mp4 \
  --multi-person all_confirmed_adults \
  --per-track-volumes '{"0": 0, "1": {"volume_ml": 743.54, "condition": "none"}}' \
  --warp-mode additive --confirm-adult --confirm-cg

# 4. 静止画 1 枚から物理揺れ MP4 を生成
natupy-warp character.png -o bounce.mp4 --volume 400 --condition bra \
  --activity jump_rope --frames 48 --fps 24 --confirm-adult --confirm-cg

# 5. プロンプト変換のみ（動画不要）
natupy-warp --prompt-only --prompt "体育館で縄跳びをする20代の女性、横向き固定カメラ。" \
  --volume 534 --condition none --confirm-adult
```

- CLI でも ComfyUI ノードと完全に同一の安全設計（`--confirm-adult`・`--confirm-cg` 必須、日英ハード未成年ガード、入力ファイル上書き拒否、任意 `--advisor-url` は既定 loopback 限定）を強制します。

**通常利用では `d1-2B` などの外部モデルは不要です**（`workflow_01`・`workflow_02` および上記すべての検証結果は CPU 単体・外部モデルなしで動作します）。鎧・厚手コート・マネキン／銅像・胸元の静止接触遮蔽・スポブラ等の過剰揺れ抑制・画像側での未成年疑い Veto といった**特殊エッジケースの追加安全ブレーキ**を有効にしたい場合のみ、任意で `NatuPySemanticAdvisor` に **`LiquidAI/d1-2B`** を CPU のみ（動画生成用 GPU VRAM 消費ゼロ）で接続してください：
```bash
llama-server -hf LiquidAI/d1-2B-GGUF:Q8_0 \
  -ngl 0 --no-mmproj-offload -b 8192 -ub 8192 --host 127.0.0.1 --port 8080
```
- より軽量な `:Q4_K_M` 量子化や、既存のローカル VLM（Ollama / LM Studio の `Qwen3-VL-2B` 等、`backend="chat_json"` または `"auto"`）でも接続できます。
- サーバー側環境変数（ワークフロー JSON へ秘匿鍵を保存しません）：`NATUPY_ADVISOR_API_KEY`・`NATUPY_LLM_API_KEY`・`NATUPY_ALLOW_REMOTE_ADVISOR=1`・`NATUPY_ALLOW_REMOTE_LLM=1`・`NATUPY_ADVISOR_ALLOWED_ORIGINS`・`NATUPY_LLM_ALLOWED_ORIGINS`（非ループバックへ認証ヘッダを送る場合は明示的なオリジン許可リストが必要）。
- **外部モデルライセンス注記**：`LiquidAI/d1-2B` 等の重みは本リポジトリには同梱・自動ダウンロードされません。別途ご利用の際は **LFM Open License v1.0** の条件をご確認ください。
- 作例ワークフローは `examples/` 配下に 3 本（プロンプト連携・標準 Track→Warp→Lazy Stage-2・`d1-2B` アドバイザー連携）同梱しています。

---

## ライセンス・謝辞

- **ComfyUI-NatuPy**：[MIT License](LICENSE)
- **NatuPy 本体**：[MIT License](https://github.com/mino-minomushi/NatuPy/blob/main/LICENSE)（`Copyright (c) 2026 るー (@ru__ru__ru__ru)`）。詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
- **同梱 `lbpcascade_animeface.xml`**：[MIT License](http://anime.udp.jp/data/lbpcascade_animeface.xml)（`Copyright (C) 2011 by nagadomi@nurs.or.jp`）。詳細は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
