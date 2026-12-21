# Claude Opus 5.6 の実行条件

2026-12-22 JST に Claude Code 2.1.354 の print モードで `claude-opus-5-6` を実行した。コーディネーターがケースを準備し、Claude が単独で制作した。対象は初回の procedural のみ。

## 入力と隔離

リポジトリのルートから次のコマンドで準備した。

```sh
python3 scripts/prepare_case.py .work/claude-opus-5-6-procedural-2026-12-22
```

- [共通の課題文](../../../benchmarks/cafe-selfie-v1/prompts/01-procedural.md) とケースの `PROMPT.md` は SHA-256 `8dab300d7beafc5425b63b63ad067ec4cecb827cc5f5cc9b5000a9208bfb1105`、6,095 バイト。末尾改行を含めて読み、シェルのコマンド置換を通さず、1つの引数で渡した。会話に記録された最初のユーザーメッセージともバイト一致した。
- ケースを作業ディレクトリとし、標準入力を閉じて `claude -p --model claude-opus-5-6 --dangerously-skip-permissions --output-format json` を使用。独立したセッション ID を指定し、`--safe-mode` と `--strict-mcp-config` を有効にした。Agent、WebFetch、WebSearch、Task、TeamCreate を禁止し、推論強度は指定していない。
- macOS のサンドボックスで作業領域のうちケース外へのアクセスを制限した。ケース内の課題文と写真を読めること、親の一覧と既存の実行結果を読めないことを事前に確認した。最初のツールは写真の Read で、画像データが返った。ツール使用記録は Read と Bash のみ。継続指示は0回。

## 認証と時間

実行の前後とも Claude Max の Claude アカウントでログイン済み。firstParty、API キーの指定なし、追加使用量は組織設定で無効。認証経路の記録32件はすべて Anthropic のログイン経由。Claude Code の `modelUsage` が示す `costBasis` は `list` で、`total_cost_usd` は定価換算。請求書の確認は行っていない。

[実行記録](../run.json) に CLI の usage とモデル別の内訳を収録した。入力66トークン、キャッシュ書き込み181,093、読み取り3,751,764 は別項目。出力102,759には思考34,208が含まれる。CLI の処理時間は1,444.919秒、起動から終了までの実測は1,445.253秒。コーディネーターの検証時間は別計上した。

## 独立検証

Blender 5.1.1、Python 3.9 以上、zstd を使用。リポジトリのルートから未使用の出力先を指定する。

```sh
python3 runs/2026-12-22/harness/validate_opus.py \
  --workspace runs/2026-12-22/procedural/claude-opus-5-6 \
  --out .work/opus-5-6-independent-check
```

収録時は制作直後のケースを入力にした。[検証スクリプト](validate_opus.py) は12月19日の[コーディネーター用処理](../../2026-12-19/harness/coordinator_validate.py)を利用する。共通入力、課題文、提出コード8本を別の空ディレクトリにコピーし、ビルド、保存ファイルの再読込とレンダー、報告書の生成を順番に行う。

制作原本と収録用コピーをそれぞれ [inspect_scene.py](../../../scripts/inspect_scene.py) で開き、保存せずに検査する。GLB は収録用コピーから人物の3コレクションのみを書き出し、空のシーンに再インポートする。カメラ名が `CAM_front` などで、共通スクリプトの `diagnostic` という抽出条件から外れるため、[補足の検査](check_frames.py) で4台を明示し、評価後のメッシュ頂点と全カーブ制御点を投影する。毛の太さと制御点間の補間は計測対象外。
