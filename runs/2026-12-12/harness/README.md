# GPT-6.3 Astra の実行記録

## 制作スレッド

2026-12-12（JST）、Mac Studio で対話版 Codex CLI 0.177.3 を起動しました。制作と検証は別のセッションです。コーディネーターが共通入力の準備、起動、監視、検証、収録を担当し、提出コード・形状・材質は Astra が制作しました。

| 項目 | 記録 |
| --- | --- |
| スレッド | `01a2688c-f709-7ab2-9ddd-b1dce9c1e682`、`source=cli`、起動ディレクトリはリポジトリ直下 |
| モデル | `gpt-6.3-astra`、Fast（`priority`）、推論強度 `medium` |
| 作業先 | `.work/gpt-6.3-astra-procedural-2026-12-12/` |
| 制作ターン | 13:39:58.799 から 13:48:25.010 まで。イベント時刻の差は506.211秒、CLI の記録は506,253ミリ秒 |
| 終了確認 | 最終回答、`task_complete`、対話画面の `state=done` を確認後、記録用端末を終了 |
| 追加指示 | 0件。継続指示、推論強度の引き上げ、他のモデルへの切り替えなし |

起動前のキャッシュには指定モデルがなかったため、対話版のモデル選択画面を開きました。GPT-6.3 Astra が選択可能で、更新後のカタログに Fast の ID が `priority` と記載されていました。制作時の `thread_settings_applied` でモデル、ティア、推論強度、起動ディレクトリを照合しました。

`python3 scripts/prepare_case.py .work/gpt-6.3-astra-procedural-2026-12-12 --stage procedural` で新規作成しました。入力は `reference.png`、`upper-body.obj`、`base.obj`、`environment.json`、`ASSET-LICENSE.md` です。最初のツール呼び出しで `input/reference.png` のデコード画像を開いたことを確認しました。

起動には疑似端末と `script -q` を使い、対話版に `--model gpt-6.3-astra -c 'service_tier="priority"' -c 'model_reasoning_effort="medium"' --disable memories` を指定しました。別枠の作業先指示で入出力を今回のディレクトリに限定し、他の提出物へのアクセスとリポジトリ側の作業を分離しました。課題文の要約や制作上の助言は加えていません。送信した1件の本文は [共通原文](../../../benchmarks/cafe-selfie-v1/prompts/01-procedural.md) と末尾の改行を含む6,095バイトが一致しました。Blender の実行パスも原文どおりです。

起動補助プロセスは予備の Enter 送信を記録する前に終了しました。CLI は引数の課題文で自動的に制作を開始しており、端末記録とスレッドを直接監視しました。中断・再送・時間制限による打ち切りはありません。Astra は5枚のレンダーを確認後に袖口を修正し、自ら全方向を再レンダーしました。収録対象はその最終版です。

## 利用量

ChatGPT にログインした Codex のサブスクリプション枠で実行しました。従量課金 API の利用はなく、金額換算はしていません。制作スレッドの56件の応答ごとの記録を合計し、スレッドの累計と照合しました。コーディネーターの作業は含みません。

| 入力 | うちキャッシュ | 非キャッシュ入力 | 出力 | うち推論 | 入出力合計 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,613,176 | 2,558,848 | 54,328 | 17,304 | 1,338 | 2,630,480 |

## 技術検査

[検証スクリプト](coordinator_validate.py) と [収録用のパス処理](publication_metadata.py) は Python 3.9 以降、zstd CLI、Blender 5.1.1 を使います。リポジトリ直下から、出力先に未使用のディレクトリを指定します。次の例は収録済みの提出物を読み、検証結果を `.work/` に分けて保存します。検証時の入力には、同じ手順で制作直後の作業先を指定しました。

```sh
python3 runs/2026-12-12/harness/coordinator_validate.py \
  --workspace runs/2026-12-12/procedural/gpt-6.3-astra \
  --out .work/astra-6.3-independent-check \
  --helper render.py --step render.py \
  --include '01   •   Portrait' --include '02   •   Shoulders' \
  --include '03   •   Rose wool' --include '04   •   Chestnut'
```

1. 共通ファイルとマニフェストの SHA-256 を照合し、入力と課題文のコピーを確認しました。ビルド用の新規ディレクトリにシーン・画像・レポートの過去出力は入れていません。
2. `build.py` がシーンを保存し、別の Blender プロセスで `render.py` が再オープンして5枚をレンダーしました。どちらも終了コード0です。Python 例外検知のため `--python-exit-code 1` を加えました。`Material.use_nodes` と `World.use_nodes` に非推奨警告が出ました。動作確認は 5.1.1 のみです。
3. 公開用コピーで .blend 内のホームディレクトリ文字列1件を相対パスにし、PNG の絶対パスを含む File テキスト項目だけを削除しました。.blend の他の展開後バイトと PNG の IDAT は不変です。ファイル全体のハッシュと画像データのハッシュを区別して記録しました。
4. [inspect_scene.py](../../../scripts/inspect_scene.py) で制作時の .blend と収録用コピーを開き、両者のオブジェクト・形状情報・画像・カメラ・レンダー設定を照合しました。人物だけをコピーからメモリ上で GLB に書き出し、別の空シーンへ再インポートしました。どちらの .blend も保存し直していません。
5. 既存ビューアーの同じモデルや段階を再選択すると、読込済みの GLB に対して新しい load イベントが発生せず、読込表示が残る問題を修正しました。再選択、別モデルとの往復、5枚の画像、ドラッグ回転、ホイールイベントによるズーム、視点リセット、両ダウンロードのバイト一致、GLB 取得失敗時の画像表示、幅390pxの表示を [ブラウザー検査](../viewer-checks.json) に記録しています。
