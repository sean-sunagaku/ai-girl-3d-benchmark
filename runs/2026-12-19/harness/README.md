# Gemini Helium の実行記録

2026-12-19 JST、Antigravity CLI 1.6.1 で Google AI Ultra の OAuth セッションを使用。指定は `gemini-helium-medium`、追加クレジットは無効。コーディネーターが入出力の準備・検証を担当し、Helium が独立したケースで制作した。

1. リポジトリのルートから `python3 scripts/prepare_case.py .work/gemini-helium-procedural-2026-12-19 --stage procedural` で準備。共通素材5件と [課題文](../../../benchmarks/cafe-selfie-v1/prompts/01-procedural.md) が前回の提供ファイルとバイト単位で一致した。
2. 同ディレクトリを作業先にし、`agy --no-server --model gemini-helium-medium --sandbox --settings '{"useG1Credits":false}' --output-format stream-json -p` で末尾改行込みの本文を引数として渡した。最初の read_file が写真を image/png として表示。最初のターンでは Blender の起動が権限確認で止まった。終了コード0でも未制作だった。
3. 同じ会話で、サンドボックス内だけのコマンド許可から auto モードと Blender の実行許可へ変更。共通復旧文の中断理由と進行位置だけを実態に合わせて[継続](recovery.md)した。模型や表現への追加指示はない。Helium 自身がプレビューの確認と修正を行い、最終5枚も読み込んだ。
4. 最初の起動から終了まで552秒、うち2回のプロセスの経過時間の合計は508.70秒。[実行記録](../run.json) の duration と usage は各時点の会話累計。最終2ターンの total_tokens は入力と出力の合計で、別欄 cache_read_tokens は足していない。前回とはキャッシュの数え方が異なる。

## 独立検証

Blender 5.1.1、Python 3、zstd を使用。リポジトリのルートから未使用の出力先を指定する。

```sh
python3 runs/2026-12-19/harness/coordinator_validate.py \
  --workspace runs/2026-12-19/procedural/gemini-helium \
  --out .work/helium-independent-check --helper generate_textures.py --include Character
```

提出時の検証には制作直後の作業先を指定。前回の検証スクリプトを転用し、参加者IDと収録用コピーのパス処理を今回のシーンに合わせた。build.py は自らシーンを保存し、再度読み込んでレンダーする。GLB は scripts/inspect_scene.py が Character コレクションだけをメモリ上で書き出したもの。Blender 専用の材質や照明を確認するときは PNG と .blend を参照。
