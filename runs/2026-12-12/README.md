# GPT-6.3 Astra — 2026-12-12

1枚の参照写真から、GPT-6.3 Astra が Blender 5.1.1 で編集可能な上半身モデルを制作しました。
写真由来のテクスチャを使わない初回版のみの実行です。横顔や背面は1枚の写真からの推定です。

| 参照写真 | Blender のポートレート |
| --- | --- |
| [![参照写真](../../benchmarks/cafe-selfie-v1/inputs/reference.png)](../../benchmarks/cafe-selfie-v1/inputs/reference.png) | [![GPT-6.3 Astra の完成カット](procedural/gpt-6.3-astra/renders/beauty.png)](procedural/gpt-6.3-astra/renders/beauty.png) |

| 正面 | 斜め 45° | 横 90° | 背面 180° |
| --- | --- | --- | --- |
| [![正面](procedural/gpt-6.3-astra/renders/front.png)](procedural/gpt-6.3-astra/renders/front.png) | [![斜め](procedural/gpt-6.3-astra/renders/three-quarter.png)](procedural/gpt-6.3-astra/renders/three-quarter.png) | [![横](procedural/gpt-6.3-astra/renders/side.png)](procedural/gpt-6.3-astra/renders/side.png) | [![背面](procedural/gpt-6.3-astra/renders/back.png)](procedural/gpt-6.3-astra/renders/back.png) |

[編集用 .blend](procedural/gpt-6.3-astra/character.blend) · [人物のみの .glb](procedural/gpt-6.3-astra/character.glb) · [ビューアーの起動手順](../../viewer/README.md) · [共通課題文](procedural/gpt-6.3-astra/PROMPT.md)

**閲覧時の注意**　GLB には髪の塊を表すメッシュが入っています。細い毛髪、眉、まつ毛、まぶたの縁など15個の Blender Curves オブジェクトは含まれません。ニットの手続き型の色は GLB で単色に置き換わり、白く見えます。照明や背景を含む制作時の状態は上の画像と .blend で確認できます。

## Astra の提出物と自己説明

- [制作メモ・再現手順・自己評価](procedural/gpt-6.3-astra/README.md) · [シーン報告](procedural/gpt-6.3-astra/scene-report.json)
- [生成コード](procedural/gpt-6.3-astra/build.py) · [再オープンとレンダー](procedural/gpt-6.3-astra/render.py)

Astra は共通入力のランドマークを参照し、独自の形状を組み立てたと説明しています。人物は手先・下半身・リグを含まない上半身モデルです。

## コーディネーターによる独立検証

制作とは別のセッションで、元の提出物を保持して検証しました。外見の採点や順位付けは行っていません。

| 確認事項 | 結果 |
| --- | --- |
| 入力と課題文 | マニフェスト7件が一致。制作先の入力5件と課題文、実際の送信本文も原文と一致 |
| 独立再実行 | 生成コードと共通入力からビルドし、保存シーンを再オープンして5枚を再レンダー。合計84.99秒 |
| PNG | ポートレート 960×1040、4方向 各768×768。全5枚の IDAT が当初の提出画像と一致 |
| 保存シーン | Cycles CPU、3スレッド、32サンプル、デノイズ有効。未解決の画像参照なし |
| 評価後のメッシュ | 人物 286,170 頂点、背景を含むシーン全体 304,858 頂点 |
| 収録用コピー | ローカルパスのメタデータのみ処理。原本とコピーの再オープンに成功し、検査前後で各 SHA-256 は不変 |
| GLB | 人物コレクション 01〜04 のみを書き出し、再インポートに成功。61メッシュ、286,857頂点、7材質、カメラ・ライトなし |

制作スレッドの所要時間は約8分26秒です。Codex のサブスクリプション枠で、入力 2,613,176 トークン（うちキャッシュ 2,558,848）、出力 17,304 トークンを使用しました。従量課金 API は利用していません。

[ハーネス記録](harness/README.md) · [実行条件・使用量](run.json) · [技術検査の詳細](procedural/gpt-6.3-astra/validation.json) · [ビューアーの検証](viewer-checks.json)
