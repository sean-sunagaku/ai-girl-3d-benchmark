# Claude Opus 5.6 ｜ 2026-12-22

[実行記録](run.json) · [実行条件と再検証手順](harness/README.md) · [モデル自身の説明](procedural/claude-opus-5-6/README.md) · [技術検査](procedural/claude-opus-5-6/validation.json) · [画素の照合](pixel-checks.json)

Claude Code 2.1.354 で、写真由来の人物テクスチャを使わない初回版を制作した。写真テクスチャ許可版は未実施。写真に写らない横顔、背面、手や裾の形はモデルの推定を含む。

| 参照写真 | ポートレート |
| --- | --- |
| ![共通の参照写真](../../benchmarks/cafe-selfie-v1/inputs/reference.png) | ![Claude Opus 5.6 のポートレート](procedural/claude-opus-5-6/renders/beauty.png) |

| 正面 0° | 斜め 45° | 横 90° | 背面 180° |
| --- | --- | --- | --- |
| ![正面](procedural/claude-opus-5-6/renders/front.png) | ![斜め](procedural/claude-opus-5-6/renders/three-quarter.png) | ![横](procedural/claude-opus-5-6/renders/side.png) | ![背面](procedural/claude-opus-5-6/renders/back.png) |

## ファイルの選び方

- [編集用の Blender シーン](procedural/claude-opus-5-6/character.blend) と上の5枚の PNG には、髪・前髪・眉・まつ毛・ニットの毛羽が含まれる。
- [人物のみの GLB](procedural/claude-opus-5-6/character.glb) には、これらの Blender ネイティブの Curves 5件が含まれない。肌・虹彩・ニットは手続き型の色を glTF に移せないため、書き出し時に各材質の基本色を使用した。3件とも線形 RGB が (0.8, 0.8, 0.8) で、元の色や照明とは異なる。
- [制作コード](procedural/claude-opus-5-6/build.py) と [シーン報告書](procedural/claude-opus-5-6/scene-report.json) は参加モデルが作成した。下記はコーディネーターの検査結果。

## コーディネーターの検査

| 項目 | 確認結果 |
| --- | --- |
| 再現 | 共通入力5件と課題文の一致を確認。別ディレクトリで Blender 5.1.1 のビルドに8.19秒、保存シーンの再読込と5方向レンダーに115.94秒、報告書生成に1.28秒。検査処理を含むこの工程は125.45秒。 |
| レンダー | Cycles CPU、3スレッド、32サンプル、デノイズ有効。ポートレート960×1040、他の4枚は各768×768。提出分と再生成分の画素は5枚すべて一致。シーン報告書もバイト一致。 |
| 形状 | 評価後のメッシュはシーン全体305,175頂点、人物296,167頂点。人物のカーブ制御点598,340点を加えた894,507点は診断用4方向ですべて画角内。 |
| 画像 | 768×768 のニット用画像1点を内包。未解決の画像参照はなし。 |
| GLB | 背景・ライト・カメラを除外。再インポートで14メッシュ、300,301頂点、5材質、画像1点、ライト・カメラ各0件。 |
| 原本保全 | 収録用コピーでは Blender のホームパス情報1か所と PNG の絶対パスを含む File メタデータのみを除去。制作原本と収録版をそれぞれ開き、技術検査の項目が一致した。両方のシーンとも検査前後の SHA-256 は不変。 |

[ビューアーの検査記録](viewer-checks.json) · [ローカルでの開き方](../../viewer/README.md)
