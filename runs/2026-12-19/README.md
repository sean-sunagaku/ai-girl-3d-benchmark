# Gemini Helium ｜ 2026-12-19

[実行条件](run.json) · [制作と検証の手順](harness/README.md) · [Helium の説明](procedural/gemini-helium/README.md) · [技術検査](procedural/gemini-helium/validation.json) · [画素差](pixel-checks.json)

同じ写真と共通ベースを渡した初回版（人物への写真テクスチャ禁止）。写真テクスチャ許可版は対象外。横顔や後頭部、服の背面はモデルによる推定。手指は作らず、袖口を閉じている。

| 参照写真 | Gemini Helium | GPT-6.3 Astra（12月12日） |
|---|---|---|
| ![参照写真](../../benchmarks/cafe-selfie-v1/inputs/reference.png) | ![Helium](procedural/gemini-helium/renders/beauty.png) | ![Astra](../2026-12-12/procedural/gpt-6.3-astra/renders/beauty.png) |

| 正面 | 斜め | 横 | 背面 |
|---|---|---|---|
| ![正面](procedural/gemini-helium/renders/front.png) | ![斜め](procedural/gemini-helium/renders/three-quarter.png) | ![横](procedural/gemini-helium/renders/side.png) | ![背面](procedural/gemini-helium/renders/back.png) |

## コーディネーターの検査

- [ビルド](procedural/gemini-helium/build.py) と [テクスチャ生成](procedural/gemini-helium/generate_textures.py) を共通ファイルと一緒に別フォルダへコピー。Blender 5.1.1 で新規ビルド・保存・再読込・5方向のレンダーに44.06秒。Cycles CPU、3スレッド、32サンプル、デノイズ有効。960×1040が1枚、768×768が4枚。
- テクスチャ9枚と scene-report.json が再生成分とバイト一致。PNG は完全一致せず、8ビットの各色の差は最大1。差のある画素はポートレートで998,400画素中322画素、他4方向で各22〜188画素。差の原因は未特定。
- [編集用シーン](procedural/gemini-helium/character.blend) は画像9点を内包。元データから変えたのはホームとテクスチャのパス情報のみ。制作原本と収録版を再オープンし、どちらも検査前後のハッシュ不変。シーン全体124,546頂点、人物123,262頂点。前回 [Astra](../2026-12-12/README.md) の人物は286,170頂点。Helium は髪にメッシュ、Astra は細い髪などに Curves も使うため、頂点数だけでは表現の細かさを比較できない。
- [閲覧用 GLB](procedural/gemini-helium/character.glb) の再インポートは16メッシュ、141,067頂点、11材質、カメラ・ライトなし。ニットなど一部の材質は簡略化される。色やライティングは元の PNG と Blender シーンを参照。

ブラウザーでは GLB の髪・瞳・服が白っぽく、顔の一部が斑点状に表示された。これは閲覧用ファイルで観察した差で、上記の静止画は保存シーンから直接レンダーしたもの。

[ビューアーの検査](viewer-checks.json)では5方向の切り替え、回転・ズーム、エラー時の静止画、幅390pxでの表示、ダウンロードした2点のバイト一致を確認した。
