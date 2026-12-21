# Additional 3D result viewer

This static HTML page displays the additional runs, including Claude Opus 5.6, Gemini Helium and GPT-6.3 Astra.
It reads `results.json`, lets visitors switch between the models, shows the
shared original reference and each model's raw Blender renders, and loads the
selected model's exported GLB for orbit/zoom inspection. It never calls an AI API.

All listed models have a completed procedural first stage. Fable 5.2 also has a
completed photo-textured second stage, so both stage selectors are enabled for it.
The other models have a disabled second-stage selector with the reason for each run.
The Claude Opus 5.6 GLB omits the native curves for hair, bangs, eyebrows,
eyelashes and sweater fuzz. The five renders and the editable scene retain them.

Gemini Helium ran the first stage with agy 1.6.1 on Google AI Ultra (Medium).
Its viewer key is `gemini-helium` and its recorded CLI model ID is `gemini-helium-medium`.
In the Chromium check of the Helium GLB, the hair, eyes and sweater appeared pale
and the face had a speckled surface. See the five PNGs or the Blender scene for
the original material rendering.

GPT-6.3 Astra was entered for the first stage only. Its GLB contains the character meshes,
including the cores of the hair locks. See the saved renders or the Blender scene for
native hair curves, lashes, brows and procedural materials.

From the repository root:

```sh
python3 -m http.server 8765 --bind localhost
```

Open `http://localhost:8765/viewer/`. Serve the repository root, since the page
links to the shared inputs and run artifacts. A direct `file://` open may block
JSON/GLB fetching. JavaScript and WebGL are required for the interactive model;
the saved PNG files and run documentation remain separately accessible. Claude Opus 5.6 is the default.
Use `?model=claude-opus-5-6` for a direct link or substitute any other model key in `results.json`.

`vendor/model-viewer.min.js` is Google's model-viewer 4.1.0, copied from the
official Google Hosted Libraries distribution. Its Apache 2.0 license is in
`vendor/MODEL-VIEWER-LICENSE.txt`. No package installation or CDN connection is
needed to use this page. GLBs are uncompressed so no remote decoder is needed.

The viewer preserves the generated Blender output. A GLB is a web export,
so procedural shaders, fine hair, illumination and material appearance can
differ from the editable `.blend` and its raw renders. Keep both when comparing.
Native hair curves cannot be carried by a mesh-only GLB: Fable 5.2's export shows
its ribbon proxy mesh instead of the rendered strands, and lashes and brows are absent.

## Design baseline

The user's requested HTML result display is the written baseline: original photo,
model and stage selectors, actual rotatable 3D output, five saved views per
completed stage, download/source links, and the factual run record. The layout uses a white/gray
surface, a muted green accent, system typography and a 2-column desktop work area;
mobile stacks the reference above the result. There are no illustrative mockups
or generated replacement portraits. The model's own results supply every preview.
