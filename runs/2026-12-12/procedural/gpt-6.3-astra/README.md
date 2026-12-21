# Morning window

Open `character.blend` in Blender 5.1.1 and render the active **Selfie** camera with F12. The saved scene contains the café, area lights and editable character in meters. Collections 01–04 hold the portrait, neck, clothing and hair. Everything is generated in Blender with no external maps.

## Rebuild and reproduce the PNGs

Run from this directory. These commands replace the local scene and renders.

```sh
Blender=/Applications/Blender.app/Contents/MacOS/Blender
"$Blender" --background --factory-startup --threads 3 --python build.py
"$Blender" --background --factory-startup --threads 3 character.blend --python render.py
```

The first process uses a fixed random seed and saves before rendering. The second opens that file, measures its geometry, renders the beauty from the saved camera, then turns off the café collection and switches to orthographic views with a plain camera background. These changes stay in memory. Cycles runs on the CPU with three threads, 32 samples and denoising. All five PNGs come directly from Blender. For a quick test, prefix the first command with `TEST=1` for a half-size beauty preview or the second with `PROOF=1` for half-size diagnostics.

## Reference and construction

I actually saw the decoded photograph in `input/reference.png` before modeling. I used the spacing of the eyes, head tilt, exposed ear, curved fringe, uneven fall of the hair, knit texture and reaching pose as visual guides. The photograph is absent from the scene. I read the supplied environment and license. The optional common upper body and original OBJ are from [MakeHuman hm08](https://raw.githubusercontent.com/makehumancommunity/makehuman/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/3dobjs/base.obj), CC0. I used the supplied scale and anatomical landmark information for orientation and built my own topology. No MakeHuman vertices or faces were imported.

- The head uses a continuous profile-based surface with local displacements for the cheeks, bridge, nostril depressions, philtrum, smile and chin. The lid openings follow the globes. The iris color varies radially on a glossy dome. Separate curves form the brows, lashes and eyelid margins.
- Point attributes control blush, lip color and roughness. The skin material uses subsurface scattering and fine noise bump. Each hair shade has its own editable Curves object. Swept mesh cores provide volume beneath tapered strands and flyaways.
- The body of the pullover, sleeves, cuffs and neckband have separate shaped surfaces. UV math generates the repeating stitch, color and bump. The ribs and larger folds are modeled. The background uses simple shelf, vessel, window and foliage geometry.

## Self-review

The tilted silhouette, soft smile, parted chestnut hair and pink sweater carry the resemblance. The surface is smoother and the eyes more graphic than in the photograph. The cornea and iris are combined, the nostrils have shallow relief, and the ears are simplified. The locks can look grouped, particularly from behind. Some strands and garment sections intersect. The sweater is a posed shell with recessed ends. Hands, internal anatomy and a lower body are omitted. All unseen anatomy, depth, profile, back hair and clothing construction are inferred from one view. This is an unrigged portrait bust. The café is a soft-focus suggestion.
