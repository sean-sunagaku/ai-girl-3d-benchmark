# Editable 3D Upper-Body Portrait (Blender 5.1.1)

## Reference Image Access
I **actually opened and visually inspected the decoded photograph** at `input/reference.png` (1205×1306) using the image-reading tool (`read_file`). The portrait shows a softly smiling feminine character with warm brown eyes, long wavy chestnut brown hair, light wispy bangs, a gentle head tilt, fair warm skin, and a dusty rose-pink knitted crew-neck sweater with both arms reaching toward the selfie camera in a bright, softly lit cafe. I have not attempted to identify the person.

## Deliverables
- `build.py` — Reproducible Blender Python script that builds the complete scene, generates & packs procedural textures via `generate_textures.py`, saves `character.blend`, reopens it to verify portability, renders all required views, and writes `scene-report.json`.
- `generate_textures.py` — Pure NumPy + Python stdlib procedural texture generator (`<= 1024×1024`, zero external image downloads).
- `character.blend` — Final editable scene with packed textures, named collections (`Character`, `Cafe_Env`, `Lights_And_Cameras`), cameras, and lighting.
- `renders/beauty.png` — 960×1040 beauty portrait matching the reference composition, gentle head tilt, and bright cafe lighting.
- `renders/front.png`, `renders/three-quarter.png`, `renders/side.png`, `renders/back.png` — 768×768 diagnostic renders at 0°, 45°, 90°, and 180° around the exact same character geometry and materials against a plain warm-neutral background.
- `scene-report.json` — Measured Blender version, engine/device, bounds, mesh vertex counts, generated texture list, rendered files, and limitations.

## How to Build and Open
From this working directory:

```bash
# Full build, save/reopen character.blend, render final views, write scene-report.json
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --threads 3 --python build.py

# Fast preview build (12 samples, half resolution, plus face close-up)
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --threads 3 --python build.py -- --preview

# Inspect interactively in Blender
/Applications/Blender.app/Contents/MacOS/Blender character.blend
```

All generated textures are packed into `character.blend` so the file opens portably without external dependencies.

## Design Choices & Techniques
- **Base Mesh & Sculpted Likeness (`Head_Body`)**: Built directly from the supplied CC0 MakeHuman `hm08` `input/upper-body.obj` mesh (6,093 vertices, 6,044 faces). Applied smooth anatomical Gaussian/smoothstep deformations in symmetric rest space to create a softer, tapered feminine jawline and chin, fuller youthful cheeks, slightly wider almond eye openings with subtle aegyo-sal fullness, a smaller dainty nose, softly shaped lips with a gentle closed-mouth smile, and a slimmer neck. Added Subdivision Surface level 2 for smooth continuous facial skin. Lower torso and bare shoulder/arm vertices concealed inside the chunky sweater were trimmed cleanly so no skin pokes through at any angle.
- **Head Tilt**: Smooth articulated rotation (`17.5°` roll, `3.0°` pitch, `-3.5°` yaw around the neck pivot) blended smoothly through the neck and rigidly across the head, eyes, lashes, brows, and upper hair, with gravity relaxation on the long cascading shoulder hair.
- **Skin Material (`Mat_Skin`)**: Principled BSDF with Random Walk Subsurface Scattering (`Weight 0.34`, warm peach-red radius `(1.0, 0.38, 0.24)`, `Scale 0.0075`), anatomically aligned frontal-UV procedural albedo (fair warm porcelain-peach base, soft cheek blush, nose tip blush, rosy coral-peach lips, subtle eyelid crease and tightline eyeliner, brow undertone, under-chin warmth), spatially varying roughness (glossy lips, satin nose/cheeks, softer matte forehead/neck), and subtle micro-pore bump.
- **Eyes, Lashes & Brows**: Separate `Eye_L/R` spheres with polar-mapped procedural warm chocolate-brown irises (`iris_brown.png`, radial striations, amber collarette, dark pupil and limbal ring), outer `Cornea_L/R` thin Fresnel glossy-transparent shells (with shadows disabled so the pupil and iris remain crystal-clear with crisp window catchlights), small inner `Caruncle_L/R` tear ducts, 3D tapered curved `Eyelashes` (34 upper + 14 lower strands per eye), and 3D `Eyebrows` (48 tapered strands per brow).
- **Hair (`Hair_Cap`, `Hair_Main_Locks`, `Hair_Bangs_Wisps`)**: Built as a snug skull-hugging cap plus multi-layered curved, arched, UV-mapped 3D ribbon locks (42 back/side drapes, 18 cascading front waves over her right shoulder down onto the sweater chest, 12 side locks framing her left ear) and wispy forehead bangs, cheek-cleared face-framing tendrils, and fine silhouette flyaways. Shaded with anisotropic Principled BSDF (`Mat_Hair_Main`, `Mat_Hair_Cap`, `Mat_Hair_Wisps`) with root-to-tip chestnut color gradient and procedural strand bump.
- **Dusty-Pink Knitted Sweater (`Sweater_Torso`, `Sweater_Collar`, `Sweater_Sleeve_L/R`)**: Relaxed chunky torso with gentle vertical drape folds and chest contour, rolled 1×1 ribbed crew-neck collar band, and forward-extending selfie sleeves anchored seamlessly inside the shoulders with soft natural forearm folds and closed rounded cuff caps. Shaded with procedural tileable V-stitch knit and 1×1 rib textures (albedo, bump, roughness) plus fuzzy wool sheen.
- **Lighting & Cafe Suggestion (`Cafe_Env`)**: Cycles CPU (`--threads 3`, 32 samples, OpenImageDenoise, AgX color management). Soft daylight window key light from upper-left, warm front bounce fill, and warm/cool rim lights. A minimal soft-focus cafe collection (window glow panel, wooden chair back, table edge, shelf, potted leafy plant, white flower suggestions) appears behind the character in `renders/beauty.png` with shallow depth of field focused on the eyes; `Cafe_Env` is hidden and a plain warm-neutral world background is used for the four diagnostic renders without changing any character geometry or materials.

## Inferred / Approximated Features & Self-Review
- **Unseen Anatomy & Clothing**: Because only a single frontal photograph was provided, the side profile, rear skull/neck contour, back hair drapes, rear sweater drape, and exact sleeve terminations are inferred approximations.
- **Hair Representation**: Hair uses multi-layered curved ribbon meshes rather than a full Blender Hair Curves particle groom; close inspection shows ribbon silhouettes and simplified root blending near the crown compared to individual real strands.
- **Hands/Cuffs**: Bare hands and fingers are outside the reference frame, so the forward-extending sleeves close smoothly into rounded knit cuffs.
- **Facial Likeness**: The sculpted proportions, head tilt, warm brown eyes, subtle smile, wispy bangs, cascading right-shoulder wave, and dusty-pink chunky knit composition echo the reference mood and structure, though fine individual facial nuances and photoreal skin/hair micro-detail remain procedural approximations relative to the photograph.

## Third-Party Base-Mesh Attribution
- **MakeHuman hm08 base mesh** (`input/upper-body.obj`, cropped from `input/base.obj`) — explicitly released under **CC0** per `input/ASSET-LICENSE.md`.
- Pinned source commit: `a8bc2d54ff0ac92e78ff71431b1023eda42bf482` (`https://raw.githubusercontent.com/makehumancommunity/makehuman/a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/3dobjs/base.obj`).
