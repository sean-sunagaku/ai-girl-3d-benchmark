"""Rebuild and verify this run in a fresh directory, without modifying submissions.

Run from the project root. See the harness README for flags. Requires Blender
5.1.1, Python 3.9+ and the zstd CLI. Never pass a published directory as output.
"""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import struct
import subprocess
import time

from publication_metadata import png_info, public_blend, public_png, sha

ROOT = Path.cwd()
CASE = ROOT / 'benchmarks/cafe-selfie-v1'
INSPECT = ROOT / 'scripts/inspect_scene.py'
VIEWS = {'beauty': (960, 1040), **dict.fromkeys(['front', 'three-quarter', 'side', 'back'], (768, 768))}
ENTRANT = 'gpt-6.3-astra'
JST = datetime.timezone(datetime.timedelta(hours=9))


def digest(path):
    return sha(path.read_bytes())


def write(path, record):
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')


def inputs(workspace):
    manifest = json.loads((CASE / 'manifest.json').read_text())
    checks, shared = [], {}
    for entry in manifest['files']:
        name = entry['path']
        src = CASE / name
        checks.append(dict(path=name, sha256_matches=digest(src) == entry['sha256']))
        if name.startswith('inputs/'):
            shared['input/' + src.name] = src
        elif name == 'prompts/01-procedural.md':
            shared['PROMPT.md'] = src
    matches = [dict(path=name, matches=digest(workspace / name) == digest(src))
               for name, src in shared.items()]
    assert len(shared) == 6 and all(c['sha256_matches'] for c in checks)
    assert all(m['matches'] for m in matches)
    return checks, matches, list(shared)


def collect(ws, dest, shared, scripts):
    dest.mkdir()
    (dest / 'renders').mkdir()
    (dest / 'input').mkdir()
    for name in shared + scripts + ['README.md', 'scene-report.json']:
        assert Path(name).name == name or name in shared
        assert (ws / name).resolve().is_relative_to(ws)
        shutil.copyfile(ws / name, dest / name)
        assert digest(ws / name) == digest(dest / name)
    json.loads((dest / 'scene-report.json').read_text())
    blend = public_blend(ws / 'character.blend', dest / 'character.blend')
    originals = {}
    for key, size in VIEWS.items():
        name = 'renders/' + key + '.png'
        metadata = public_png(ws / name, dest / name)
        info = png_info(dest / name)
        info.update(expected=list(size), dimensions_ok=(info['width'], info['height']) == size,
                    original_sha256=digest(ws / name), removed_text_chunks=metadata,
                    idat_unchanged=info['idat_sha256'] == png_info(ws / name)['idat_sha256'])
        assert info['dimensions_ok'] and info['idat_unchanged']
        originals[key + '.png'] = info
    return blend, originals


def rebuild(public, rr, sources, run, originals, steps):
    rr.mkdir()
    (rr / 'input').mkdir()
    for name in sources:
        shutil.copyfile(public / name, rr / name)
    start = time.monotonic()
    logs = [run('build', rr, '--factory-startup', '--threads', '3', '--python-exit-code', '1',
                '--python', 'build.py')]
    assert (rr / 'character.blend').is_file()
    for step in steps:
        assert step in sources and step.endswith('.py')
        logs.append(run(step, rr, '--factory-startup', '--threads', '3', 'character.blend',
                        '--python-exit-code', '1',
                        '--python', step))
    views = {}
    for key, size in VIEWS.items():
        name = key + '.png'
        original = originals[name]
        data = png_info(rr / 'renders' / name)
        data.update(dimensions_ok=(data['width'], data['height']) == size,
                    byte_identical_to_original=data['sha256'] == original['original_sha256'],
                    idat_identical_to_original=data['idat_sha256'] == original['idat_sha256'],
                    filtered_scanlines_identical=data['filtered_scanlines_sha256'] == original['filtered_scanlines_sha256'])
        views[name] = data
    return dict(steps=logs, exit_code=0, seconds=round(time.monotonic()-start, 2),
                produced_character_blend=True, produced_scene_report=(rr / 'scene-report.json').is_file(),
                renders=views, all_five_expected_dimensions=all(v['dimensions_ok'] for v in views.values()))


def inspect(public, work, run, include, original):
    blend = public / 'character.blend'
    glb = public / 'character.glb'
    original_hash = digest(original)
    public_hash = digest(blend)
    # Compare the technical properties of the unchanged source against the export copy.
    extra = ['--glb', str(glb)]
    for chosen in include:
        extra.extend(['--include', chosen])
    records = []
    for key, scene, args in [('source', original, []), ('export', blend, extra)]:
        report_path = work / (key + '.json')
        run(key, work, '--factory-startup', '--threads', '3', str(scene), '--python-exit-code', '1',
            '--python', str(INSPECT), '--', '--output', str(report_path), *args)
        report = json.loads(report_path.read_text())
        assert report['reopened_successfully'] and report['source_unchanged']
        assert report['source_sha256_before'] == digest(scene)
        records.append(report)
    assert digest(original) == original_hash and digest(blend) == public_hash
    baseline, exported = records
    compared = [k for k in baseline if not k.startswith('source_sha256')]
    assert all(baseline[k] == exported[k] for k in compared)
    assert exported['glb_export']['sha256'] == digest(glb)
    assert all(exported['limits'].values())
    check = dict(script='scripts/inspect_scene.py', exit_code=0, include=include,
                 original_reopened=True, original_sha256_after=digest(original),
                 published_sha256_after=digest(blend), matching_properties=compared)
    return check, exported


def import_glb(public, work, run):
    glb = public / 'character.glb'
    header = struct.unpack('<4sII', glb.read_bytes()[:12])
    assert header == (b'glTF', 2, glb.stat().st_size)
    code = """import bpy, json, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
assert 'FINISHED' in bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
meshes = [o for o in bpy.data.objects if o.type == 'MESH']
record = dict(meshes=len(meshes), vertices=sum(len(o.data.vertices) for o in meshes),
              materials=len(bpy.data.materials), images=sum(i.size[0]>0 for i in bpy.data.images),
              lights=len(bpy.data.lights), cameras=len(bpy.data.cameras))
with open('glb-import.json', 'w') as f:
    json.dump(record, f)
"""
    run('glb-import', work, '--factory-startup', '--threads', '3', '--python-exit-code', '1',
        '--python-expr', code, '--', str(glb))
    imported = json.loads((work / 'glb-import.json').read_text())
    assert imported['meshes'] and imported['vertices'] and not imported['lights'] and not imported['cameras']
    return dict(path=glb.name, bytes=glb.stat().st_size, sha256=digest(glb), container_magic_ok=True,
                container_version=header[1], reimport=imported, reimport_succeeded=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--include', action='append', required=True)
    parser.add_argument('--helper', action='append', default=[])
    parser.add_argument('--step', action='append', default=[])
    parser.add_argument('--blender', default='/Applications/Blender.app/Contents/MacOS/Blender')
    args = parser.parse_args()
    ws, work = args.workspace.resolve(), args.out.resolve()
    if not __debug__:
        parser.error('Run without Python optimization to enable assertions')
    if not work.is_relative_to(ROOT / '.work') or work.exists() or work.is_relative_to(ws):
        parser.error('Use a fresh directory under .work, outside the submission')
    work.mkdir(parents=True)
    public = work / 'collected'

    def run(key, directory, *args_blender):
        print('Starting', key, flush=True)
        start = time.monotonic()
        with (work / (key+'.log')).open('xb') as log:
            proc = subprocess.run([args.blender, '--background', *args_blender], cwd=directory,
                                  stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError('See ' + key + '.log, exit status ' + str(proc.returncode))
        return dict(step=key, exit_code=proc.returncode, seconds=round(time.monotonic()-start, 2))

    checks, matches, shared = inputs(ws)
    scripts = ['build.py'] + args.helper
    original = ws / 'character.blend'
    source_hash = digest(original)
    blend, renders = collect(ws, public, shared, scripts)
    report = dict(stage='procedural', entrant=ENTRANT, checked_on_jst=datetime.datetime.now(JST).isoformat(),
                  appearance_scoring=False, manifest_checks=checks, workspace_input_checks=matches,
                  workspace_bytes=sum(p.stat().st_size for p in ws.rglob('*') if p.is_file()),
                  collected=dict(character_blend=blend), original_renders=renders)
    report['independent_rebuild'] = rebuild(public, work/'rebuild', shared+scripts, run, renders, args.step)
    write(work / 'rebuild.json', report['independent_rebuild'])
    report['inspect_scene'], report['scene'] = inspect(public, work, run, args.include, original)
    assert source_hash == digest(original)
    assert report['independent_rebuild']['all_five_expected_dimensions']
    report['glb'] = import_glb(public, work, run)
    report['collected']['files'] = sorted(str(p.relative_to(public)) for p in public.rglob('*') if p.is_file())
    write(public / 'validation.json', report)
    print('Inspection finished', report['glb']['reimport'], flush=True)


if __name__ == '__main__':
    main()
