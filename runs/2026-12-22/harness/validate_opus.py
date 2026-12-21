"""Independently reproduce the Opus run from the repository root. See README.md."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

# Reuse only the coordinator's checks and publication metadata handling.
# Avoid creating any bytecode in the archived run.
sys.dont_write_bytecode = True
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'runs/2026-12-19/harness'))
import coordinator_validate as checks
from publication_metadata import png_info

MODEL = 'claude-opus-5-6'
SCRIPTS = ['build.py', 'body.py', 'cafe.py', 'hair.py', 'head.py', 'mats.py', 'render.py', 'report.py']
COLLECTIONS = ['CHARACTER_Head', 'CHARACTER_Hair', 'CHARACTER_Clothing']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--blender', default='/Applications/Blender.app/Contents/MacOS/Blender')
    args = parser.parse_args()
    ws, work = args.workspace.resolve(), args.out.resolve()
    if not __debug__ or not work.is_relative_to(ROOT / '.work') or work.exists() or work.is_relative_to(ws):
        parser.error('Use an unused .work directory outside the submission with assertions enabled')
    work.mkdir(parents=True)
    public = work / 'collected'

    def run(key, directory, *options):
        print('Starting', key, flush=True)
        start = time.monotonic()
        with (work / (key + '.log')).open('xb') as log:
            proc = subprocess.run([args.blender, '--background', *options], cwd=directory,
                                  stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'See {key}.log, exit status {proc.returncode}')
        return dict(step=key, exit_code=0, seconds=round(time.monotonic() - start, 2))

    manifest, inputs, shared = checks.inputs(ws)
    original = ws / 'character.blend'
    before = checks.digest(original)
    blend, renders = checks.collect(ws, public, shared, SCRIPTS)
    report = dict(stage='procedural', entrant=MODEL, checked_on_jst=datetime.datetime.now(checks.JST).isoformat(),
                  appearance_scoring=False, manifest_checks=manifest, workspace_input_checks=inputs,
                  workspace_bytes=sum(p.stat().st_size for p in ws.rglob('*') if p.is_file()),
                  collected=dict(character_blend=blend), original_renders=renders)
    rebuild = checks.rebuild(public, work / 'rebuild', shared + SCRIPTS, run, renders, ['render.py', 'report.py'])
    assert rebuild['all_five_expected_dimensions']
    rebuild['scene_report_byte_identical'] = (
        checks.digest(public / 'scene-report.json') == checks.digest(work / 'rebuild/scene-report.json'))
    report['independent_rebuild'] = rebuild
    checks.write(work / 'rebuild.json', rebuild)
    report['inspect_scene'], scene = checks.inspect(public, work, run, COLLECTIONS, original)
    report['scene'] = scene
    assert checks.digest(original) == before
    selected = scene['glb_export']['selected_objects']
    omitted = scene['native_curves_not_exported']['objects']
    character = [o for o in scene['objects'] if set(COLLECTIONS).intersection(o['collections'])
                 and not o['hidden_render'] and o['type'] in ('MESH', 'CURVE', 'CURVES')]
    assert set(selected + omitted) == {o['name'] for o in character}
    report['character_evaluated_mesh_vertices'] = sum(o.get('evaluated_vertices', 0) for o in character)
    run('frames', work, '--factory-startup', '--threads', '3', str(public / 'character.blend'),
        '--python-exit-code', '1', '--python', str(Path(__file__).resolve().with_name('check_frames.py')),
        '--', *COLLECTIONS)
    report['diagnostic_frame_check'] = json.loads((work / 'frames.json').read_text())
    report['glb'] = checks.import_glb(public, work, run)
    assert checks.digest(public / 'character.blend') == scene['source_sha256_before']
    for name in renders:
        assert png_info(public / 'renders' / name)['sha256'] == renders[name]['sha256']
    report['collected']['files'] = sorted(str(p.relative_to(public)) for p in public.rglob('*') if p.is_file())
    checks.write(public / 'validation.json', report)
    print('Inspection finished', report['glb']['reimport'], flush=True)


if __name__ == '__main__':
    main()
