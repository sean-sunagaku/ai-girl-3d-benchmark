"""Measure all evaluated character vertices and native hair control points in the saved cameras."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

collections = sys.argv[sys.argv.index('--') + 1:]
graph = bpy.context.evaluated_depsgraph_get()
objects = {o for name in collections for o in bpy.data.collections[name].all_objects if not o.hide_render}
points = []
curves = {}
for obj in sorted(objects, key=lambda o: o.name):
    ob = obj.evaluated_get(graph)
    if ob.type == 'CURVES':
        data = ob.data
        coords = np.empty((len(data.points), 3), np.float32)
        data.position_data.foreach_get('vector', coords.ravel())
        curves[ob.name] = dict(curves=len(data.curves), points=len(coords))
    elif ob.type == 'MESH':
        mesh = ob.to_mesh()
        coords = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get('co', coords.ravel())
        ob.to_mesh_clear()
    else:
        continue
    transform = np.asarray(ob.matrix_world)
    points.append(coords @ transform[:3, :3].T + transform[:3, 3])
xyz = np.concatenate(points)
del points
views = []
for name in ['front', 'three-quarter', 'side', 'back']:
    cam = bpy.data.objects['CAM_' + name]
    matrix = np.asarray(cam.calc_matrix_camera(graph, x=768, y=768) @ cam.matrix_world.inverted())
    clip = xyz @ matrix[:, :3].T + matrix[:, 3]
    assert np.all(clip[:, 3] > 0)
    uv = (clip[:, :2] / clip[:, 3:] + 1) / 2
    views.append(dict(camera=cam.name, normalized_min=uv.min(axis=0).tolist(),
                      normalized_max=uv.max(axis=0).tolist(),
                      in_frame=bool(uv.min() >= 0 and uv.max() <= 1),
                      outside_points=int(((uv < 0) | (uv > 1)).any(axis=1).sum())))
record = dict(method='All evaluated character mesh vertices and native curve control points. '
                     'Does not measure strand width or interpolated points between controls.',
              points=len(xyz), native_curves=curves, views=views)
Path('frames.json').write_text(json.dumps(record, indent=2) + '\n')
