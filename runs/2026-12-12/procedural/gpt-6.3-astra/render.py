import bpy as b, math, json, os
from mathutils import Vector as V
s=b.context.scene;cam=s.camera
quick=bool(os.getenv('PROOF'))
dg=b.context.evaluated_depsgraph_get()
verts=ev=faces=points=strands=allmesh=0
lo=[100]*3;hi=[-100]*3
for o in s.objects:
 if o.type not in ('MESH','CURVES'):continue
 e=o.evaluated_get(dg)
 if o.type=='MESH':allmesh+=len(e.data.vertices)
 if o.users_collection[0].name.startswith('06'):continue
 if o.type=='MESH':
  verts+=len(o.data.vertices);ev+=len(e.data.vertices);faces+=len(e.data.polygons)
  coords=(v.co for v in e.data.vertices)
 else:
  points+=len(e.data.points);strands+=len(e.data.curves)
  coords=(v.vector for v in e.data.position_data)
 for v in coords:
  q=e.matrix_world@v
  for j,c in enumerate(q):
   lo[j]=min(lo[j],c);hi[j]=max(hi[j],c)
files=[]
report=dict(blender=b.app.version_string,engine=s.render.engine,device=s.cycles.device,samples=s.cycles.samples,threads=s.render.threads,denoising=s.cycles.use_denoising,character_bounds_m=dict(min=lo,max=hi,method='Evaluated mesh vertices and strand centers'),character_mesh_vertices=verts,character_evaluated_mesh_vertices=ev,character_evaluated_polygons=faces,scene_evaluated_mesh_vertices=allmesh,hair_points=points,hair_strands=strands,important_objects=[o.name for o in s.objects if o.name.startswith(('Lumi','Selfie','Corneal','Globe','Filament','Neck','Pullover','Sleeve •','Folded','Feather','Parting'))],generated_textures=['Point colors for skin and iris detail, point roughness for lips','Object noise bump for skin','UV procedural stitch with noise, dye ramp and bump for wool','No image maps'],renders=files,limitations=['Single view interpretation. Depth, anatomy, back and garment cut inferred.','Stylized smooth skin and lids, simplified ears and shaded corneal domes.','Overlapping locks and pullover sections, possible strand intersections.','Cropped bust, closed sleeve ends without hands, no lower body, no rig.','Simplified cafe props.'])
print(report,flush=True)
if quick:s.cycles.samples=4;s.render.resolution_percentage=50
os.makedirs('renders',exist_ok=True)
def render(n):
 path=('check-' if quick else 'renders/')+n+'.png'
 s.render.filepath=os.path.abspath(path);b.ops.render.render(write_still=True);files.append(path)
if not quick:render('beauty')
b.data.collections['06   •   Morning cafe'].hide_render=True
cam.data.dof.use_dof=False;cam.data.type='ORTHO'
s.render.resolution_x=s.render.resolution_y=768
s.world.use_nodes=True;nt=s.world.node_tree
bg=nt.nodes.get('Background');bg.inputs[0].default_value=(.57,.62,.74,1)
mix=nt.nodes.new('ShaderNodeMixShader');gray=nt.nodes.new('ShaderNodeBackground');gray.inputs[0].default_value=(.242,.267,.296,1)
link=nt.links.new;link(nt.nodes.new('ShaderNodeLightPath').outputs[0],mix.inputs[0]);link(bg.outputs[0],mix.inputs[1]);link(gray.outputs[0],mix.inputs[2]);link(mix.outputs[0],nt.nodes.get('World Output').inputs[0])
center=(V(lo)+V(hi))/2
for n,a in [('front',0),('three-quarter',45),('side',90),('back',180)]:
 t=math.radians(a);cam.location=center+V((math.sin(t),-math.cos(t),0))*2;cam.rotation_euler=(center-cam.location).to_track_quat('-Z','Y').to_euler()
 cam.data.ortho_scale=.766 if a==45 else .672
 render(n)
if not quick:
 with open('scene-report.json','w') as f:json.dump(report,f,indent=2,ensure_ascii=False)
