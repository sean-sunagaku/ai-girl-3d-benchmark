import bpy as b, math, random, os, json
from math import *
from mathutils import Vector as V, Matrix
from random import uniform as U
random.seed(81)
b.ops.wm.read_factory_settings(use_empty=True)
S=b.context.scene
S.render.engine='CYCLES'; S.cycles.device='CPU'; S.cycles.samples=32; S.cycles.use_denoising=True
S.cycles.max_bounces=5; S.cycles.diffuse_bounces=2; S.cycles.glossy_bounces=3
S.render.threads_mode='FIXED'; S.render.threads=3; S.render.resolution_percentage=100
S.render.resolution_x=960; S.render.resolution_y=1040
S.view_settings.look='AgX - Medium High Contrast'
S.world=b.data.worlds.new('Daylight');S.world.color=(.57,.62,.74)
def group(n):
 global C
 C=b.data.collections.new(n); S.collection.children.link(C)
def obj(n,d):
 o=b.data.objects.new(n,d); C.objects.link(o);return o
def mat(n,c,r=.5,sss=0,noise=0):
 m=b.data.materials.new(n);m.use_nodes=True
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*c,1);p.inputs['Roughness'].default_value=r
 if sss:
  p.inputs['Subsurface Weight'].default_value=sss;p.inputs['Subsurface Scale'].default_value=.0022
 if noise:
  N=m.node_tree.nodes;L=m.node_tree.links.new
  a=N.new('ShaderNodeTexNoise');a.inputs['Scale'].default_value=noise;L(N.new('ShaderNodeTexCoord').outputs['Object'],a.inputs[0])
  k=N.new('ShaderNodeBump'); k.inputs['Strength'].default_value=.24;k.inputs['Distance'].default_value=.00009;L(a.outputs[0],k.inputs['Height']);L(k.outputs[0],p.inputs['Normal'])
 return m
def paint(m):
 a=m.node_tree.nodes.new('ShaderNodeAttribute');a.attribute_name='Tint';m.node_tree.links.new(a.outputs[0],m.node_tree.nodes.get('Principled BSDF').inputs[0]);return m
def mesh(n,v,f,m,col=None):
 d=b.data.meshes.new(n);d.from_pydata([V(q)*.001 for q in v],[],f);d.update();o=obj(n,d);d.materials.append(m)
 d.polygons.foreach_set('use_smooth',[True]*len(f))
 if col:
  a=d.color_attributes.new(name='Tint',type='FLOAT_COLOR',domain='POINT');a.data.foreach_set('color',[k for c in col for k in (*c,1)])
 return o
def grid(n,rows,m,cols=None,loop=True,rev=False,cap=False):
 w=len(rows[0]);l=len(rows);f=[]
 for j in range(l-1):
  for i in range(w-int(not loop)):
   a=j*w+i;z=j*w+(i+1)%w;f.append((a,z,z+w,a+w))
 if cap:f.extend([tuple(reversed(range(w))),tuple(range((l-1)*w,l*w))])
 return mesh(n,[x for r in rows for x in r], [p[::-1] for p in f] if rev else f,m,cols)
def strands(n,lines,m):
 d=b.data.hair_curves.new(n);o=obj(n,d);d.materials.append(m);d.add_curves([len(l) for l in lines])
 d.position_data.foreach_set('vector',[k*.001 for l in lines for q,r in l for k in q])
 d.attributes.new('radius','FLOAT','POINT').data.foreach_set('value',[r*.001 for l in lines for q,r in l])
 return o
def seq(n):return [i/n for i in range(n+1)]
def clip(x):return min(1,max(0,x))
def sm(x):x=clip(x);return x*x*(3-2*x)
def mix(a,b,t):return tuple(x+(y-x)*t for x,y in zip(a,b))
def G(x):return exp(-x*x)
def spline(P,t):
 t=clip(t)*(len(P)-1);i=min(int(t),len(P)-2);t-=i
 a,b1,c,d=[V(P[max(0,min(len(P)-1,j))]) for j in range(i-1,i+3)]
 return b1+.5*t*(c-a+t*(2*a-5*b1+4*c-d+t*(3*(b1-c)+d-a)))
def profile(P,z):
 for i in range(len(P)-1):
  x,*a=P[i];y,*bb=P[i+1]
  if z<=y:
   t=clip((z-x)/(y-x));w,*k=P[max(i-1,0)];v,*h=P[min(i+2,len(P)-1)]
   return [l+(r-l)*sm(t)+(y-x)*t*(1-t)*((r-p)/(y-w)*(1-t)-(q-l)/(v-x)*t) for l,r,p,q in zip(a,bb,k,h)]
 return P[-1][1:]
R=Matrix.Rotation(radians(-25),3,'Y')@Matrix.Rotation(radians(-4),3,'X')@Matrix.Rotation(radians(4),3,'Z')
def H(x,d,z):return R@V((x,-d,z))+V((-45,-57,1530))
def ball(n,fn,m,N=48):
 return grid(n,[[fn(cos(a)*cos(t),sin(a)*cos(t),sin(t)) for a in [2*pi*i/N for i in range(N)]] for t in [(u-.5)*pi for u in seq(N//2)]],m)
group('01   •   Portrait')
base=(.754,.397,.289);skin=mat('Peach • dermis',base,.46,.19,1550);face=paint(mat('Complexion • capillaries',base,.44,.23,1800))
brown=mat('Espresso • lashes',(.036,.012,.009));brow=mat('Umber • brows',(.124,.061,.042));crease=mat('Rose shadow',(.36,.116,.083));pink=mat('Waterline',(.57,.176,.139),.31,.12)
prof=[(-99,.3,61,60),(-96,15,76,35),(-89,26,86,9),(-78,38,89,-16),(-63,51,91,-38),(-45,63,91,-66),(-21,70,91,-87),(1,72,89,-96),(23,73,91,-98),(52,72,84,-92),(75,64,69,-80),(94,47,47,-58),(105,25,22,-34),(109,.4,-6,-7)]
def socket(x):
 u=(x-30)/15.6;h=max(0,1-u*u)**.69
 return 1.6*u+5.8*h*(1+.09*u),1.6*u-4.3*h*(1-.26*u)
def surface(X,z,up=True):
 x=abs(X);w,f,k=profile(prof,z);co=sqrt(max(0,1-(x/w)**2));d=f-(f-k)*.5*(1-co)*(1-.32*co)
 def g(a,b,h,v):return G((x-a)/h)*G((z-b)/v)
 d+=5*g(39,-21,22,18)+3*g(25,15,24,8)-5*g(31,1,23,12)+3*g(0,-60,28,15)+2*g(0,-85,18,9)-2*g(0,-75,15,4)
 d+=12*g(0,-19,8.4,24)+4*g(0,1,12,17)+14*g(0,-35,10,10)+8*g(11,-37,5,6)+3*g(0,-42,3,4)-3*g(10,-42,4,1.7)-1.4*g(16,-38,1.8,5)
 d+=.9*g(4,-49,2.5,6)-.6*g(0,-49,2,6)
 c=mix(base,(.94,.285,.24),.44*g(43,-22,22,15)+.37*g(0,-36,16,9)+.16*g(31,-6,20,6))
 c=mix(c,(.32,.099,.068),.38*g(31,6,21,7)+.24*g(31,-6,21,5)+.38*g(15,-40,2,4))
 c=mix(c,(.53,.205,.16),.3*g(11,-17,5,15)+.24*g(0,-44,16,3)+.21*g(28,-10,23,6))
 c=mix(c,(.088,.013,.009),.99*g(10,-42+.23*(x-10),4.3,1.55))
 u=x/27;line=-60+5.9*u*u+.7*G((x-6)/4)+.55*sin(X/16);y=z-line
 a=clip(1-u*u);height=(6.1+1.7*G((x-6)/4))*a if y>0 else 9.2*a
 q=abs(y)/(height+.3)
 d+=a*(5.4*G((q-.4)/.65)+1.6*G(q/1.4)-2.4*G(y/.85))-2.5*g(26,-55,4,4)
 c=mix(c,(.716,.094,.123) if y<0 else (.525,.081,.091),.87*sm((1.29-q)/.59)*sm(a*5))
 c=mix(c,(.16,.019,.015),.96*G(y/.91)*sm((28-x)/3)+.38*g(26,-55,3,2))
 if 6<x<55 and abs(z)<25:
  top,bot=socket(x);edge=top if up else bot
  dist=abs(z-edge);u=(x-30)/15.6
  t=sm((1.44-abs(u))/.47)*sm((16-dist)/11)
  sphere=72+sqrt(max(1,18.4**2-(x-30)**2-z*z))
  e=72+sqrt(max(1,18.4**2-(x-30)**2-edge*edge))
  lid=max(sphere,e-.14*dist)+1.11*G((dist-1.6)/1.73)-.7*G((dist-4)/.8)
  d=d*(1-t)+lid*t
  c=mix(c,(.29,.078,.052),t*(.46*G((dist-3.8)/.72)+.6*G(dist/.95)) if up else t*.3*G(dist/1.1))
 return d,c
rows=[];colors=[];gloss=[]
angles=[(i-120)*pi/240 for i in range(241)]+[pi/2+pi*i/80 for i in range(1,80)]
for j in range(-175,136):
 z=profile([(-175,-99),(-158,-90),(-135,-70),(-85,-48),(-58,-34),(-27,-12),(0,0),(30,14),(70,44),(110,94),(135,109)],j)[0]
 row=[]
 for a in angles:
  w,f,k=profile(prof,z);x=w*sin(a);zz=z
  if cos(a)>0:
   top,bot=socket(abs(x));zz+=sm(1-abs(z)/22)*sm((abs(x)-6)/8)*sm((54-abs(x))/8)*(top if j>=0 else bot)
   w=profile(prof,zz)[0];x=w*sin(a);d,c=surface(x,zz,j>=0)
  else:d=(f+k+(f-k)*cos(a))/2;c=base
  row.append(H(x,d,zz));colors.append(c)
  gloss.append(.47-(.225*G((zz+62-5*(x/26)**2)/8)*sm((27-abs(x))/7)+.14*G((zz+35)/9)*G(x/12)+.053*G((abs(x)-40)/19)*G((zz+21)/14))*(cos(a)>0))
 rows.append(row)
o=grid('Lumi • continuous facial sculpt',rows,face,colors)
# remove aperture faces and let lids follow orbital curvature
import bmesh
o.data.attributes.new('Roughness','FLOAT','POINT').data.foreach_set('value',gloss)
rough=face.node_tree.nodes.new('ShaderNodeAttribute');rough.attribute_name='Roughness'
face.node_tree.links.new(rough.outputs['Fac'],face.node_tree.nodes.get('Principled BSDF').inputs['Roughness'])
bm=bmesh.new();bm.from_mesh(o.data);bm.faces.ensure_lookup_table()
bmesh.ops.delete(bm,geom=[bm.faces[174*320+i] for i in range(240) if 14.4<abs(72*sin(angles[i]+pi/480))<45.6],context='FACES');bm.to_mesh(o.data);bm.free()
white=paint(mat('Sclera • ivory',(.62,.507,.475),.27,.09))
iris=paint(mat('Iris • radial honey',base,.14));iris.node_tree.nodes.get('Principled BSDF').inputs['Coat Weight'].default_value=.14
for m in [iris,white]:
 m.node_tree.nodes.get('Principled BSDF').inputs['Specular IOR Level'].default_value=.135
for s in (-1,1):
 rows=[];cols=[]
 for t in seq(64):
  row=[]
  for i in range(128):
   a=pi*i/64;x=18*sin(pi*t)*cos(a);z=18*sin(pi*t)*sin(a)
   row.append(H(30*s+x,72+18*cos(pi*t),z))
   top,bot=socket(30+s*x)
   c=mix((.58,.5,.46),(.238,.111,.094),.88*sm((abs(x)-7)/9))
   cols.append(mix(c,(.144,.067,.054),.65*G((z-top)/2.8)+.36*G((z-bot)/1.25)))
  rows.append(row)
 grid('Globe • shaded limbus',rows,white,cols,rev=True)
 rows=[];cols=[]
 for t in seq(32):
  r=.01+7.18*t;row=[]
  for i in range(128):
   a=i*pi/64;x=r*cos(a)-s*.55;z=r*sin(a)+1.12
   row.append(H(30*s+x,72+sqrt(324-x*x-z*z)+.09+.6*(1-t*t),z))
   h=(.81+.23*sin(57*a+3*t)+.12*sin(83*a-2*t)+U(-.083,.083))*(1-.47*sin(a))
   c=(.116*h,.042*h,.018*h);c=mix(c,(.012,.004,.003),sm((t-.79)/.18));c=mix(c,(.004,.001,.002),sm((.55-t)/.07));cols.append(c)
  rows.append(row)
 grid('Corneal dome • amber',rows,iris,cols,rev=True)
 for up in (True,False):
  def lid(u):
   x=14.4+31.2*u;z=socket(x)[int(not up)];return x,surface(x,z,up)[0]+.16,z
  strands('Lid margin',[[ (H(s*x,d,z),(.67 if up else .43)*sin(pi*u)**.45+.09) for u in seq(60) for x,d,z in [lid(u)]]],brown if up else pink)
  lines=[]
  for i in range(116 if up else 55):
   u=U(.04,.995);x,d,z=lid(u);l=U(4,8)*(.42+.7*u)*(1 if up else .52)
   lines.append([(H(s*(x+t*l*(u-.17+U(-.04,.04))),d+l*sin(t*1.8)*.8,z+l*(t*t*.91-.08*t)*(1 if up else -1)),(.143 if up else .083)*(1-t**1.5)) for t in seq(6)])
  strands('Silk lashes',lines,brown)
 lines=[]
 for i in range(295):
  u=U(0,.94);h=U(-1,1);l=U(.1,.23);line=[]
  for t in seq(6):
   q=u+t*l*(1-u*.45);x=13+39*q;z=15+6.8*sin(q*pi*.88)-3*q+h*2.85*(1-q**3)+(t-.5)*(4-6*u)+U(-.08,.08)
   line.append((H(s*x,surface(x,z)[0]+.31+U(0,.21),z),U(.053,.105)*(1-.86*t)))
  lines.append(line)
 strands('Feather brows',lines,brow)
 rows=[];cols=[]
 for t in seq(30):
  row=[]
  for i in range(64):
   a=i*pi/32;u=t*cos(a);v=t*sin(a);x=76+13*u+3*v;z=-11+27*v
   d=17-4*u+6*G((t-.84)/.14)+4*G((t-.5)/.14)*sm(v+.6)-4*G(t/.45)
   row.append(H(s*x,d,z));cols.append(mix((.62,.23,.153),base,clip(t+.15*sin(a))))
  rows.append(row)
 ear=grid('Pinna • helix',rows,face,cols,rev=s==1);ear.modifiers.new('Auricle thickness','SOLIDIFY').thickness=.005
group('02   •   Shoulders')
rows=[]
for t in seq(50):
 z,x,y,w,d=profile([(0,1320,0,0,78,68),(.31,1385,-3,-4,51,48),(.6,1440,-12,-9,42,44),(1,1530,-47,-34,46,46)],t)
 rows.append([(x+w*sin(a),y-d*cos(a)-2*G((abs(a)-.6-t*.66)/.17),z) for a in [i*pi/60 for i in range(-60,60)]])
grid('Neck',rows,skin)
def aim(o,p,q):
 o.location=V(p)*.001;o.rotation_euler=(V(q)-V(p)).to_track_quat('-Z','Y').to_euler()
def stage():
 group('05   •   Studio')
 cam=obj('Selfie',b.data.cameras.new('Portrait'));S.camera=cam;cam.data.lens=51
 aim(cam,(-24,-810,1590),(-43,-65,1393));cam.data.dof.focus_distance=.676;cam.data.dof.aperture_fstop=4.7;cam.data.dof.use_dof=True
 for n,p,e,size,c in [('Glimmer',(-154,-610,1830),1.85,.061,(1,1,1)),('Window',(-740,-490,1960),35,.83,(1,.91,.86)),('Bounce',(480,-640,1560),14,.66,(1,.84,.75)),('Skylight',(-400,390,1900),40,.54,(.76,.86,1)),('Edge',(640,340,1740),24,.47,(1,.76,.56))]:
  d=b.data.lights.new(n,'AREA');d.energy=e*.75;d.shape='DISK';d.size=size;d.color=c;aim(obj(n,d),p,(-30,-60,1480))
def save():
 stage()
 b.context.preferences.filepaths.save_version=0
 b.ops.object.select_all(action='DESELECT')
 b.context.view_layer.objects.active=S.camera
 for area in b.context.screen.areas:
  if area.type=='VIEW_3D':
   area.spaces.active.region_3d.view_perspective='CAMERA'
   area.spaces.active.overlay.show_overlays=False
 b.ops.file.pack_all()
 b.ops.wm.save_as_mainfile(filepath=os.path.abspath('character.blend'))
 if os.getenv('TEST'):
  S.cycles.samples=5;S.render.resolution_percentage=50;S.render.filepath=os.path.abspath('preview.png');b.ops.render.render(write_still=True)
group('03   •   Rose wool')
wool=mat('Rosewater • stockinette',(.65,.23,.215),.78)
N=wool.node_tree.nodes;L=wool.node_tree.links.new;p=N.get('Principled BSDF');p.inputs['Sheen Weight'].default_value=.27
def op(mode,*args):
 a=N.new('ShaderNodeMath');a.operation=mode
 for i,q in enumerate(args):
  if isinstance(q,(float,int)):a.inputs[i].default_value=q
  else:L(q,a.inputs[i])
 return a.outputs[0]
a=N.new('ShaderNodeSeparateXYZ');L(N.new('ShaderNodeTexCoord').outputs['UV'],a.inputs[0])
x,y=a.outputs[:2]
v=op('ABSOLUTE',op('SUBTRACT',op('FRACT',x),.5))
A=op('COSINE',op('MULTIPLY',12.566,v))
B=op('COSINE',op('MULTIPLY',6.283,op('SUBTRACT',y,op('MULTIPLY',v,1.8))))
noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=970;L(N.new('ShaderNodeTexCoord').outputs['Object'],noise.inputs[0])
h=op('ADD',op('ADD',op('MULTIPLY',A,-.23),op('MULTIPLY',B,.17)),noise.outputs[0])
r=N.new('ShaderNodeValToRGB');L(h,r.inputs[0]);r.color_ramp.elements[0].color=(.32,.073,.069,1);r.color_ramp.elements[1].color=(.89,.394,.365,1);L(r.outputs[0],p.inputs[0])
k=N.new('ShaderNodeBump');k.inputs['Strength'].default_value=.56;k.inputs['Distance'].default_value=.00083;L(h,k.inputs['Height']);L(k.outputs[0],p.inputs['Normal'])
def cloth(n,W,T,fn,nx,ny,rev=False):
 o=grid(n,[[fn(i*2*pi/W,t) for i in range(W)] for t in seq(T)],wool,rev=rev)
 uv=o.data.uv_layers.new()
 uv.data.foreach_set('uv',[k for j in range(T) for i in range(W) for u,v in ([(0,1),(1,1),(1,0),(0,0)] if rev else [(0,0),(1,0),(1,1),(0,1)]) for k in ((i+u)*nx/W,(j+v)*ny/T)])
 return o
def body(a,t):
 z,w,d,y=profile([(0,1065,144,105,0),(.09,1097,153,109,0),(.34,1186,151,112,-4),(.56,1260,167,120,-10),(.72,1324,187,99,-6),(.81,1356,180,80,-2),(.9,1376,140,69,-1),(1,1390,58,56,-3)],t)
 f=3*sin(11*a+t*6)+2*sin(23*a-4*t)+1.4*cos(39*a+t*7)+5*sin(42*t+7*a+sin(5*a))*G((t-.12)/.16)+3*sin(57*t+9*a)*G((t-.7)/.17)*sin(a)**4
 f*=sm((1-t)*6)
 return ((w+f)*sin(a),y-(d+f)*cos(a),z-32*max(0,cos(a))**3*sm((t-.76)/.24)-9*sin(a)*t+3*sin(a*5)*(1-t))
cloth('Pullover • draped yoke',220,112,body,225,111)
def collar(a,t):
 w=77-29*t+1.25*cos(92*a)+1.3*sin(a*7)
 return (w*sin(a)-2*t,-3-(w-1)*cos(a),1387+16*t-34*max(0,cos(a))**3-8*sin(a)+sin(5*a))
o=cloth('Folded crew rib',460,14,collar,184,10);o.modifiers.new('Turnover','SOLIDIFY').thickness=.004
for s in [-1,1]:
 def sleeve(a,t):
  x,y,z,r=profile([(0,145,55,1313,5),(.07,150,34,1319,44),(.16,154,-14,1314,64),(.4,164,-139,1263,61),(.62,168,-236,1198,67),(.78,161,-302,1176,62),(1,134,-399,1162,50)],t)
  z-=s*18-10*t
  f=sin(5*a+6*t)*2+1.65*sin(9*a-t*4)+3.2*sin(t*59+2*sin(a*2+t*9))+2.2*sin(81*t+4*a)+5*G((t-.64)/.15)*sin(79*t+3*cos(a))
  r+=f*sm(t*6)
  slope=.44*sin(pi*t)
  return (s*x+r*sin(a),y-slope*r*cos(a),z+r*cos(a)*cos(slope))
 o=cloth('Sleeve • reach',112,120,sleeve,100,145,True)
 o.modifiers.new('Cuff lining','SOLIDIFY').thickness=.003
 def rib(a,t):
  w=48-12*sm(t)+.99*cos(62*a)
  return mix(sleeve(a,1),(s*(134-5*t)+w*sin(a),-399-28*t,1172-s*18-4*t+w*cos(a)),sm(t*2.9))
 cloth('Rib • cuff',336,16,rib,124,12,True)
 cloth('Sleeve return',248,12,lambda a,t:mix(rib(a,1),(s*129,-385,1168-s*18),t),124,15,True)
group('04   •   Chestnut')
hair=[]
for i,v in enumerate([.034,.055,.083,.124,.18]):
 m=mat('Chestnut %02d'%i,(v,v*.39,v*.228),.41)
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Specular IOR Level'].default_value=.145
 hair.append(m)
pools=[[] for m in hair]
def add(line):pools[random.choices(range(5),[22,36,25,13,4])[0]].append(line)
def cap(s,a,b,r):
 x=s*(83+r)*sin(a);z=8+(113+r)*cos(a)*sin(b)
 return H(x-9*max(0,sin(b))*cos(a),-4+(102+r)*cos(a)*cos(b),z)
def start(a):return .62-.57*sm((a-.48)/1.03)
for s in [-1,1]:
 grid('Parting • foundation',[[cap(s,a,start(a)+t*(4.05-start(a)),0) for a in [u*pi*.5 for u in seq(64)]] for t in seq(86)],hair[0],rev=s<0)
 for i in range(2150):
  B=U(.59,3.83);phase=U(0,6.28);depth=U(.25,5.6);fly=U(5,19) if i%12==0 else 0
  line=[];l=U(1.29,1.75)
  for t in seq(26):
   a=t*l-.04;v=B+(1.92-B)*(.31*t*t)-.41*sin(pi*t)*G((B-.62)/.32)+.044*sin(5*t+phase)+.13*t
   r=(depth+fly+1.7*sin(6*t+phase))*sin(pi*t)**.5-.6+U(-.29,.29)
   line.append((cap(s,a,v,r),U(.093,.182)*(1-t**5)))
  add(line)
# Swept lengths, each core surrounded by independently tapered fibers
def lock(P,r,n,phase,flat=.77,solid=True):
 steps=36
 def shape(t):
  return r*(.71+.34*sin(pi*t))*(1-t**3)**1.37
 def basis(t):
  tangent=(spline(P,t+.002)-spline(P,t-.002)).normalized()
  u=tangent.cross(V((0,1,0))).normalized();v=tangent.cross(u)
  return spline(P,t),u,v
 bases=[basis(t) for t in seq(steps)]
 if solid:
  grid('Undulation',[[q+shape(t)*.74*(cos(a)*u+flat*sin(a)*v) for a in [i*pi/8 for i in range(16)]] for t,(q,u,v) in zip(seq(steps),bases)],random.choice(hair[:2]))
 for i in range(n):
  a=U(0,2*pi);f=U(.79,1.16) if solid else U(.07,1.2);k=U(0,6.28);drift=U(-.64,.64);length=U(.92,1);thick=U(.065,.171)
  fly=U(4,22) if i%9==0 and solid else U(.2,1.6)
  line=[]
  for j,(q,u,v) in enumerate(bases):
   t=j/steps
   if t>length:break
   A=a+drift*t+.14*sin(6*t+k);rad=f*shape(t)+fly*sin(4*t+k)*sin(pi*t)+U(-.21,.21)+t**4*8
   line.append((q+rad*(cos(A)*u+flat*sin(A)*v),thick*(1-(t/length)**3)))
  add(line)
# back curtain
for i in range(24):
 a=-1.59+3.18*(i%13)/12;h=U(0,6.28);x=sin(a);d=cos(a);l=U(1110,1225)
 P=[H(47*x,-56*d,80),H(84*x,-105*d,19),H(84*x,-98*d,-50),V((-20+99*x,89*d-7,1407)),V((113*x,114+25*d,1350))]
 for t in seq(4)[1:]:
  P.append(V((114*x+19*sin(7*t+h),132+16*cos(8*t+h)+U(-8,8),1350+(l-1350)*t)))
 lock(P,U(13,22),138,h)
# hair across near shoulder
for i in range(13):
 h=U(0,6.28);v=U(-1,1);x=-76+v*33;l=U(1129,1212)
 P=[H(-48,49,73),H(-78-U(0,6),33+v*15,32),H(-87-U(0,9),29+v*14,-25),V((-118+v*23,-101,1430)),V((x-1,-136+v*13,1365))]
 for t in seq(5)[1:]:
  P.append(V((x+24*sin(6*t+h*.33)-10*t,-151+16*cos(t*7+h),1365+t*(l-1365))))
 lock(P,U(12,21),185,h)
for i in range(6):
 v=U(0,1)
 lock([H(52,42,75),H(80,5,32),H(78,-34,-6),H(78,-29,-65),V((60+20*v,-11,1402)),V((89+39*v,-48,1373)),V((143+36*v,-48,1341))],U(6,11),85,v)
# fringe
for P,r,n in [
 ([(-9,64,92),(-14,91,64),(-13,99,35),(-6,99,13),(4,96,3)],4,49),
 ([(-10,60,93),(-21,90,64),(-25,94,40),(-24,94,18)],5,34),
 ([(-11,69,86),(-34,85,59),(-47,79,29),(-56,76,8),(-66,64,-13)],6,72),
 ([(-14,67,88),(-44,78,59),(-69,64,20),(-77,57,-22),(-80,48,-77)],10,146),
 ([(-9,68,89),(3,91,64),(14,94,36),(25,91,22),(42,79,14)],4,42),
 ([(-8,66,90),(16,85,65),(35,85,42),(52,74,21),(69,54,-11)],7,112),
 ([(-7,68,91),(22,82,66),(48,72,40),(63,59,11),(76,36,-30)],8,181),
 ([(-9,67,93),(26,83,72),(56,64,48),(75,34,24),(83,5,14)],11,215)]:
 lock([H(*q) for q in P],r,n,1,.53,False)
# Loose single hairs beyond the main masses
for i in range(390):
 h=U(0,2*pi);l=U(1095,1310);u=U(-1,1)
 P=[H(-63,49,51),H(-93+u*13,42,5),V((-144+u*30,-102,1440)),V((-96+u*49,-149,1364)),V((-87+u*46,-174,1272)),V((-78+u*51,-172,l))]
 add([(spline(P,t)+V((sin(t*12+h)*17,cos(t*9+h)*10,cos(t*8+h)*8)),U(.048,.087)*(1-t**4)) for t in seq(39)])
for i in range(125):
 u=U(-1,1);h=U(0,2*pi)
 P=[H(75,12,28),H(81,-9,-35),V((57+u*15,-49,1409)),V((75+u*16,-82,1362)),V((121+u*17,-91,1348)),V((175+u*23,-65,1360))]
 add([(spline(P,t)+V((sin(t*8+h)*11,cos(t*8+h)*12,cos(t*10+h)*12)),U(.052,.108)*(1-t**3)) for t in seq(32)])
for i,lines in enumerate(pools):strands('Filaments %02d'%i,lines,hair[i])
# cafe
group('06   •   Morning cafe')
def decor(n,c,e=0):
 m=mat(n,c)
 p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Emission Color'].default_value=(*c,1);p.inputs['Emission Strength'].default_value=e
 return m
oak=decor('Beech',(.46,.218,.085),.45);wall=decor('Clay',(.67,.522,.392),.45);day=decor('Street',(.85,.94,1),3);leaf=decor('Olive',(.063,.127,.017),.25);bean=decor('Roast',(.05,.028,.018),.22);ceramic=decor('Porcelain',(.86,.78,.69),.58)
def box(p,d,m):
 b.ops.mesh.primitive_cube_add(size=1,location=V(p)*.001);o=b.context.object;o.dimensions=V(d)*.001;o.name=m.name
 for g in list(o.users_collection):g.objects.unlink(o)
 C.objects.link(o);o.data.materials.append(m);o.visible_shadow=False
box((0,1490,1260),(3400,50,2200),wall)
box((-795,970,1410),(1660,30,2000),day)
for x in [-690,-460,-125]:box((x,915,1260),(26,40,2000),bean)
for z in [1080,1340,1550,1770]:
 box((483,840,z),(930,220,29),oak)
 for i in range(13):
  x=70+i*61+U(-11,11);h=U(48,147);r=U(23,48)
  m=random.choice([bean,ceramic,oak])
  o=ball('Vessel',lambda a,b,c:(x+a*r*.68,808+b*r*.68,z+15+h*.5+c*h*.54),m,16);o.visible_shadow=False
  box((x,808,z+21+h),(r*.8,r*.8,12),bean)
box((290,410,1180),(670,380,42),oak)
for i in range(178):
 x=U(-549,-285);y=U(570,880);z=U(1110,1810)
 o=ball('Foliage',lambda a,b,c:(x+a*16,y+b*12,z+c*26+a*17),leaf,10);o.visible_shadow=False
for x in (-435,-408,-382):
 box((x,761,1260),(12,12,738),oak)
save()
