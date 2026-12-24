import os,sys,json,pickle,re,time,hashlib,math
from pathlib import Path as P
import numpy as np, torch
from Placer_3D import Params,PlaceDB,NonLinearPlace,seed_everything
import PlaceObj
root=P(__file__).resolve().parents[1]
out=P(os.environ['OUT']);v=out.name
assert v in ('M1','M2','C1','C2','C2plus')
plus=v=='C2plus'
modern=v.startswith('C')
if modern:
 cfg=json.load(open(root.parent/'code'/sys.argv[1]))
 anneal=cfg['anchor'];box=None;mx=14 if v=='C1' else (1+cfg['limit'] if plus else 1+cfg['a']+cfg['b'])
else:mx,anneal,box=map(float,sys.argv[1:])
stage='A4'
use_m2=stage=='A4'
use_pin=False
seed_everything(1000)
ck=root/'runs/bp_quad/pass1/results'
s=torch.load(ck/'terminal.pt',map_location='cpu',weights_only=False)
a,u=pickle.load(open(ck/'partition.pkl','rb'))
p=Params.Params();p.load("test/or_3D/bp_quad_3D.json")
# Recreate the PlaceDB-only initialization that originally raised target density.
initial=PlaceDB.PlaceDB();initial(p)
print('inherited target',p.target_density,flush=True)
p.shrink["type"]=4;p.def_input='benchmarks/or_3D/intermediate_result/mem_bot.def'
p.result_dir=str(out);p.plot_flag=0
db=PlaceDB.PlaceDB();db(p,a,u)
pl=NonLinearPlace.NonLinearPlace(p,db,None)
d=pl.data_collections;o=pl.op_collections
mod=PlaceObj.PlaceObj(s['lam'],p,db,d,o,p.global_place_stages[-1]).to(pl.pos[0].device)
x0=s['pos'].to(pl.pos[0].device)
assert np.array_equal(s['names'],db.node_names) and np.array_equal(s['weights'],db.net_weights) and abs(s['scale']-p.scale_factor)<1e-9
N,M,F=db.num_nodes,db.num_movable_nodes,db.num_physical_nodes
print('dimensions',N,M,F,len(x0),db.num_filler_nodes,flush=True)
assert M==1008007 and len(x0)==2*N and db.num_filler_nodes==24968
U=2000*p.scale_factor
def name(x):return x.decode().replace('\\','')
nodes=list(map(name,db.node_names));nets=list(map(name,db.net_names));ni={n:i for i,n in enumerate(nets)}
assert len(ni)==len(nets)
t=json.load(open(root/'lookahead_work/targets.json'))
ix=lambda z:torch.as_tensor(z,device=x0.device,dtype=torch.long)
sel=ix([ni[n] for n in t['small']])
assert d.net_mask_ignore_large_degrees[sel].all()
mod.gamma.fill_(s['gamma']);mod.density_weight.fill_(s['lam']*anneal)
o.precondition_op.alpha=s['alpha']
w=d.net_weights
assert w.numel()==len(nets)
base=w.clone()
if stage=='A1':assert torch.all(w==1)
q=x0.detach().clone().requires_grad_(True)
o.wirelength_op(q).backward()
g=q.grad.view(2,N)[:,:M].norm(dim=0)
mu=float(g[g>0].median())*anneal/(5*U)
assert mu>0
target=t['small']
if plus:
 tracks=json.load(open(root/'lookahead_work/tracks.json'))['tracks']
 rawscore={n:cfg['rho']*a+(1-cfg['rho'])*b for n,(a,b) in tracks.items()}
 chosen=sorted(rawscore,key=lambda n:(-rawscore[n],n))[:math.ceil(cfg['cover']*len(tracks))]
 fixed=json.loads((root/'expected.json').read_text())
 assert set(chosen)==set(fixed)
 peaks={n:float(a) for n,a,*_ in (row.split() for row in (root/'lookahead_work/bp_quad.orig').open())}
 maxpeak=max(peaks.values())
 rawscore={n:rawscore[n]+(cfg['tail']*(peaks[n]/maxpeak)**4 if stage in ('A3','A4') else 0.) for n in chosen}
 sc=ix([ni[n] for n in chosen])
 mask=d.net_mask_ignore_large_degrees.bool()
 assert mask[sc].all() and p.ignore_net_degree==100
 nall=int(mask.sum());scores=np.array([rawscore[n] for n in chosen],dtype=np.float64)
 cap=cfg['limit'];goal=min(nall*cfg['budget'],2.5*len(chosen))
 assert scores.min()>0 and 0<goal<len(chosen)*cap,(goal,len(chosen),cap)
 lo,hi=0.,cap/scores.min()
 for _ in range(72):
  mid=(lo+hi)*.5
  if np.minimum(cap,scores*mid).sum()<goal:lo=mid
  else:hi=mid
 kappa=(lo+hi)*.5 if stage!='A1' else 0.;goal=goal if stage!='A1' else 0.;inc=np.minimum(cap,scores*kappa)
 target=dict(zip(chosen,inc));w[sc]*=1+x0.new_tensor(inc)
 ratio=(w[sc]/base[sc]).cpu().numpy().astype(float)
 assert abs((ratio-1).sum()/nall-goal/nall)<1.e-6
 budget=dict(Eall=nall,Esel=len(chosen),kappa=kappa,realized=(ratio-1).sum()/nall,dist=np.percentile(ratio,[50,90,100]).tolist(),clipped=int((inc==cap).sum()))
 import csv
 expected=json.loads((root/'budget_check.json').read_text())
 assert kappa==expected['kappa'] and np.array_equal(ratio,[fixed[n] for n in chosen])
 (out/'budget.json').open('x').write(json.dumps(budget,indent=2))
elif v=='C2':
 tracks=json.load(open(root/'lookahead_work/tracks.json'))['tracks']
 score={n:cfg['a']*a+cfg['b']*b for n,(a,b) in tracks.items()}
 target={n:score[n] for n in sorted(score,key=lambda n:(-score[n],n))[:math.ceil(cfg['cover']*len(score))]}
 sc=ix([ni[n] for n in target]);assert d.net_mask_ignore_large_degrees[sc].all()
 w[sc]*=1+x0.new_tensor(list(target.values()))
else:
 sc=sel
 w[sel]*=1+(mx-1)*x0.new_tensor(list(t['small'].values())).square()
(out/'selected.json').open('x').write(json.dumps(dict(zip(target,(w[sc]/base[sc]).cpu().tolist()))))
A=[];B=[];W=[];pairs=[]
pins=o.pin_pos_op(x0).view(2,-1)
for net,(drv,loads,peak) in t['large'].items():
 k=ni[net];assert not d.net_mask_ignore_large_degrees[k] and len(db.net2pin_map[k])>=100
 def pin(n):
  i,port=n.rsplit('/',1)
  cand=[int(j) for j in db.net2pin_map[k] if nodes[db.pin2node_map[j]]==i]
  if len(cand)>1:cand=[j for j in cand if name(db.pin_names[j]).split('/')[-1]==port]
  assert len(cand)==1,(n,cand)
  return cand[0]
 r=pin(drv);assert db.pin2node_map[r]<M
 rank=[]
 for ld,z in loads.items():
  l=pin(ld);dist=float((pins[:,r]-pins[:,l]).abs().sum())/U
  rank.append((z*math.log1p(dist/10),ld,l))
 top=sorted(rank,key=lambda b:(-b[0],b[1]))[:4]
 for score,ld,l in top:
  A.append(r);B.append(l);W.append(float(base[k])*min(cfg['cap'] if modern else 3.,(7+3*peak**2)*score/sum(y[0] for y in top)))
  pairs.append([net,drv,ld,W[-1]])
A=ix(A);B=ix(B);W=x0.new_tensor(W)
ai=d.pin2node_map[A].long();bi=d.pin2node_map[B].long()
offset=pins[:,A]-pins[:,B]-(x0.view(2,N)[:,ai]-x0.view(2,N)[:,bi])
def delta(x):return x.view(2,N)[:,ai]-x.view(2,N)[:,bi]+offset
def edge(x):
 if not modern:return ((delta(x).square()+U**2).sqrt()*W).sum()
 r=((delta(x).square().sum(0)+U**2).sqrt()-cfg['d0']*U).relu()
 h=cfg['width']*U
 return (W*torch.where(r<h,.5*r*r/h,r-.5*h)).sum()
idx=d.flat_net2pin_map.long();beg=d.flat_net2pin_start_map.long()
ii=torch.repeat_interleave(torch.arange(len(nets),device=x0.device),beg[1:]-beg[:-1])
def measure(x):
 pin=o.pin_pos_op(x).view(2,-1)[:,idx]
 # all nets have at least one pin
 hi=x.new_full((2,len(nets)),-1e20);lo=-hi
 hi.scatter_reduce_(1,ii.expand(2,-1),pin,'amax');lo.scatter_reduce_(1,ii.expand(2,-1),pin,'amin')
 hp=(hi-lo).clamp_min(0).sum(0)/U
 ov=float(o.density_overflow_op(x)[0])/db.total_movable_node_area
 measure.own=float(hp[sc].sum())/U
 return [float(hp[sel].sum()),float(delta(x).abs().sum())/U,float(hp.sum()),ov]

ref=(root/'lookahead_work/pass1.def').read_text()
raw=dict(re.findall(r'(?m)^\s*- (\S+) \S+_bottom\s+\+ PLACED \( (-?\d+ -?\d+) \)',ref))
ordered=[n.decode() for n in db.node_names[:M]]
assert len(raw)==M and set(raw)==set(ordered),(len(raw),ordered[:2])
orig=np.array([list(map(int,raw[n].split())) for n in ordered])
def coords(x):return np.rint(x.view(2,N)[:,:M].cpu().numpy().T/p.scale_factor+np.array(p.shift_factor)).astype(np.int64)
assert np.abs(coords(x0)-orig).max()<=1
zero=measure(x0)
(out/'pass1_state.json').open('x').write(json.dumps(dict(overflow=zero[-1],density_weight=s['lam'],gamma=s['gamma'])))
print('start',v,zero,'mu',mu,'lambda',float(mod.density_weight),'alpha',s['alpha'],'gamma',s['gamma'],flush=True)
# Full standard-cell restart. Use the installed native GP loop and stop rules.
import logging
logging.basicConfig(level=logging.INFO,stream=sys.stdout)
native=NonLinearPlace.PlaceObj
base_fn=native.PlaceObj.obj_fn
extra=torch.zeros_like(d.node_areas)
extra[:M]=mu
if use_m2:
 for j in [ai,bi]:extra.index_add_(0,j,W/(U*cfg['width'] if modern else U))
if plus:
 center=x0.view(2,N)[:,:M]
 root_names=json.load(open(root/'pinned_roots.json'))
 node_index={n:i for i,n in enumerate(nodes)}
 assert len(node_index)==len(nodes) and len(set(root_names))==len(root_names)
 assert all(n in node_index and node_index[n]<M for n in root_names)
 pi=ix([node_index[n] for n in root_names])
 pin_checks=[]
 @torch.no_grad()
 def pin_project(pos):
  pts=pos.view(2,N)[:,:M]
  pts[:,pi]=center[:,pi]
  if len(root_names):pin_checks.append((pts[:,pi]-center[:,pi]).norm(dim=0).max()/U)
 import NesterovAcceleratedGradientOptimizer as nag
 nag.NesterovAcceleratedGradientOptimizer.root_pin_project=staticmethod(pin_project)
 barrier=mu*cfg['tr']/anneal
 active=torch.zeros_like(extra[:M])
 old_boundary=o.move_boundary_op
 projected=[]
 @torch.no_grad()
 def constrain(pos):
  old_boundary(pos)
  pts=pos.view(2,N)[:,:M]
  diff=pts-center
  rad=diff.norm(dim=0)
  radius=(cfg['max']-.002)*U
  pts.copy_(center+diff*(radius/rad.clamp_min(radius)))
  old_boundary(pos)
  pin_project(pos)
  projected.append(torch.stack([(rad>radius).sum().float(),(pts-center).norm(dim=0).max()/U]))
  return pos
 o.move_boundary_op=constrain
 constrain(pl.pos[0])
from pin_grid import PinGrid
# physical pin locations on the original database; virtual edges never enter this set
signal=ix([int(n.lower() not in ('vdd','vss','gnd','clk_i','clock','clk')) for n in nets]).bool()
pid=d.pin2node_map.long()
keep=signal[d.pin2net_map.long()]
mobile=keep&(pid<M)
ii_pin=pid[mobile]
mass=torch.bincount(ii_pin,minlength=M).to(x0.dtype)
offs=pins.detach()[:,mobile]-center[:,ii_pin]
centroid=torch.zeros_like(center,dtype=torch.float64).index_add_(1,ii_pin,offs.double()).to(x0.dtype)/mass.clamp_min(1)
grid=PinGrid([db.xl,db.yl],[db.xh-db.xl,db.yh-db.yl],U,centroid,mass,pins.detach()[:,keep&(pid>=M)],center)
eta=0.
z=pl.pos[0].detach().clone().requires_grad_(True)
zmov=z.view(2,N)[:,:M]
pinval=grid.energy(zmov,True)
gp0=torch.autograd.grad(pinval,z)[0].view(2,N)[:,:M].detach()
wl0=torch.autograd.grad(o.wirelength_op(z),z)[0].view(2,N)[:,:M].detach()
pre0=(o.pws_op(w)+s['alpha']*mod.density_weight*d.node_areas+extra).clamp_min(1)[:M]+((zmov.detach()-center).norm(dim=0)>cfg['radius']*U)*barrier
def ratio_of(e):
 scale=pre0+e*grid.diag
 return float((e*gp0/scale).norm()/(wl0/scale).norm())
if use_pin and cfg['pin_ratio']:
 assert float(gp0.norm())>0
 lo=0.;hi=1.
 for _ in range(48):
  if ratio_of(hi)>=cfg['pin_ratio']:break
  hi*=2
 for _ in range(42):
  mid=(lo+hi)/2
  if ratio_of(mid)<cfg['pin_ratio']:lo=mid
  else:hi=mid
 eta=hi
 assert abs(ratio_of(eta)-cfg['pin_ratio'])<.00001
cal=dict(eta=eta,ratio=ratio_of(eta),nx=grid.nx,ny=grid.ny,step=(grid.step/U).flatten().tolist(),initial=grid.summary(zmov.detach()),pins=grid.total,mobile_pins=int(mass.sum()),ref_p95=float(grid.th.min()),fixed=int(keep.sum()-mobile.sum()))
(out/'calibration.json').open('x').write(json.dumps(cal))
print('pin calibration',cal,flush=True)

if cfg['pin_ratio']==0:
 torch.save([u.detach().cpu() for u in (center,centroid,mass,pins[:,keep&(pid>=M)],zmov)]+[[db.xl,db.yl],[db.xh-db.xl,db.yh-db.yl],U],out/'fixture.pt')

def objective(self,x):
 val=base_fn(self,x)+mu*.5*(x.view(2,N)[:,:M]-x0.view(2,N)[:,:M]).square().sum()
 if eta:val=val+eta*grid.energy(x.view(2,N)[:,:M],True)
 if plus:
  radius=(x.view(2,N)[:,:M]-center).norm(dim=0)
  active.copy_((radius.detach()>cfg['radius']*U).to(x.dtype)*barrier)
  val=val+barrier*.5*(radius-cfg['radius']*U).relu().square().sum()
 if use_m2:val=val+edge(x)
 return val
trace=[]
def pre(self,grad,density_weight,update_mask=None,fix_nodes_mask=None):
 with torch.no_grad():
  diag=(o.pws_op(w)+self.alpha*density_weight*d.node_areas+extra).clamp_min(1)
  if plus:diag[:M]+=active
  if eta:
   grad.view(2,N)[:,:M].div_(diag[:M]+eta*grid.diag)
   grad.view(2,N)[:,M:].div_(diag[M:])
  else:grad.view(2,N).div_(diag)
  grad.view(2,N)[:,M:F]=0
  grad.view(2,N)[:,pi]=0
  trace.append([len(trace),float(density_weight.item()),float(grad.norm())])
  assert math.isfinite(trace[-1][2])
  return grad
assert len(db.regions)==0
native.PlaceObj.obj_fn=objective
native.PreconditionOp.__call__=pre
torch.cuda.synchronize();start=time.monotonic()
history=pl(p,db)
torch.cuda.synchronize();elapsed=time.monotonic()-start
x=pl.pos[0].detach().clone()
assert torch.equal(x.view(2,N)[:,M:F],x0.view(2,N)[:,M:F])
end=torch.load(out/'terminal.pt',map_location='cpu',weights_only=False)
it=len(history[-1])
assert len(trace)>0
if plus:
 assert len(projected)>2
 pathdata=torch.stack(projected).cpu().numpy()
 np.savetxt(out/'projection.csv',pathdata,delimiter=',',header='clipped,max_um')
 assert pathdata[:,1].max()<=cfg['max']
assert pin_checks and float(torch.stack(pin_checks).max())==0.
(out/'pin_audit.json').open('x').write(json.dumps(dict(roots=root_names,projection_max_um=float(torch.stack(pin_checks).max()),checks=len(pin_checks),gradient_zero=True,momentum_projected=True,torch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)))
xy=coords(x);ds=xy-orig
if plus:
 dv=np.linalg.norm(ds,axis=1)/2000
 (out/'trust.json').open('x').write(json.dumps(dict(at150=int((dv>=150).sum()),active=int((dv>cfg['radius']).sum()),barrier=barrier,checks=len(projected),max_um=float(pathdata[:,1].max()))))
 assert dv.max()<=cfg['max']

extent=np.stack([d.node_size_x[:M].cpu().numpy(),d.node_size_y[:M].cpu().numpy()],axis=1)/p.scale_factor
limit=np.array(list(map(int,re.search(r'DIEAREA\s+\( 0 0 \) \( (\d+) (\d+) \)',ref).groups())))
core0=np.array([db.xl,db.yl])/p.scale_factor+p.shift_factor
core1=np.array([db.xh,db.yh])/p.scale_factor+p.shift_factor
cross=np.abs(ds).max(1)>600*2000
audit=dict(axis_max_um=float(np.abs(ds).max()/2000),count_gt600=int(cross.sum()),die_out=int(((xy<0)|(xy+extent>limit+1)).any(1).sum()),core_out=int(((xy<core0-1)|(xy+extent>core1+1)).any(1).sum()),samples=[(ordered[j],orig[j].tolist(),xy[j].tolist()) for j in np.where(cross)[0][:10]])
print(audit,flush=True);(out/'bounds.json').open('x').write(json.dumps(audit))
assert audit['die_out']==audit['core_out']==0

assert (xy>=0).all() and (xy<=limit).all()
by=dict(zip(ordered,xy));cnt=[]
def change(m):
 n=m[2];cnt.append(n)
 return m[1]+'%d %d'%tuple(by[n])+m[3]
pat=r'(?m)^([ \t]*- (\S+) \S+_bottom\s+\+ PLACED \( )-?\d+ -?\d+( \))'
text=re.sub(pat,change,ref)
assert len(cnt)==M and re.sub(pat,r'\1\3',text)==re.sub(pat,r'\1\3',ref)
path=out/'bp_quad_3D.gp.def'
path.open('x').write(text)
q=x.clone()
q.view(2,N)[:,:M].copy_(x.new_tensor(((xy-p.shift_factor)*p.scale_factor).T))
after=measure(q);own1=measure.own
np.savetxt(out/'pair_um.txt',(delta(q).abs().sum(0)/U).detach().cpu().numpy())
q0=x0.clone();q0.view(2,N)[:,:M].copy_(x.new_tensor(((orig-p.shift_factor)*p.scale_factor).T))
before=measure(q0);own0=measure.own
delta_pct=[100*(q/r-1) for q,r in zip(after[:3],before)]
stats=dict(fixed_count=len(sel),selected=len(sc),own_pct=100*(own1/own0-1),overflow1=zero[-1],model=v,mult=mx,anneal=anneal,box=box,mu=mu,lambda1=s['lam'],lambda2=end['lam'],lambda_end=end['lam'],gamma=end['gamma'],alpha=s['alpha'],before=before,after=after,delta_pct=delta_pct,iter=it,iter_s=elapsed,disp_um=np.percentile(np.linalg.norm(ds,axis=1)/2000,[50,95,100]).tolist(),peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,def_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),edges=len(pairs))
np.savetxt(out/'trace.csv',trace,delimiter=',',header='eval,lambda,grad_norm')
(out/'edges.json').open('x').write(json.dumps(pairs))
(out/'metrics.json').open('x').write(json.dumps(stats,indent=2))
print(stats)

def readpos(fp):
 raw0=dict(re.findall(r'(?m)^\s*- (\S+) \S+_bottom\s+\+ PLACED \( (-?\d+ -?\d+) \)',fp.read_text()))
 pts=np.array([list(map(int,raw0[n].split())) for n in ordered])
 return x.new_tensor(((pts-p.shift_factor)*p.scale_factor).T)
finals=dict(mass_error=grid.mass_error,candidate=grid.summary(q.view(2,N)[:,:M]),pass1=grid.summary(center))
(out/'pin_metrics.json').open('x').write(json.dumps(finals))
