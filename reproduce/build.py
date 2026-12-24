import json,numpy as np,statistics as st
from pathlib import Path
import os
here=Path(__file__).resolve().parent
data=here.parent/'data'
raw=json.loads((data/'numbers_truth.json').read_text())
expected=raw.pop('values')
out=here.parent/'generated'
out.mkdir(exist_ok=True)
os.chdir(out)
v,ab,fw,safe,pairs,summary,times,hf,q,roots,qhf,fe,curve=raw['csv'].values()
M=st.mean
G=st.geometric_mean
ds=list(dict.fromkeys(x['design'] for x in pairs))
def agg(l):return [M(l[i:i+3]) for i in range(0,24,3)]
def corr(x,y):return np.corrcoef(x,y)[0,1]
W,N=[[x['improvement_pct_'+k+'_ns'] for x in pairs] for k in ['WNS','TNS']]

def f(x,n=2):return f'{x:.{n}f}'
V={}
def put(k,x,n=2):V[k]=f(x,n)
def gain(a,b):return 100*(b-a)/abs(a)
def name(s):return s.replace('_',r'\_')
def row(*a):return ' & '.join(map(str,a))+r' \\'
def tab(i,title,*parts):
 s=r'\begin{table*}[width=\textwidth,pos=t]'+'\n'+r'\caption{'+title+r'}\label{t'+str(i)+r'}\centering\footnotesize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.2}'+'\n'
 for hd,rows in parts:
  s+=r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l'+'r'*hd.count('&')+r'@{}}\toprule '+hd+r' \midrule'+'\n'+'\n'.join(rows)+r'\bottomrule\end{tabular*}\par\smallskip'+'\n'
 Path(f't{i}.tex').write_text(s+r'\end{table*}'+'\n')
for d in ['black_parrot','bp_fe']:put(d.split('_')[1],gain(*[r['TNS_ns'] for r in v if r['case']==d]))
for i,(x,y) in enumerate(zip(pairs,times)):
 assert (x['design'],x['seed'])==(y['design'],y['seed'])
 for z,k in [(W,'WNS_ns'),(N,'TNS_ns')]:assert abs(z[i]-gain(x['M0_'+k],x['C2_'+k]))<1e-6
 for m in ['M0','C2']:
  o=x[m];assert o['rcx'] and not o['opens'] and o['short']>0 and x[m+'_GRT_Overflow']==0
  o['te']=o['period']-x[m+'_WNS_ns']
 x['ratios']=[x['C2'][k]/x['M0'][k] for k in ['te','power','area','via','buf','resize']]+[x['C2_'+k]/x['M0_'+k] for k in ['rWL_m','DRC']]
 b=y['Pass1_M0_s']+y['M0_Backend_s']
 a=sum(y[k] for k in ['Lookahead_s','G3_Preprocess_s','Pass2_GP_s'])
 y['alg']=1+a/b;y['end']=y['alg']+(y['C2_Backend_s']-y['M0_Backend_s'])/b
 assert abs(y['pure_increment_pct']-100*a/b)<1e-5 and abs(y['end_to_end_pct']-100*(y['end']-1))<1e-5
def ratios(l):return list(map(G,zip(*(r['ratios'] for r in l))))
for k,t in zip('te power area via buf resize wl dr'.split(),ratios(pairs)):put(k,t,4)
put('freq',100*(1/float(V['te'])-1))
put('temp',M(x['C2_minus_M0_Tmax_C'] for x in pairs),3)
put('diff',M(x['C2_minus_M0_DRC'] for x in pairs),0)
put('peak',max(x['gp']['peak_torch_mib'] for x in pairs))
for k,z in [('w',W),('n',N)]:
 for s,l in [('',z),('e',z[:12]),('u',z[12:])]:
  put(k+s,M(l));put(k+s+'win',sum(t>0 for t in l),0)
for k,i in [('ar',17),('sw',12),('swa',13),('swb',14)]:
 put(k+'w',W[i]);put(k+'n',N[i])
put('nand',pairs[17]['C2']['stage'][0],3)
assert 'NAND3_X4_bottom' in pairs[17]['C2']['stage'][1]
put('basegate',pairs[17]['M0']['stage'][0],3)
put('scale',pairs[21]['M0']['cells']/1e6)
r1=[];r2=[];rt=[]
for i,d in enumerate(ds):
 ix=slice(3*i,3*i+3);l=pairs[ix];o=l[0]['M0'];g=ratios(l)
 til=next(x for x in v if x['case']==d and x['method']=='Tiling')
 r1.append(row(name(d),format(o['cells'],','),format(o['macros'],','),o['period'],*[f(til[k+'_ns']) for k in ['WNS','TNS']],*[f(M(r[m+'_'+k+'_ns'] for r in l)) for k in ['WNS','TNS'] for m in ['M0','C2']],f(M(W[ix])),f(M(N[ix]))))
 def spread(z,k):
  t=z[ix];ss=next(r for r in summary if r['design']==d and r['metric']==k+'_ns')
  assert abs(ss['pct_mean']-M(t))<1e-6 and abs(ss['pct_std']-st.stdev(t))<1e-6
  return '$'+f(M(t))+r'\pm'+f(st.stdev(t))+r'\;['+f(min(t))+','+f(max(t))+']$'
 r2.append(row(name(d),spread(W,'WNS'),spread(N,'TNS'),*[sum(t>0 for t in z[ix]) for z in (W,N)],*[f(g[j],4) for j in (4,5)]))
for d,l in [(d,pairs[i*3:i*3+3]) for i,d in enumerate(ds)]+[('Explored',pairs[:12]),('Unseen',pairs[12:]),('All',pairs)]:
 g=ratios(l)
 rt.append(row(name(d),*[f(g[j],4) for j in (0,6,1,2,3,7)],f(M(x['C2_minus_M0_DRC'] for x in l),0),f(M(x['C2_minus_M0_Tmax_C'] for x in l),3),f(100*(1/float(f(g[0],4))-1))))
r1.insert(4,r'\midrule');rt.insert(4,r'\midrule');rt.insert(9,r'\midrule')
tile=[next(x for x in v if x['case']==d and x['method']=='Tiling') for d in ds]
rp=pairs[::3]
assert [x['design'] for x in rp]==ds
for k in ['WNS_ns','TNS_ns']:
 put('tile'+k[0],M(gain(a[k],b['C2_'+k]) for a,b in zip(tile,rp)))
r1.extend([r'\midrule',row(r'\multicolumn{4}{l}{All 8 vs. Tiling (s1000)}',*[f(M(x[k] for x in tile)) for k in ['WNS_ns','TNS_ns']],*[f(M(x[m+'_'+k] for x in rp)) for k in ['WNS_ns','TNS_ns'] for m in ['M0','C2']],V['tileW'],V['tileT'])])
put('gp',raw['geometry']['M']/1e6)
for k,z in [('inputs',raw['geometry']['M']),('finished',pairs[21]['M0']['cells'])]:V[k]=format(z,',')
put('period',pairs[21]['M0']['period'],1)
for k,l in [('quad',pairs[21:]),('unseen',pairs[12:])]:
 put(k+'te',ratios(l)[0],4);put(k+'freq',100*(1/float(V[k+'te'])-1))
tab(1,r'Paired results by design. Counts are finished M0 cells and macros at seed 1000. Tiling uses that seed only. WNS and TNS are in ns, design rows average three paired seeds. The last upper row uses seed 1000 only and compares RP to Tiling by mean paired gain. Lower panel gives geometric ratios, raw differences and inferred frequency change. RP denotes v3.1. The first four designs form the exploration set.',(row('Design','Std cells','Macros','$T$','Tile W','Tile T','M0 W','RP W','M0 T','RP T',r'W $\uparrow$\%',r'T $\uparrow$\%'),r1),(row('Design',r'$T_{\rm eff}$','rWL','Power','StdArea','HBT proxy',r'DRC $\downarrow$',r'$\Delta$DRC',r'$\Delta T_{\max}\downarrow$ (K)',r'$F_{\max}\uparrow$\%'),rt))
rows=[]
for k,l in [('Full flow',[x for x in times if x['seed']==1000]),('Fixed macros',[x for x in times if x['seed']!=1000]),('All',times)]:
 a=M(x['pure_increment_pct'] for x in l);e=M(x['end_to_end_pct'] for x in l);p=G(x['Pass2_GP_s']/x['Pass1_M0_s'] for x in l)
 put(k[:2],a);put(k[:2]+'p',p,3)
 rows.append(row(k,len(l),*[f(M(x[j] for x in l)) for j in ['Pass1_M0_s','M0_Backend_s','Lookahead_s','G3_Preprocess_s','Pass2_GP_s','C2_Backend_s']],f(p,3),f(a),f(e),f(G(x['alg'] for x in l),4),f(G(x['end'] for x in l),4)))
tab(2,r'Seed variation and cost. Entries show mean $\pm$ sample SD [minimum, maximum] of paired gains in percent, then wins out of three and geometric repair ratios. Below, stage times are arithmetic means in seconds. P2/P1, Alg and E2E are geometric ratios. The two percentage columns average paired increments.',(row('Design',r'WNS $\uparrow$',r'TNS $\uparrow$','W wins','T wins','RSZ buffers','Resized'),r2),(row('Protocol','Pairs','P1','M0 back','Probe','G3','P2','RP back','P2/P1',r'Alg \%',r'E2E \%','Alg','E2E'),rows))

import csv,hashlib
full,blocked,released=raw['aux']
def ids(z):return {(x['design'],int(x['seed']),x['net']) for x in z}
assert ids(safe)==ids(full)==ids(blocked+released) and len(ids(safe))==146
drops=raw['drops']={'M0':'--','A3':0,'Full':sum(x['A3_tree_to_Full_no_tree']=='True' for x in full),'C2+-v3':sum(x['whole_tree_to_zero']=='True' for x in blocked)+sum(x['tree_to_zero']=='True' for x in released),'C2+-v3.1':sum(x['tree_to_zero']=='True' for x in safe)}
print(drops)
ab.sort(key=lambda r:ds.index(r['design']))
def comparison(z,k):
 out=[]
 for key in dict.fromkeys(x[k] for x in z):
  l=[x for x in z if x[k]==key];base=[x for x in z if x[k]==z[0][k]]
  assert [(r['design'],r.get('seed')) for r in l]==[(r['design'],r.get('seed')) for r in base]
  w,n=[[gain(a[j],b[j]) for a,b in zip(base,l)] for j in ['WNS','TNS']]
  g=[G(b[j]/a[j] for a,b in zip(base,l)) for j in ['rWL','Power','DRC']]
  if key=='Full':put('be',M(n[3:6]))
  if key=='C2+-v3.1':put('berp',M(n[3:6]))
  if key in ['A4','A5']:put('stage'+key[-1],M(n))
  out.append(row(key,f(M(w)),f(M(n)),*[f(t) for t in (agg(n)[:4] if len(n)==24 else [M(n[i:i+3]) for i in range(0,12,3)] if len(n)==12 else n)],*[f(t,4) for t in g],*([drops[key]] if k=='method' else [])))
 return row('Variant',r'W $\uparrow$\%',r'T $\uparrow$\%',*[name(d) for d in dict.fromkeys(x['design'] for x in z)],'rWL','Power','DRC',*(['Drops'] if k=='method' else [])),out
rq=[]
for x in q:
 k=x['method'];disp=[t[k+'_um'] for t in roots];assert sum(t[k+'_above_reference'] for t in qhf)==x['above_reference']
 rq.append(row(k,f(x['WNS_ns']),f(x['TNS_ns']),f(x['rWL_m']/q[0]['rWL_m'],5),f(x['Tmax_C']),int(x['above_reference']),*[f(z,6 if k=='v3.1' else 3) for z in disp]))
tab(3,r'Five variants on 12 exploration pairs. Drops count complete withdrawals relative to A3 across 146 records. The four design columns give TNS gains in percent. Below, the separate bp\_quad comparison at seed 1000 reports slack (ns), wire ratio, temperature ($^\circ$C), receivers over threshold and driver displacements ($\mu$m) in archive order.',comparison(fw,'method'),(row('Variant','WNS','TNS','rWL',r'$T_{\max}$','High slew','Root 1','Root 2','Root 3','Root 4','Root 5'),rq))
assert [i+1 for i,x in enumerate(roots) if 'dcache' in x['root'] and 'INV_X1' in x['master']]==[1,2,3,5]
assert roots[3]['root'].endswith('07287_') and 'INV_X4' in roots[3]['master']
def foot(i,t):
 p=Path(f't{i}.tex');p.write_text(p.read_text().replace(r'\end{table*}',r'{\raggedright\footnotesize '+t+r'\par}\end{table*}'))
foot(3,r'Roots 1, 2, 3 and 5 are dcache INV\_X1 drivers. Root 4 is calculator INV\_X4 (07287\_).')
tab(4,r'Six-stage exploration ablation at seed 1000. Each design column is TNS gain in percent relative to A0. The last three columns are geometric ratios. These stage names belong to the ablation series.',comparison(ab,'stage'))
for k,j in [('tn','TNS_ns'),('rw','rWL_m')]:
 a,b=[100*(1-x[j]/q[0][j]) for x in [q[1],q[3]]]
 put(k+'a',a);put(k+'b',b);put(k+'keep',100*b/a,1);put(k+'round',100*round(b,2)/round(a,2),1)
put('qtemp',q[-1]['Tmax_C']);put('root',max(x['v3.1_um'] for x in roots),7)
for i,x in enumerate(q):put('high'+str(i),x['above_reference'],0)
r5=[]
for i,x in enumerate(fe):
 for it in (0,15):
  z=next(y for y in curve if y['case']==x['method'] and y['iteration']==it)
  m=['M0','C2'][i]
  assert z['total']==(x['DRC'] if it else pairs[0][m+'_DRC'])
  r5.append(row(['M0','RP'][i],it,*[format(int(z[k]),',') for k in ['total','Short','Spacing','Open']],*([format(int(x[k]),',') for k in ['PDN','signal_short','signal_spacing','single_signal_spacing']] if it else ['--']*4),*[f(x[k] if it else pairs[0][m+'_'+k]) for k in ['WNS_ns','TNS_ns']],format(int(x['loaded_nets']),',') if it else '--'))
rp5=[]
for it in [0,15]:
 for i,m in enumerate(['M0','C2']):
  x=fe[i] if it else pairs[0]
  t,w,power,temp=[x[k] for k in ['T_eff_ns','rWL_m','Power_W','Tmax_C']] if it else [x[m]['te'],x[m+'_rWL_m'],x[m]['power'],x[m+'_Tmax_C']]
  if not i:ref=[t,w,power]
  rp5.append(row(['M0','RP'][i],it,f(t),f(w,4),f(power,3),f(temp),*[f(a/b,4) for a,b in zip([t,w,power],ref)]))
tab(5,r'Extended Detailed-Routing Validation (15 DRT iterations) on bp\_fe. Router type totals include PDN. The separate final classification gives PDN, intersignal shorts (IS), intersignal spacings (IP) and single-net spacings (SS). Dashes indicate unavailable splits. Slack is in ns. Matched counts refer to loaded multi-terminal nets.',(row('Flow','Iter','DRC','Short','Spacing','Open','PDN','IS','IP','SS','WNS','TNS','Matched'),r5),(row('Flow','Iter',r'$T_{\rm eff}$ (ns)','rWL (m)','Power (W)',r'$T_{\max}$ ($^\circ$C)',r'$T_{\rm eff}$ ratio','rWL ratio','Power ratio'),rp5))
for k,j in [('fw','WNS_ns'),('fn','TNS_ns'),('ft','T_eff_ns'),('fd','DRC')]:put(k,gain(fe[0][j],fe[1][j]))
put('fr',fe[1]['T_eff_ns']/fe[0]['T_eff_ns'],4)
put('initial',gain(curve[0]['total'],curve[16]['total']))
for i,x in enumerate(fe):
 for k,j in [('count','DRC'),('pd','PDN'),('ld','loaded_nets'),('un','STA_unannotated')]:put(k+str(i),x[j],0)
put('pdn',100*fe[1]['PDN']/fe[1]['DRC'])
r6=[];loss=0
for d in ds:
 ex=d in ds[:4];l=[x for x in (safe if ex else hf) if x['design']==d]
 cnt=lambda k:sum(x[k]=='True' for x in l)
 n=cnt('tree_to_zero' if ex else 'M0_to_zero');loss+=n
 r6.append(row(name(d),'A3' if ex else 'M0',len(l),cnt('allowed' if ex else 'allow'),sum(x['A3_buffers' if ex else 'M0_buffers']>0 for x in l),n,*(['--']*3 if ex else [format(int(sum(x[k] for x in l)),',') for k in ['fanout','M0_above_reference','C2plus_above_reference']])))
for k,j in [('sinks','fanout'),('hfm','M0_above_reference'),('hfr','C2plus_above_reference')]:put(k,sum(x[j] for x in hf),0)
tot=len(hf)+len(safe);put('keep',100*(1-loss/tot));put('atrisk',sum(x['A3_buffers']>0 for x in safe)+len(hf),0)
put('conditional',100*(1-loss/int(V['atrisk'])))
put('slewchange',gain(float(V['hfm']),float(V['hfr'])))
allowed=sum(x['allowed']=='True' for x in safe)+sum(x['allow']=='True' for x in hf)
r6.extend([r'\midrule',row('Total','Mixed',tot,allowed,V['atrisk'],loss,*[format(int(V[k]),',') for k in ['sinks','hfm','hfr']])])
tab(6,r'High-fanout audit by design and seed pooled within design. Positive denotes reference trees with buffers. Loss means a positive-to-zero buffer transition. Receiver totals are scoped to matched unseen records. A dash does not imply zero.',(row('Design','Reference','Records','Allowed','Positive','Loss','Receivers','High M0','High RP'),r6))
foot(6,f"No complete loss in {tot-loss}/{tot} ({V['keep']}\\%). Conditional retention is {int(V['atrisk'])-loss}/{V['atrisk']} ({V['conditional']}\\%). High-slew receivers change by {V['slewchange']}\\% on the unseen set.")
X=agg([100*(1-x['gp']['after'][0]/x['gp']['before'][0]) for x in pairs]);Y=agg(W);Z=agg(N)
H=[gain(*[x['TNS_ns'] for x in v if x['case']==d]) for d in ds]
J=agg([1000*x['M0']['stage'][0] for x in pairs])
print(ds,H,J)
put('ha',corr(H,Z),3);put('hb',corr(H,Y),3);put('jc',corr(J,Y),3)
put('nv',max(raw['nvml']),0)
raw['points']=dict(designs=ds,crit=X,tns=Z,wns=Y,tiling=H,stage=J)
assert all(x[m]['extracted'] for x in pairs for m in ['M0','C2'])
put('corr',corr(X,Y),3)
put('pooled',corr([-x['gp']['delta_pct'][0] for x in pairs],W),3)
put('leave',corr(X[:3]+X[4:],Y[:3]+Y[4:]),3)
raw['frequency_unrounded_pct']={k:100*(1/ratios(l)[0]-1) for k,l in [('all',pairs),('unseen',pairs[12:]),('quad',pairs[21:])]}
foot(1,r'Frequency changes use the reciprocal of the displayed four-decimal effective-period ratio. The first four rows are explored, the next four unseen.')

tri,cm,dr,cv,au,wa,_=raw['phase4d'].values()
def val(x,k):return float(x[k])
def cnt(n):return format(int(n),',')
def bind(k,n):V[k]=cnt(n)
for x in wa:
 assert x['consistent']=='True' and all(x['M0_'+k]==x['RP_'+k] for k in ['count','message','constraints','sdc_sha'])
bind('warn',len(wa))
srows=[]
for i,d in enumerate(ds+['Explored','Unseen','All']):
 L=[x for x in tri if d in (x['design'],x['cohort'].capitalize(),'All')]
 assert len(L)==(3 if i<8 else 12 if i<10 else 24)
 r=[name(d),len(L)]
 for m in ('A3','RP'):
  key=m+str(i)
  if i>=8:co=next(x for x in cm if x['method']==m and x['reference']=='M0' and x['cohort']==d.lower())
  for k,a in [('WNS_ns','w'),('TNS_ns','n')]:
   h=[gain(val(x,'M0_'+k),val(x,m+'_'+k)) for x in L]
   wins=sum(z>0 for z in h)
   if i>=8:assert abs(M(h)-val(co,k+'_gain_pct'))<1e-7 and wins==int(co[k+'_wins'])
   put(key+a,M(h));bind(key+a+'win',wins);r.extend([f(M(h)),str(wins)+'/'+str(len(h))])
  g=G(val(x,m+'_Teff_ns')/val(x,'M0_Teff_ns') for x in L)
  if i>=8:assert abs(g-val(co,'Teff_ns_geomean'))<1e-7
  put(key+'t',g,4);r.append(f(g,4))
 srows.append((r'\midrule ' if i in (4,8,10) else '')+row(*r))
bind('allpos',sum(float(V['RP'+str(i)+'n'])>0 for i in range(8)))
tab(7,r'Classical net weighting (A3) and Root-Pinned CapGuard (RP) relative to the same M0 runs. W and T are mean paired WNS and TNS gains (\%, higher is better). Wins count strictly positive gains. Each $E$ is the geometric mean effective-period ratio (lower is better). The first four designs were used in exploration.',(row('Design','Pairs','A3 W','Wins','A3 T','Wins','$E_{A3}$','RP W','Wins','RP T','Wins','$E_{RP}$'),srows))
bind('ahigh',sum(int(x['A3_above_reference']) for x in au))
for m in ['A3','C2plus']:
 assert all(int(x[m+'_buffers'])>0 and int(x[m+'_slew_measured'])==int(x['fanout']) for x in au)
bind('neta',len(au));bind('refkept',int(V['atrisk'])-loss)
r5=[];rphys=[];downs=[]
for i,x in enumerate(dr):
 d=x['design'];m=x['method'];a=[name(d) if i%2==0 else '',m]
 def z(k):return val(x,'iter15_'+k)
 assert z('Open')==0 and z('SPEF_loaded_pct')==100 and z('loaded_nets')==z('SPEF_matched') and z('argv_equal')==11
 p='d'+str(i)
 h=[y for y in cv if y['design']==d and y['method']==m]
 assert [int(y['iteration']) for y in h]==list(range(16)) and all(int(y['Open'])==0 for y in h)
 assert float(h[0]['total'])==val(x,'iter0_DRC') and float(h[-1]['total'])==z('DRC')
 q=100*(1-z('DRC')/val(x,'iter0_DRC'));downs.append(q)
 b=[z(k) for k in ['PDN','signal_short','signal_spacing','single_signal_spacing']]
 other=z('DRC')-sum(b);assert other>=0
 r5.append(row(*a,cnt(val(x,'iter0_DRC')),cnt(z('DRC')),f(q),*map(cnt,b),cnt(other),cnt(z('Open')),cnt(z('SPEF_matched'))))
 for it in ('0','15'):
  nums=[val(x,'iter'+it+'_'+k) for k in ['WNS_ns','TNS_ns','Teff_ns','rWL_m','Power_W','Tmax_C']]
  rphys.append(row(*(a if it=='0' else ['','']),it,*[f(n,u) for n,u in zip(nums,[2,2,2,4,4,2])]))
 for k,vv in zip(['pd','short','non','nets'],[b[0],b[1],z('DRC')-b[0],z('loaded_nets')]):bind(p+k,vv)
 if i%2:
  for k,u in [('WNS_ns','w'),('TNS_ns','n'),('DRC','r')]:
   g=gain(val(dr[i-1],'iter15_'+k),z(k))
   if u!='r':assert g>0
   put(p+u,g)
  put(p+'delta',gain(val(dr[i-1],'iter15_DRC')-val(dr[i-1],'iter15_PDN'),z('DRC')-b[0]),1)
put('lo',min(downs));put('hi',max(downs))
bind('better',sum(float(V['d'+str(i)+'r'])<0 for i in [1,3,5,7]))
tab(5,r'Extended Detailed-Routing Validation (15 DRT iterations), seed 1000. Reduction is relative to the same flow at iteration zero. Final DRC is partitioned into power-network conflicts (PDN), intersignal shorts (IS), intersignal spacing (IP), single-signal spacing (SS) and the remainder. Open is zero throughout. Matched gives the loaded nets with SPEF entries (100\% in every case). The lower panel reports paired physical measurements. Slack and effective period are in ns.',(row('Design','Flow','DRC 0','DRC 15',r'Drop \%','PDN','IS','IP','SS','Other','Open','Matched'),r5),(row('Design','Flow','Iter',r'WNS $\uparrow$',r'TNS $\uparrow$',r'$T_{\rm eff}$','rWL (m)','Power (W)',r'$T_{\max}$ ($^\circ$C)'),rphys))

import re
for i in range(1,8):
 p=Path(f't{i}.tex')
 def groupnum(m):
  n,dot,dec=m.group().partition('.')
  return format(int(n),',')+dot+dec
 p.write_text(re.sub(r'(?<![\w.,])\d{4,}(?:\.\d+)?(?=\s*(?:&|\\\\))',groupnum,p.read_text()))
for k,n in raw['components'].items():bind('cells'+k.replace('_',''),n)
for k in ['sinks','hfm','hfr','nv','un1']:bind(k,V[k])
raw['values']=V
json.dump(raw,open('numbers_truth.json','w'),indent=2)
Path('values.tex').write_text(''.join('\\expandafter\\def\\csname res'+k+'\\endcsname{'+v+'}\n' for k,v in V.items()))
assert V==expected
exec((here/'figures.py').read_text())
