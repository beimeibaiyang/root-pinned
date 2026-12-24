
import matplotlib as mpl
mpl.use('pdf')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#64748b','axes.labelcolor':'#203044','text.color':'#203044','axes.axisbelow':True})
blue,red='#006b74','#b74a1a'
def save(num):
 plt.savefig(f'f{num}.pdf',bbox_inches='tight',pad_inches=.065);plt.close()
names=ds[:-1]+['bp_quad ('+V['gp']+'M)']
def panel(ax,x,y,offsets):
 ax.grid(color='#dce4e8',lw=.45)
 xx=np.array([min(x),max(x)]);ax.plot(xx,np.polyval(np.polyfit(x,y,1),xx),color='#738597',lw=1,ls='--')
 for i,(a,b) in enumerate(zip(x,y)):
  ax.scatter(a,b,c=blue if i<4 else red,marker='o' if i<4 else '^',s=23,zorder=3,label={0:'Explored',4:'Unseen'}.get(i))
  dx,dy=offsets[i]
  ax.annotate(names[i],(a,b),xytext=(dx,dy),textcoords='offset points',ha='left' if dx>=0 else 'right',va='center',fontsize=7.1,bbox=dict(boxstyle='round,pad=.08',fc='white',alpha=.84,ec='none'),arrowprops=dict(arrowstyle='-',color='#58687a',lw=.55) if abs(dy)>8 or abs(dx)>9 else None)
fig,ax=plt.subplots(figsize=(3.68,2.7))
panel(ax,X,Y,[(5,4),(-5,4),(4,6),(-5,5),(5,2),(5,-3),(5,3),(6,2)])
ax.set(xlim=(9,80),ylim=(-3,21),xlabel='Critical HPWL reduction (%)',ylabel='WNS gain (%)')
ax.legend(frameon=False,loc='upper left',fontsize=7,handlelength=1)
ax.text(.96,.05,'r = +'+V['corr'],transform=ax.transAxes,ha='right')
save(3)
fig,(a,b)=plt.subplots(1,2,figsize=(7.15,3.03))
a.axvspan(-77,0,fc='#fbeceb');a.axvspan(0,39,fc='#e3f4ee')
a.axvline(0,lw=.65,c='#81918a')
a.set(xlim=(-77,39),ylim=(-5,38),xlabel='(a)  DMP vs Tiling TNS change (%)',ylabel='TNS gain (%)')
a.text(-39,35,'v7 DMP regressed\nvs. Tiling',color='#92330a',ha='center',va='center',fontsize=7)
a.text(19,35,'v7 M0 already\nbeat Tiling',color=blue,ha='center',va='center',fontsize=7)
panel(a,H,Z,[(-5,3),(5,3),(-5,0),(5,0),(-5,-6),(5,3),(-5,3),(-5,2)])
b.set(xlim=(140,520),ylim=(-3,22),xlabel='(b)  M0 peak stage delay (ps)',ylabel='WNS gain (%)')
panel(b,J,Y,[(5,5),(5,-3),(5,6),(-5,4),(9,-5),(5,-3),(5,4),(-6,-2)])
for ax,k in [(a,'ha'),(b,'jc')]:ax.text(.04,.045 if ax==a else .92,'r = %+.3f'%float(V[k]),transform=ax.transAxes)
fig.subplots_adjust(wspace=.32);save(4)

fig,axes=plt.subplots(2,4,figsize=(7.3,3.45),gridspec_kw={'height_ratios':[1.45,1]})
for j,d in enumerate(['bp_fe','bp_be','bp_multi','ariane133']):
 ax,bx=axes[:,j]
 for i,(m,col) in enumerate([('M0',blue),('RP',red)]):
  l=[x for x in cv if x['design']==d and x['method']==m]
  ax.semilogy(range(16),[int(x['total']) for x in l],color=col,marker='o^'[i],ms=2.6,lw=1.15,label=m,ls=['-','--'][i])
  x=dr[j*2+i];n=int(float(x['iter15_DRC']));pd=int(float(x['iter15_PDN']))
  bx.barh(1-i,pd,color=col,height=.47);bx.barh(1-i,n-pd,left=pd,color='#303a4b',height=.47)
  bx.text(0,1.29-i,f'{m}   {pd:,} + {n-pd:,}',fontsize=7,va='bottom')
 ax.set(xticks=[0,5,10,15],ylim=(300,320000));ax.grid(lw=.4,color='#dce4e8')
 ax.set_title(d+'\n'+('%+.2f%%'%float(V['d'+str(2*j+1)+'r'])),fontsize=8.4)
 ax.tick_params(labelsize=7);ax.minorticks_off()
 if j:ax.tick_params(labelleft=False)
 else:ax.set_ylabel('DRC (log scale)')
 bx.set(yticks=[],xticks=[],ylim=(-.43,2));bx.spines[['left','bottom']].set_visible(False)
axes[0,0].legend(loc='upper right',fontsize=6,frameon=False)
fig.subplots_adjust(wspace=.2,hspace=.42)
fig.text(.51,.389,'Detailed-routing iteration',ha='center')
fig.text(.51,.073,'Iteration 15     PDN (colored) + non-PDN (dark)     /     scales local to each design',ha='center',fontsize=7.5)
save(5)
