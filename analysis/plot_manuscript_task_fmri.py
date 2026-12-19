# Figure 2 artwork: compose the task schematic from task sprites and design constants. This
# script renders an illustration rather than estimating a behavioral effect.
"""Figure 2: vector task schematic using original scanner-task sprites and design values."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib import colors as mcolors
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures/manuscript_task_fmri';OUT.mkdir(parents=True,exist_ok=True)
ASSETS=ROOT/'fmri/images'
GOALS=['Spaceship','Observatory','House'];GC=['#007F86','#7861B3','#CC7136']
RES=['Glass','Metal','Stone','Concrete'];RF=['glass.png','metal.png','stone.png','concrete.png']
GF=['spaceship.png','observatory.png','house.png']

folder,=(ROOT/'fmri/subject_data').glob('scan_011_*')
design=[json.loads((folder/f'main_task_session_{s}.json').read_text()) for s in [1,2]]
prob={}
for session in design:
 for block in session:
  for trial in block['trials']:
   b=trial['block_type'];v=[trial[r+'_prob'] for r in ['G','M','S','C']]
   if b in prob:assert prob[b]==v
   prob[b]=v
assert len(prob)==6
sequence=[b['trials'][0]['block_type'] for b in design[0]]
alien_map=[design[0][0]['trials'][0][r]+'.jpeg' for r in ['G','M','S','C']]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'svg.fonttype':'none','pdf.fonttype':42})
fig=plt.figure(figsize=(12,12.75));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1200);ax.set_ylim(1275,0);ax.axis('off')
INK='#243244';GRAY='#667181';LINE='#DCE2E8'
def text(x,y,s,size=13,color=INK,weight='normal',ha='left',va='center',**kw):
 return ax.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va=va,zorder=6,**kw)
def tint(c,a=.09):
 return tuple((1-a)+a*np.array(mcolors.to_rgb(c)))
def box(x,y,w,h,face='white',edge=LINE,r=9,lw=.8):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=face,edgecolor=edge,lw=lw))
SOURCE=ROOT/'papers/hierarchical-goal-selection/GoalSwitching-FMRI/figures/task_fmri.png'
original=Image.open(SOURCE)

CROPS={
 'inventory':(460,375,1075,1185),
 'progress':(1175,400,2635,1170),
 'goal_choice':(980,1480,2670,1835),
 'action_choice':(1295,2200,3095,2585),
 'outcome':(1310,3070,1615,3365),
 'inventory_post':(1830,2910,2425,3695),
 'progress_post':(2510,2920,3995,3695),
 'glass_supplier':(3540,435,4040,725),
 'metal_supplier':(4290,435,4810,725),
 'stone_supplier':(3540,850,4060,1170),
 'concrete_supplier':(4290,850,4835,1170),
 'spaceship.png':(1180,410,1430,650),
 'house.png':(1180,650,1430,890),
 'observatory.png':(1180,900,1430,1150),
}
def icon(name,x,y,w,h=None):
 im=original.crop(CROPS[name]);h=w if h is None else h
 iw,ih=im.size;scale=min(w/iw,h/ih);dw,dh=iw*scale,ih*scale
 ax.imshow(im,extent=(x+(w-dw)/2,x+(w+dw)/2,y+(h+dh)/2,y+(h-dh)/2),zorder=4)
def arrow(x1,y1,x2,y2,c=GRAY,lw=1.2,style='-|>'):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,mutation_scale=12,color=c,lw=lw,zorder=5))
def heading(letter,title,y):
 text(30,y,letter,19,weight='bold');text(62,y,title,17,weight='bold')

heading('A','Within-trial sequence',30)
frames=[('inventory','1  Inventory',35,88,125,165),
        ('progress','2  Goal progress',210,88,275,165),
        ('goal_choice','3  Goal selection',540,88,280,165),
        ('action_choice','4  Action selection',875,88,290,165)]
for key,label,x,y,w,h in frames:
 text(x+w/2,69,label,13,weight='bold',ha='center')
 icon(key,x,y,w,h)
arrow(168,171,201,171)
for x1,x2 in [(493,532),(828,867)]:
 arrow(x1,171,x2,171)
 text((x1+x2)/2,236,'+',18,color=GRAY,ha='center')
 text((x1+x2)/2,262,'0.25–3.5 s',10,color=GRAY,ha='center')

arrow(1020,256,1020,303)
text(1053,279,'+',18,color=GRAY,ha='center')
text(1091,300,'0.25–3.5 s',10,color=GRAY,ha='center')
for key,label,x,w in [('outcome','5  Resource outcome',974,95),
                     ('inventory_post','6  Updated inventory',748,105),
                     ('progress_post','7  Updated goal progress',383,275)]:
 text(x+w/2,326,label,12,weight='bold',ha='center')
 icon(key,x,348,w,137)
arrow(965,414,864,414)
arrow(738,414,669,414)

arrow(372,414,99,414)
arrow(99,414,99,266)
text(230,395,'Next round',11,color=GRAY,ha='center')
text(600,503,'+  Jittered fixation before goal selection, action selection, and outcome',11,color=GRAY,ha='center')

heading('B','Alien suppliers and their resources',543)
for i,(key,label) in enumerate(zip(['glass_supplier','metal_supplier','stone_supplier','concrete_supplier'],RES)):
 x=70+i*292;icon(key,x,567,180,82);text(x+90,663,label,12,ha='center')

heading('C','Six block types: favored goal × rate advantage',706)
text(1164,733,'Resource success probability',11,color=GRAY,ha='right')
for i,(name,c) in enumerate(zip(GOALS,GC)):
 x=32+i*390;box(x,752,356,229)
 ax.add_patch(Rectangle((x+1,753),354,46,facecolor=tint(c,.10),edgecolor='none'))
 text(x+18,776,name+'-favored',13,color=c,weight='bold')
 text(x+179,819,'High',12,weight='bold',ha='center');text(x+285,819,'Low',12,weight='bold',ha='center')
 for r,res in enumerate(RES):
  y=850+r*32;text(x+14,y,res,11)
  for rate in range(2):
   p=prob[i+3*rate][r];xx=x+137+rate*106
   ax.add_patch(Rectangle((xx,y-6),57,12,facecolor='#EEF1F4',edgecolor='none'))
   ax.add_patch(Rectangle((xx,y-6),57*p,12,facecolor=c,alpha=1 if rate==0 else .55,edgecolor='none'))
   text(xx+65,y,f'{p:.1f}',11,color=INK)
text(600,1004,'High: larger advantage over alternatives     •     Low: smaller advantage',12,color=GRAY,ha='center')

heading('D','Block transitions change resource availability',1045)
text(62,1073,'One session shown: 6 blocks in 3 runs',11,color=GRAY)
text(1165,1073,'2 sessions total; block order varies across participants',10,color=GRAY,ha='right')
xxs=[32+i*195 for i in range(6)]
for j,b in enumerate(sequence):
 x=xxs[j];g=b%3;c=GC[g];box(x,1103,163,65,face=tint(c,.09),edge=tint(c,.35))
 ax.add_patch(Rectangle((x+9,1112),3,46,facecolor=c,edgecolor='none'))
 text(x+86,1124,GOALS[g],12,color=c,weight='bold',ha='center')
 text(x+86,1151,'High rate' if b<3 else 'Low rate',11,ha='center')
 if j<5:arrow(x+167,1135,xxs[j+1]-5,1135)
for run in range(3):
 left=xxs[2*run];right=xxs[2*run+1]+163
 ax.plot([left,left,right,right],[1180,1187,1187,1180],color=LINE,lw=1)
 text((left+right)/2,1204,f'Run {run+1}',11,color=GRAY,ha='center')
arrow(58,1238,1143,1238,c='#94A0AB')
text(600,1238,'Inventory carries forward across blocks',12,ha='center',bbox=dict(facecolor='white',edgecolor='none',pad=4))
for ext in ['png','svg','pdf']:fig.savefig(OUT/f'fmri_task_redesigned.{ext}',dpi=200,facecolor='white')
meta=dict(frame_source=str(SOURCE.relative_to(ROOT)),frame_crops=CROPS,
 sequence=sequence,probabilities=prob,resource_order=RES,
 notes='All trial frames, supplier pairs and goal icons are reused from the existing manuscript task_fmri.png. Only layout changes. Block probabilities verified against task designs; example timeline uses participant 11 session 1.')
(OUT/'provenance.json').write_text(json.dumps(meta,indent=2))
print(OUT/'fmri_task_redesigned.png')
