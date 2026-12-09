"""Compact scientific architecture schematic with explicit noncrossing routes."""
from pathlib import Path as FilePath
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Circle
ROOT=FilePath(__file__).resolve().parent
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial"],"font.size":8,
"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none","mathtext.fontset":"dejavusans"})
INK="#304253";BLUE="#447ca4";PURPLE="#83639f"
fig,ax=plt.subplots(figsize=(7.16,3.02))
ax.set(xlim=(0,16),ylim=(0,6.75));ax.axis("off")
fig.subplots_adjust(left=.005,right=.995,top=.99,bottom=.01)
nodes={};edges=[];texts=[]
def text(x,y,label,fs=8,bold=False,color=INK):
 artist=ax.text(x,y,label,ha="center",va="center",fontsize=fs,color=color,
         fontweight="bold" if bold else "normal",linespacing=1.2,zorder=9)
 texts.append((label,artist))
def box(name,x,y,w,h,label="",fc="white",ec=INK,fs=8,bold=False,scope=False,annotation=False):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=.10",
  facecolor=fc,edgecolor=ec,linewidth=.9,zorder=1 if scope else 3))
 if not scope and not annotation:nodes[name]={"box":[x,y,w,h]}
 if label:text(x+w/2,y+h/2,label,fs,bold)
def edge(name,pts,color=INK,arrow=True):
 p=Path(pts,[Path.MOVETO]+[Path.LINETO]*(len(pts)-1))
 ax.add_patch(FancyArrowPatch(path=p,arrowstyle="-|>" if arrow else "-",
  mutation_scale=7,linewidth=1.05,color=color,shrinkA=0,shrinkB=0,
  joinstyle="round",capstyle="round",zorder=5))
 edges.append({"name":name,"points":pts,"arrow":arrow})
def waves(x,y,w,h,noisy):
 rng=np.random.default_rng(41 if noisy else 57);t=np.linspace(0,1,180)
 for j,c in enumerate(["#3d83af","#d19437","#419a77"]):
  yy=.45*np.sin(2*np.pi*(8+3*j)*t)+.18*np.sin(2*np.pi*22*t)
  yy+=rng.normal(0,.55 if noisy else .13,len(t))
  ax.plot(x+w*t,y+h*(.82-.31*j)+yy*h*.115,color=c,lw=.6,zorder=7)
# Separate condition ports retain their distinct meanings.
box("gaze",3.95,5.70,2.55,.75,r"Gaze $g=(x,y)$",fc="#e7f1e3",ec="#789966",bold=True)
box("identity",7.0,5.70,2.55,.75,r"Participant ID $s$",fc="#e5edf8",ec="#7694b2",bold=True)
box("time",10.05,5.70,2.55,.75,r"Flow time $t_k$",fc="#f7e8e4",ec="#b68d7f",bold=True)
# The core annotations describe insertion points, not additional serial stages.
box("model",3.55,2.65,9.30,2.46,fc="#f3f7fb",ec="#92a8b8",scope=True)
text(5.33,4.89,r"Velocity model $v_\theta$",8.4,True)
box("encoding",3.87,2.99,1.85,1.20,fc="white",ec=BLUE)
text(4.795,3.84,"Patch encoding",7.5,True)
text(4.795,3.47,"25 samples\n"+r"$d=192$",7.3)
box("core",6.13,2.94,4.25,1.72,fc="#e5eee0",ec="#7d9a6b")
text(8.255,4.42,"6 axial Transformer blocks",8.0,True)
text(8.255,4.10,"Temporal + channel attention · 6 heads",7.1)
box("spectral_note",6.25,3.06,1.84,.82,"Spectral fusion\nBlocks 2, 4, 6",
    fc="#fbf4e6",ec="#b39b6e",fs=7.05,annotation=True)
box("memory_note",8.21,3.06,2.05,.82,"Latent memory\n32 × 128\nAfter block 3",
    fc="#eee6f5",ec="#a18bb6",fs=7.05,annotation=True)
box("decoder",10.79,3.00,1.75,1.18,"Overlap\ndecoder",fc="white",ec=BLUE,fs=8.0)
edge("gaze_to_core",[(5.225,5.70),(5.225,5.39),(6.68,5.39),(6.68,4.66)],PURPLE)
edge("identity_to_core",[(8.275,5.70),(8.275,4.66)],PURPLE)
edge("time_to_core",[(11.325,5.70),(11.325,5.39),(9.83,5.39),(9.83,4.66)],PURPLE)
# Current normalized state enters the model; the noise is used only initially.
text(1.52,4.30,"Gaussian noise",8.5,True)
box("noise",.28,3.02,2.48,1.11,fc="#fcf4f2",ec="#b78b87")
waves(.47,3.12,2.10,.85,True)
text(1.52,2.73,r"$x_0 \sim \mathcal{N}(0,I)$",7.8)
edge("noise_to_join",[(2.76,3.58),(3.17,3.58)],arrow=False)
ax.add_patch(Circle((3.17,3.58),.04,fc=INK,ec=INK,zorder=7))
edge("join_to_encoding",[(3.17,3.58),(3.87,3.58)])
text(3.38,3.85,r"$x_k$",7.8)
edge("encoding_to_core",[(5.72,3.58),(6.13,3.58)])
edge("core_to_decoder",[(10.38,3.58),(10.79,3.58)])
# Velocity prediction and state integration remain visibly separate.
box("sampler",5.30,.82,5.40,1.03,fc="#e7edf7",ec=BLUE)
text(8.00,1.54,"Euler sampling · 100 steps",8.4,True)
text(8.00,1.13,r"$x_{k+1}=x_k+0.01\,v_k$",8.5)
edge("velocity_to_sampler",[(11.665,3.00),(11.665,2.13),(10.09,2.13),(10.09,1.85)])
text(10.28,2.43,r"$v_k=v_\theta(x_k,t_k,g,s)$",7.6)
edge("sampling_feedback",[(5.30,1.335),(3.17,1.335),(3.17,3.54)])
text(4.23,1.64,r"$t_k=k/100$",7.8)
# The inverse-normalized output is available only after the last Euler step.
text(14.43,2.38,"Synthetic EEG",8.5,True)
box("output",13.18,.94,2.50,1.14,fc="#f0f7ef",ec="#7e9d78")
waves(13.37,1.06,2.12,.87,False)
edge("final_output",[(10.70,1.335),(13.18,1.335)])
text(11.94,1.81,"Final step:\ninverse normalization",7.1)
text(14.43,.50,"128 channels · 500 Hz\n1-second window",7.4)
text(7.85,.32,r"Fixed $(g,s)$; memory is reset at each velocity evaluation.",7.15,color="#687786")
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
text_bounds=[{"label":s,"bounds":a.get_window_extent(renderer).transformed(ax.transData.inverted()).bounds} for s,a in texts]
for ext in ["pdf","svg","png"]:fig.savefig(ROOT/f"figures/architecture.{ext}",dpi=420)
(ROOT/"review/architecture_geometry.json").write_text(json.dumps({"nodes":nodes,"edges":edges,
"text_bounds":text_bounds,"canvas":[16,6.75],"figure_inches":[7.16,3.02],
"convention":"Filled dot denotes current-state feedback junction. Core annotations state insertion points. Waveforms are schematic."},indent=2),encoding="utf8")
plt.close(fig)
print("Saved compact scientific overview PDF/SVG/PNG.")
