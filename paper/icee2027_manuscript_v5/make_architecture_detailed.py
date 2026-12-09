"""Two-level vector architecture with continuous orthogonal connectors."""
from pathlib import Path as FilePath
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT=FilePath(__file__).resolve().parent
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial"],
 "font.size":7.2,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
 "mathtext.fontset":"dejavusans"})
INK="#263746";BLUE="#4179a0";PURPLE="#8157a1";ORANGE="#b67b27"
fig,ax=plt.subplots(figsize=(7.16,3.66))
ax.set(xlim=(0,16),ylim=(0,8.18));ax.axis("off")
fig.subplots_adjust(left=.003,right=.997,top=.997,bottom=.003)
nodes={};edges=[]

def text(x,y,s,fs=7.2,bold=False,color=INK,ha="center",va="center"):
 return ax.text(x,y,s,fontsize=fs,fontweight="bold" if bold else "normal",
                color=color,ha=ha,va=va,linespacing=1.15,zorder=8)
def box(name,x,y,w,h,label="",fc="white",ec=INK,fs=7.2,bold=False,
        radius=.08,lw=.75,obstacle=True,z=3):
 ax.add_patch(FancyBboxPatch((x,y),w,h,
  boxstyle=f"round,pad=0,rounding_size={radius}",facecolor=fc,edgecolor=ec,
  linewidth=lw,zorder=z))
 if obstacle:nodes[name]={"box":[x,y,w,h]}
 if label:text(x+w/2,y+h/2,label,fs,bold)
 return x,y,w,h
def edge(name,points,color=INK,lw=.9,arrow=True):
 # One continuous path: no default shrink at elbows, no disconnected last segment.
 vertices=np.array(points,dtype=float)
 path=Path(vertices,[Path.MOVETO]+[Path.LINETO]*(len(points)-1))
 patch=FancyArrowPatch(path=path,arrowstyle="-|>" if arrow else "-",
  mutation_scale=6.2,linewidth=lw,color=color,shrinkA=0,shrinkB=0,
  joinstyle="round",capstyle="round",zorder=5)
 ax.add_patch(patch)
 edges.append({"name":name,"points":points,"arrow":arrow})
def dot(x,y,color=INK,r=.035):
 ax.add_patch(Circle((x,y),r,fc=color,ec=color,lw=.5,zorder=6))
def waveform(x,y,w,h,noisy):
 rng=np.random.default_rng(41 if noisy else 57)
 t=np.linspace(0,1,170)
 for j,c in enumerate(["#3d83af","#d19437","#419a77"]):
  wave=.45*np.sin(2*np.pi*(8+3*j)*t)+.18*np.sin(2*np.pi*22*t)
  wave+=rng.normal(0,.55 if noisy else .13,t.size)
  ax.plot(x+t*w,y+h*(.82-.31*j)+wave*h*.115,color=c,lw=.5,zorder=7)

# A: sampling at the signal level.
box("sampling_panel",.04,5.87,15.92,2.25,fc="#f2f6fa",ec="#9aafbd",
    obstacle=False,z=0,lw=.8)
text(.29,7.84,"A   Conditional flow sampling",8.5,True,ha="left")
box("noise",.30,6.62,2.25,.89,fc="#f9eeee",ec="#bc8585")
text(1.425,7.28,r"Gaussian noise $x_0$",7.2,True)
waveform(.47,6.7,1.9,.36,True)
box("state",3.1,6.62,1.72,.89,"Current state\n"+r"$x_k$",fc="white",ec=BLUE,fs=7.4)
box("velocity",5.4,6.62,3.12,.89,
    "Velocity model (panel B)\n"+r"$v_\theta(x_k,k/100,g,s)$",fc="#e5eef8",ec=BLUE,fs=7.3)
box("euler",9.1,6.62,3.2,.89,
    "Euler step\n"+r"$x_{k+1}=x_k+v_\theta/100$",fc="#e6efe1",ec="#719161",fs=7.4)
box("output",13.08,6.62,2.61,.89,fc="#eef6ef",ec="#7c9b81")
text(14.385,7.29,"Synthetic EEG",7.4,True)
waveform(13.31,6.69,2.15,.36,False)
edge("noise_to_state",[(2.55,7.065),(3.1,7.065)])
edge("state_to_velocity",[(4.82,7.065),(5.4,7.065)])
edge("velocity_to_euler",[(8.52,7.065),(9.1,7.065)])
edge("final_output",[(12.3,7.065),(13.08,7.065)])
text(12.69,7.28,r"$k=99$",6.7)
edge("euler_feedback",[(10.7,6.62),(10.7,6.29),(3.96,6.29),(3.96,6.62)])
text(7.33,6.04,r"100 steps; fixed gaze $g$ and identity $s$",7.1)
text(14.385,6.18,"Inverse normalization\n128 channels × 500 samples",6.6)
text(1.425,6.23,r"$x_0\sim\mathcal{N}(0,I)$",7.3)

# B: a single evaluation of v_theta; no sampler feedback inside this panel.
box("model_panel",.04,.05,15.92,5.6,fc="#f6f9f3",ec="#8eaa7d",
    obstacle=False,z=0,lw=.8)
text(.29,5.38,"B   Conditional velocity model",8.5,True,ha="left")
text(8.0,5.38,"128 × 20 tokens  ·  width 192  ·  6 heads",7.1)
# The conditioning inset is a scope legend, not arrows to an empty boundary.
box("conditioning_scope",12.61,.34,3.1,4.66,fc="#f3eff7",ec="#a28caf",
    obstacle=False,z=1)
text(14.16,4.72,"In every axial block",7.5,True,color=PURPLE)
box("time_identity",12.83,3.72,2.66,.70,
    "Time + identity\nFeature-wise modulation",fc="white",ec="#ac97b9",fs=7)
box("gaze",12.83,2.62,2.66,.82,
    "Continuous gaze\nFourier adapter\n+ 6 gaze tokens",fc="white",ec="#ac97b9",fs=7.1)
box("spatial",12.83,1.53,2.66,.82,
    "Spatial attention bias\nElectrode geometry\n+ gaze / identity",fc="white",ec="#ac97b9",fs=7)
text(14.16,.88,"Spectral fusion also\nreads gaze tokens.",6.9,color="#6b5c76")
# Shared FFT features occupy an upper route only.
box("fft",2.29,4.12,2.30,.72,
    "Full-window FFT\n5 bands / channel",fc="#fff2dc",ec=ORANGE,fs=7.2)
edge("state_to_fft",[(1.98,3.02),(1.98,4.48),(2.29,4.48)],ORANGE)
edge("spectral_bus",[(4.59,4.48),(10.2,4.48)],ORANGE,arrow=False)
# Horizontal token stream.
box("input",.30,2.57,1.45,.9,"State "+r"$x_t$"+"\n128 × 500",fc="white",ec=BLUE,fs=7.2)
box("patch",2.21,2.57,1.15,.9,"Patchify\n25 samples",fc="#e5eef8",ec=BLUE,fs=6.7)
xs=[3.75,4.8,5.85,7.75,8.8,9.85];bw=.70
for i,x in enumerate(xs,1):
 lab="Axial\n"+(f"{i}+S" if i in (2,4,6) else str(i))
 box(f"block{i}",x,2.57,bw,.9,lab,fc="#e2edf8",ec=BLUE,fs=7.0)
 if i in (2,4,6):
  ax.plot([x+.05,x+bw-.05],[3.47,3.47],color=ORANGE,lw=2.2,zorder=6)
box("decoder",10.95,2.57,1.30,.9,"Overlap\ndecoder",fc="#e5eef8",ec=BLUE,fs=7.1)
edge("input_to_split",[(1.75,3.02),(1.98,3.02)],arrow=False)
dot(1.98,3.02)
edge("split_to_patch",[(1.98,3.02),(2.21,3.02)])
edge("patch_to_1",[(3.36,3.02),(3.75,3.02)])
edge("block1_to_2",[(4.45,3.02),(4.8,3.02)])
edge("block2_to_3",[(5.5,3.02),(5.85,3.02)])
# Distinct read junction and residual addition after block 3.
edge("block3_to_read_split",[(6.55,3.02),(6.77,3.02)],arrow=False)
dot(6.77,3.02)
edge("residual_bypass",[(6.77,3.02),(7.24,3.02)])
ax.add_patch(Circle((7.36,3.02),.12,fc="#fff7e6",ec=PURPLE,lw=.8,zorder=6))
text(7.36,3.02,"+",8.0,True,color=PURPLE)
edge("sum_to_4",[(7.48,3.02),(7.75,3.02)])
edge("block4_to_5",[(8.45,3.02),(8.8,3.02)])
edge("block5_to_6",[(9.5,3.02),(9.85,3.02)])
edge("block6_to_decoder",[(10.55,3.02),(10.95,3.02)])
for n in [2,4,6]:
 x=xs[n-1]+bw/2
 if n!=6:dot(x,4.48,ORANGE)
 edge(f"fft_to_block{n}",[(x,4.48),(x,3.47)],ORANGE)
text(7.43,4.78,"Shared spectral features",7.1,color=ORANGE)
text(4.08,3.88,"S: spectral fusion",6.9,color=ORANGE)
# Memory route occupies a separate lower lane, with no crossings.
box("memory",5.38,.51,3.03,.86,
    "32 latent tokens, width 128\nRead → process → write",fc="#ece3f4",ec=PURPLE,fs=7.1)
edge("memory_read",[(6.77,3.02),(6.77,1.84),(5.04,1.84),(5.04,.94),(5.38,.94)],PURPLE)
edge("memory_write",[(8.41,.94),(8.73,.94),(8.73,1.84),(7.36,1.84),(7.36,2.90)],PURPLE)
text(5.90,2.08,"Read",7.0,color=PURPLE)
text(8.12,2.08,"Gated write",7.0,color=PURPLE)
text(3.06,1.22,"Memory is recreated\nfor each velocity evaluation.",7.1,color="#62566c")
# Local decoder output; its use in the sampling loop is shown only in panel A.
box("velocity_output",10.73,1.27,1.74,.67,
    r"Velocity $v_\theta$"+"\n128 × 500",fc="white",ec=BLUE,fs=7.1)
edge("decoder_to_velocity",[(11.60,2.57),(11.60,1.94)])
text(11.60,.77,"To Euler step",7.0,color=BLUE)
for ext in ("pdf","svg","png"):
 fig.savefig(ROOT/f"figures/architecture_detailed.{ext}",dpi=420)
(ROOT/"review/architecture_detailed_geometry.json").write_text(json.dumps(
 {"nodes":nodes,"edges":edges,"canvas":[16,8.18],"figure_inches":[7.16,3.66],
 "convention":"Continuous orthogonal edges; filled dots are true branches; + is residual addition. Conditioning is a labeled scope inset."},indent=2),encoding="utf8")
plt.close(fig)
print("Saved two-panel diagram with explicit connectors and geometry metadata.")
