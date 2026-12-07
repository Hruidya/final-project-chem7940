"""Generate profiles, RF waveform, CSV data and optional Bloch-vector GIF."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from simulation import Config, simulate, rf

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',choices=['1','2','both'],default='both')
    p.add_argument('--gradient',type=float,default=.002,help='T/m')
    p.add_argument('--chirp',type=float,default=100000,help='Hz/s, version 2')
    p.add_argument('--offset',type=float,default=0,help='Hz, version 2')
    p.add_argument('--dt',type=float,default=1e-6)
    p.add_argument('--complex-rf',action='store_true',help='Use both RF quadratures rather than slide real-only implementation')
    p.add_argument('--animate',action='store_true')
    p.add_argument('--out',type=Path,default=Path('outputs'))
    a=p.parse_args()
    for version in (['1','2'] if a.version=='both' else [a.version]):
        out=a.out/f'version_{version}'; out.mkdir(parents=True,exist_ok=True)
        c=Config(gradient=a.gradient,dt=a.dt,detuning=50 if version=='2' else 0,chirp=a.chirp if version=='2' else 0,rf_offset=a.offset if version=='2' else 0,complex_rf=a.complex_rf)
        velocities=[0,20,40,60,80] if version=='1' else [20,40,60,80]
        profiles=[]
        for v in velocities:
            z,M,t,H=simulate(v/100,c,history=a.animate and v==20)
            profiles.append(M)
            np.savetxt(out/f'profile_{v}cms.csv',np.column_stack([z*1000,M]),delimiter=',',header='z_mm,Mx,My,Mz',comments='')
            if H is not None:
                trajectory=H[:,c.nz//2,:]
                fig=plt.figure(); ax=fig.add_subplot(projection='3d'); ax.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),zlim=(-1.1,1.1),xlabel='Mx',ylabel='My',zlabel='Mz')
                def update(i):
                    ax.clear(); ax.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),zlim=(-1.1,1.1),xlabel='Mx',ylabel='My',zlabel='Mz',title=f'Fixed voxel at z=0; {t[i]*1000:.2f} ms')
                    ax.plot(*trajectory[:i+1].T); ax.quiver(0,0,0,*trajectory[i],color='red')
                FuncAnimation(fig,update,frames=range(0,len(t),4)).save(out/'bloch_vector.gif',writer=PillowWriter(fps=15)); plt.close(fig)
        for j,name in [(0,'Mx'),(1,'My'),(2,'Mz')]:
            fig,ax=plt.subplots(figsize=(9,4.5))
            for v,M in zip(velocities,profiles): ax.plot(z*1000,M[:,j],label=f'{v} cm/s')
            ax.set(xlabel='z (mm)',ylabel=name,title=f'{name} profile after RF pulse'); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{name}.png',dpi=160); plt.close(fig)
        t=np.linspace(0,c.duration,1001); b=rf(t,c)
        fig,ax=plt.subplots(); ax.plot(t*1000,b.real*1e4,label='Bx');
        if c.complex_rf: ax.plot(t*1000,b.imag*1e4,label='By')
        ax.set(xlabel='Time (ms)',ylabel='RF field (G)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'rf_pulse.png',dpi=160); plt.close(fig)
        import json
        from dataclasses import asdict
        (out/'parameters.json').write_text(json.dumps({k:('infinity' if isinstance(v,float) and np.isinf(v) else v) for k,v in asdict(c).items()},indent=2))
        print(f'Version {version}: {out}')
if __name__=='__main__': main()
