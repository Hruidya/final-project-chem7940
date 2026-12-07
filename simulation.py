"""One-dimensional rotating-frame Bloch advection solver (SI units)."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Config:
    length: float = .020
    nz: int = 201
    duration: float = .005
    dt: float = 1e-6
    gamma: float = 2*np.pi*42.57747892e6 # rad/s/T
    gradient: float = .002 # T/m; reconstructed assumption
    amplitude: float = .1750e-4 # 0.1750 gauss
    bandwidth: float = 500. # Hz
    T1: float = np.inf
    T2: float = np.inf
    detuning: float = 0. # +/- Hz across domain
    rf_offset: float = 0. # Hz
    chirp: float = 0. # Hz/s
    complex_rf: bool = False

def rf(t, c):
    # sinc(x) here means sin(x)/x; NumPy uses sin(pi*x)/(pi*x).
    u = t/c.duration
    envelope = c.amplitude*np.sinc(2*c.bandwidth*(t-c.duration/2))*(.42-.5*np.cos(2*np.pi*u)+.08*np.cos(4*np.pi*u))
    phase = 2*np.pi*c.rf_offset*t + np.pi*c.chirp*(t-c.duration/2)**2
    return envelope*np.exp(1j*phase)

def simulate(velocity, c=None, history=False):
    c = c or Config()
    z = np.linspace(-c.length/2,c.length/2,c.nz)
    dz = z[1]-z[0]
    n = int(np.ceil(c.duration/c.dt)); dt = c.duration/n
    if abs(velocity)*dt/dz > 1: raise ValueError('Upwind CFL condition violated: reduce dt.')
    M = np.zeros((c.nz,3)); M[:,2] = 1
    equilibrium = np.array([0.,0.,1.])
    B = np.zeros_like(M)
    B[:,2] = c.gradient*z + 2*np.pi*np.linspace(-c.detuning,c.detuning,c.nz)/c.gamma
    times = [0.]; snapshots = [M.copy()] if history else None
    for k in range(n):
        b = rf(k*dt,c)
        B[:,0] = b.real; B[:,1] = b.imag if c.complex_rf else 0.
        rhs = c.gamma*np.cross(M,B)
        rhs[:,:2] -= M[:,:2]/c.T2
        rhs[:,2] -= (M[:,2]-1)/c.T1
        if velocity > 0:
            rhs[1:] -= velocity*(M[1:]-M[:-1])/dz
        elif velocity < 0:
            rhs[:-1] -= velocity*(M[1:]-M[:-1])/dz
        new = M + dt*rhs
        if velocity > 0: new[0] = equilibrium
        elif velocity < 0: new[-1] = equilibrium
        M = new
        if history and ((k+1)%max(1,n//200)==0 or k+1==n):
            times.append((k+1)*dt); snapshots.append(M.copy())
    return z,M,np.array(times),np.array(snapshots) if history else None
