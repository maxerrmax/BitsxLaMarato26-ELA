import numpy as np
import pandas as pd


def propagate(h):
    # h[estat, pacient, mes, esdeveniment] amb 0=permanència, 1=nutrició, 2=respiració, 3=mort.
    n = h.shape[1]
    mass = np.zeros((n,5))
    mass[:,0] = 1
    first = np.zeros((n,12,4))
    both = np.zeros((n,12))
    # Primer moment del temps d’espera en cada estat amb un sol esdeveniment.
    age_mass = np.zeros((n,2))
    gap_mass = np.zeros(n)
    for j in range(12):
        age_mass += mass[:,1:3]
        gap_mass += age_mass[:,0]*h[1,:,j,2] + age_mass[:,1]*h[2,:,j,1]
        age_mass *= h[1:3,:,j,0].T
        flows = mass[:,:3,None] * h[:,:,j].transpose(1,0,2)
        first[:,j,1:] = flows[:,0,1:]
        mass[:,0] = flows[:,0,0]
        mass[:,1] = flows[:,0,1]+flows[:,1,0]
        mass[:,2] = flows[:,0,2]+flows[:,2,0]
        mass[:,3] += flows[:,1,2]+flows[:,2,1]
        mass[:,4] += flows[:,:,3].sum(1)
        both[:,j] = mass[:,3]
        np.testing.assert_allclose(mass.sum(1), 1, atol=1e-6)
    return first.cumsum(axis=1), both, gap_mass/np.maximum(both[:,-1],1e-12)


def predict_states(model, v, features):
    x = pd.concat([v[features]]*12, ignore_index=True)
    x['mes'] = np.repeat(np.arange(1,13), len(v))
    hazards = []
    for state in range(3):
        x['state'] = state
        p = model.predict_proba(x).astype(float)
        if state:
            p[:,state] = 0
        p /= p.sum(axis=1, keepdims=True)
        hazards.append(p.reshape(12,len(v),4).transpose(1,0,2))
    return propagate(np.array(hazards))
