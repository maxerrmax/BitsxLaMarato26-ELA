"""GRU-D amb atenció i model multitasca amb codificador compartit. Sense aturada anticipada a les particions ni a la prova."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from experiments.exp6_data import CACHE, OUT, fp
from experiments.exp4_joint import evaluate
from experiments.exp5_bulbar import BASE

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def history(d, width=10):
    # Finestres d’observacions alineades a la dreta que inclouen la visita actual.
    count = d.groupby('subject_id').cumcount().to_numpy()
    lag = np.arange(width-1, -1, -1)
    idx = np.arange(len(d))[:,None] - lag
    return np.where(count[:,None] >= lag, idx, len(d))


class DecayAttention(nn.Module):
    def __init__(self, features, dim=48):
        super().__init__()
        self.input_rate = nn.Parameter(torch.full((features,), -2.))
        self.hidden_rate = nn.Linear(features, dim)
        self.cell = nn.GRUCell(2*features, dim)
        self.attention = nn.Sequential(nn.Linear(dim, 24), nn.Tanh(), nn.Linear(24,1))
        self.encoder = nn.Sequential(nn.Linear(dim*2+features*2, 96), nn.LayerNorm(96),
                                     nn.SiLU(), nn.Dropout(.2))
        self.hazard = nn.Linear(96, 4)
        self.month = nn.Parameter(torch.zeros(12,4))
        self.aux = nn.Linear(96,6)

    def forward(self, x, mask, days, valid):
        last = torch.zeros_like(x[:,0])
        last_day = torch.zeros_like(last)
        h = x.new_zeros(len(x),self.cell.hidden_size)
        states = []
        for j in range(x.shape[1]):
            day = days[:,j,None]
            delta = (day-last_day).clamp(min=0)/fp.MES
            seen = mask[:,j]
            decay_x = torch.exp(-F.softplus(self.input_rate)*delta)
            decay_h = torch.exp(-F.relu(self.hidden_rate(torch.log1p(delta))))
            filled = torch.where(seen, x[:,j], last*decay_x)
            features = torch.cat([filled,seen.float()],1)
            updated = self.cell(features,h*decay_h)
            h = torch.where(valid[:,j,None],updated,h)
            last_day = torch.where(seen, day, last_day)
            last = torch.where(seen, x[:,j],last)
            states.append(h)
        states = torch.stack(states,1)
        w = self.attention(states).squeeze(-1).masked_fill(~valid,-torch.inf).softmax(1)
        context = (states*w.unsqueeze(-1)).sum(1)
        z = self.encoder(torch.cat([features,h,context],1))
        return self.hazard(z)[:,None,:]+self.month, self.aux(z)


def standardize(raw, train):
    mu, sd = np.nanmean(raw[train],0), np.nanstd(raw[train],0)
    return ((raw-mu)/np.maximum(sd,1e-5)).clip(-5,5), mu, sd


def train_fold(d, aux, fold, multitask):
    torch.manual_seed(42+fold)
    tr = d.fold.to_numpy()!=fold
    assert not set(d.subject_id[tr]) & set(d.subject_id[~tr])
    x, _, _ = standardize(d[BASE].to_numpy('f'),tr)
    x = np.vstack([x,np.full((1,len(BASE)),np.nan,dtype='f')])
    sequence = history(d)
    days = (d.L-d.groupby('subject_id').L.transform('first')).to_numpy('f')
    a, mu, sd = standardize(aux.reshape(len(d),6), tr)
    elapsed = d['T'].to_numpy()[:,None]
    m = np.arange(1,13)
    # Reprodueix l’expansió temporal discreta del model clínic de referència.
    y = np.where(m==np.ceil(elapsed),d.causa.to_numpy()[:,None],0)
    y = np.where(m<=np.ceil(elapsed),y,-100)
    to = lambda v: torch.as_tensor(v,device=DEVICE)
    values, observed = to(np.nan_to_num(x)), to(np.isfinite(x))
    days, seq = to(np.r_[days,np.float32(0)]), to(sequence)
    labels, targets = to(y).long(), to(a)
    def forward(ids):
        idx = seq[ids]
        return model(values[idx],observed[idx],days[idx],idx!=len(d))
    model = DecayAttention(len(BASE)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=14, eta_min=.0004)
    train_ids = to(np.flatnonzero(tr))
    for epoch in range(14):
        model.train()
        for ids in train_ids[torch.randperm(len(train_ids),device=DEVICE)].split(512):
            logits, forecast = forward(ids)
            loss = F.cross_entropy(logits.flatten(0,1),labels[ids].flatten())
            if multitask:
                known = targets[ids].isfinite()
                err = F.smooth_l1_loss(forecast, targets[ids].nan_to_num(),reduction='none')
                loss = loss + .12*(err*known).sum()/known.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        logits, forecast = forward(to(np.flatnonzero(~tr)))
        h = logits.softmax(-1).cpu().numpy().astype(float)
        forecast = forecast.cpu().numpy()*sd+mu
    survival = np.cumprod(np.c_[np.ones(len(h)),h[:,:-1,0]],axis=1)
    h[:,:,0]=0
    return (h*survival[:,:,None]).cumsum(1),forecast.reshape(-1,2,3)


def main():
    print('Device', DEVICE,flush=True)
    rows = []
    for target in ['joint_nec','joint_proc']:
        d = pd.read_pickle(CACHE/(target+'.pkl'))
        aux = np.load(CACHE/(target+'.npy'))
        for fold in range(5):
            valid = d.fold==fold
            for name in ['grud','multitask']:
                p, forecast = train_fold(d,aux,fold,name=='multitask')
                row = dict(target=target,fold=fold,model=name,**evaluate(d[valid],p))
                if name=='multitask':
                    for k,h in enumerate([3,6]):
                        for j,col in enumerate(['Q3_Swallowing','vc_pct','pes_kg']):
                            truth = aux[valid,k,j]
                            current = d.loc[valid,col].to_numpy()
                            ok = np.isfinite(truth) & np.isfinite(current)
                            row[f'mae_{col}_{h}'] = np.mean(abs(truth[ok]-forecast[ok,k,j]))
                            row[f'last_{col}_{h}'] = np.mean(abs(truth[ok]-current[ok]))
                np.save(CACHE/f'{target}_{fold}_{name}.npy', p)
                rows.append(row)
                print(target,fold,name,row['order_auc'],row['ece_nut_6'],flush=True)
                pd.DataFrame(rows).to_csv(OUT/'neural.tsv',sep='\t',index=False)


if __name__ == '__main__':
    main()
