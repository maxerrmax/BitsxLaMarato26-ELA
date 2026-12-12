"""Ajust de transicions amb prediccions internes fora de mostra."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit


def observacions(v):
    """Files de cada mes complet o amb esdeveniment, fins al primer o segon canvi."""
    mesos = np.arange(1, 13)
    for inici, final, estat, causa in [
        (np.zeros(len(v)), v['T'], np.zeros(len(v), int), v.causa),
        (v['T'], v.after, v.causa, v['next']),
    ]:
        tipus = np.asarray(causa, int)
        fi = np.where(tipus > 0, np.ceil(final), np.floor(final))
        i, j = np.nonzero((mesos > np.ceil(np.asarray(inici))[:, None]) & (mesos <= fi[:, None]))
        y = np.where(j + 1 == fi[i], tipus[i], 0)
        yield (np.asarray(estat, int)[i], i, j), y


def perdua(v, h):
    totals = np.zeros(len(v))
    n = np.zeros(len(v))
    for idx, y in observacions(v):
        prob = h[(*idx, y)]
        assert np.all(prob > 0)
        np.add.at(totals, idx[1], -np.log(prob))
        np.add.at(n, idx[1], 1)
    return totals, n


def variables(v):
    # Escales fixes. El zero representa el centre de cada variable.
    x = v[['edat', 'bulbar3', 'Q3_Swallowing', 'fvc_pct']].to_numpy(float)
    z = (x - [60, 9, 3, 80]) / [12, 3, 1, 25]
    return np.column_stack([np.ones(len(v)), np.nan_to_num(z).clip(-3, 3)])


def correccio(g, canvi):
    # La permanència és la categoria de referència. Es conserven els zeros estructurals.
    ajust = g.copy()
    ajust[..., 1:] *= np.exp(canvi)
    return ajust / ajust.sum(axis=-1, keepdims=True)


def ajusta(v, general, expert):
    blocs = list(observacions(v))
    idx = tuple(np.concatenate(cols) for cols in zip(*(i for i, _ in blocs)))
    y = np.concatenate([y for _, y in blocs])
    g, e = general[idx], expert[idx]
    files = np.arange(len(y))
    pg, pe = g[files, y], e[files, y]
    x = variables(v)[idx[1]]

    def cost(p):
        return -np.log(p).sum()

    def optimitza(funcio, mida):
        res = minimize(funcio, np.zeros(mida), jac=True, method='L-BFGS-B')
        if not res.success:
            raise RuntimeError(res.message)
        return res.x

    def porta(beta):
        w = expit(x @ beta)
        p = (1-w)*pg + w*pe
        penalty = 5
        grad = x.T @ ((pg-pe)*w*(1-w)/p) + penalty*beta
        return cost(p) + penalty/2*(beta @ beta), grad

    def residual(beta, disseny, penalty):
        logits = disseny @ beta.reshape(-1, 3)
        p = correccio(g, logits)
        err = p.copy()
        err[files, y] -= 1
        grad = (disseny.T @ err[:, 1:]).ravel() + penalty*beta
        return cost(p[files, y]) + penalty/2*(beta @ beta), grad

    def barreja(w):
        return cost((1-w)*pg + w*pe)

    fix = minimize_scalar(barreja, bounds=(0, 1), method='bounded')
    assert fix.success
    return dict(conjunt=optimitza(lambda b: residual(b, x[:, :1], 1), 3),
                fix=min([0., fix.x, 1.], key=barreja),
                residual=optimitza(lambda b: residual(b, x, 20), x.shape[1]*3),
                adaptatiu=optimitza(porta, x.shape[1]))


def aplica(v, g, e, params):
    x = variables(v)
    w = expit(x @ params['adaptatiu'])[None, :, None, None]
    fix = params['fix']
    canvi = x @ params['residual'].reshape(-1, 3)
    return dict(base=g, conjunt=correccio(g, params['conjunt']),
                fix=(1-fix)*g + fix*e,
                residual=correccio(g, canvi[None, :, None, :]),
                adaptatiu=(1-w)*g + w*e)
