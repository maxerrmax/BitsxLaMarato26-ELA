"""Combina riscos mensuals competitius en una partició de calibratge amb pacients diferents."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


def hazards(cif):
    # Recupera les probabilitats mensuals condicionals a partir de les incidències acumulades.
    previous = np.zeros_like(cif)
    previous[:, 1:] = cif[:, :-1]
    h = (cif - previous) / np.maximum(1 - previous.sum(axis=2, keepdims=True), 1e-12)
    h[:, :, 0] = 1 - h[:, :, 1:].sum(axis=2)
    return np.clip(h, 1e-12, 1)


def combine(cal, predictions):
    """Les files de calibratge precedeixen les d’avaluació. No es fan servir etiquetes d’avaluació."""
    stack = np.stack([hazards(c) for c in predictions.values()])
    n = len(cal)
    times = cal['T'].to_numpy()[:, None]
    causes = cal.causa.to_numpy()[:, None]
    months = np.arange(1, stack.shape[2]+1)
    # Exclou els mesos parcials amb censura per la dreta de la versemblança del calibratge.
    event = (causes > 0) & (np.ceil(times) == months)
    keep = (months <= times) | event
    y = np.where(event, causes, 0)[keep]
    x = stack[:, :n][:, keep]

    def predict(data, params):
        w = softmax(params[:-3])
        mix = np.einsum('m,m...->...', w, data)
        mix[..., 1:] *= np.exp(params[-3:])
        return mix / mix.sum(axis=-1, keepdims=True)

    def loss(params):
        p = predict(x, params)
        return -np.log(p[np.arange(len(y)), y]).sum() + np.sum(params**2)

    fit = minimize(loss, np.zeros(len(stack)+3), method='L-BFGS-B', bounds=[(-5, 5)]*(len(stack)+3))
    if not fit.success:
        raise RuntimeError(fit.message)
    p = predict(stack[:, n:], fit.x)
    survival = np.ones_like(p[:, :, 0])
    survival[:, 1:] = np.cumprod(p[:, :-1, 0], axis=1)
    p[:, :, 0] = 0
    return np.cumsum(survival[:, :, None] * p, axis=1), softmax(fit.x[:-3])
