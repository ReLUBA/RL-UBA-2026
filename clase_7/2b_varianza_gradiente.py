# %% Varianza a política FIJA; baseline ajustado con otros episodios
from pathlib import Path
import argparse
import sys
import json
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GAMMA = .99
THETA = np.zeros((5, 2))
THETA[2:4, 0], THETA[2:4, 1] = -2., 2.

def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def episodio(env, rng):
    o, _ = env.reset(seed=int(rng.integers(1 << 31)))
    X, A, R = [], [], []
    while True:
        x = np.append(o, 1.0); a = rng.choice(2, p=softmax(x @ THETA))
        o, r, term, trunc, _ = env.step(a)
        X.append(x); A.append(a); R.append(r)
        if term or trunc:
            break
    G = np.zeros(len(R)); g = 0.
    for t in reversed(range(len(R))):
        g = R[t] + GAMMA * g; G[t] = g
    X = np.array(X)
    S = (X[:, :, None] * (np.eye(2)[A] - softmax(X @ THETA))[:, None, :]).reshape(len(G), -1)
    return X, G, S, trunc

# %% Mismos episodios de evaluación para los tres estimadores (comparación pareada)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--full', action='store_true')
    full = parser.parse_args([] if 'ipykernel' in sys.modules else None).full
    n_fit, n_eval = (300, 2000) if full else (80, 300)
    base = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    if (base / 'experiments/clase7').is_dir():
        base = base / 'experiments/clase7'
    out = base / 'resultados' / ('completa' if full else 'clase')
    out.mkdir(parents=True, exist_ok=True)
    fit_rng, eval_rng = np.random.default_rng(1234), np.random.default_rng(5678)
    env = gym.make('CartPole-v1')
    fit = [episodio(env, fit_rng) for _ in range(n_fit)]
    X, G = np.vstack([e[0] for e in fit]), np.concatenate([e[1] for e in fit])
    w = np.linalg.lstsq(X, G, rcond=None)[0]; b0 = G.mean()
    estim = np.zeros((3, n_eval, 10)); cortes = np.zeros(n_eval, bool)
    for e in range(n_eval):
        x, g, score, cortes[e] = episodio(env, eval_rng)
        for j, b in enumerate([np.zeros(len(g)), np.full(len(g), b0), x @ w]):
            estim[j, e] = ((GAMMA ** np.arange(len(g)) * (g - b))[:, None] * score).sum(0)
    env.close()
    var = estim.var(axis=1, ddof=1).sum(axis=1)  # traza de covarianza por episodio
    medias = estim.mean(axis=1)
    # Diferencia de medias pareada: no afirmar igualdad a partir de un coseno.
    dif = estim - estim[0:1]
    se_dif = dif.std(axis=1, ddof=1) / np.sqrt(n_eval)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    labels = ['sin baseline', 'escalar', 'lineal']
    axs[0].bar(range(3), var / var[0], color=['#2b6cb0', '#dd8452', '#2f855a'])
    axs[0].set(xticks=range(3), xticklabels=labels, ylabel='traza de covarianza relativa')
    for j in [1, 2]:
        axs[1].errorbar(np.arange(10) + (j - 1.5) * .16, dif[j].mean(0),
                        yerr=1.96 * se_dif[j], fmt='o', label=labels[j])
    axs[1].axhline(0, c='k', lw=1); axs[1].legend()
    axs[1].set(xlabel='componente del gradiente', ylabel='diferencia media ± 1,96 SE pareado')
    fig.suptitle(f'Política fija · {n_fit} episodios de ajuste independientes · {n_eval} de evaluación')
    fig.tight_layout(); fig.savefig(out / 'varianza_gradiente.png', dpi=180)
    np.savez_compressed(out / 'varianza_gradiente.npz', estimadores=estim, theta=THETA,
                        w=w, b_escalar=b0, cortes=cortes, se_diferencia=se_dif)
    resumen = dict(semilla_ajuste=1234, semilla_evaluacion=5678, episodios_ajuste=n_fit,
        episodios_evaluacion=n_eval, gamma=GAMMA, horizonte=500,
        cortes_ajuste=sum(int(e[3]) for e in fit), cortes_evaluacion=int(cortes.sum()),
        traza_covarianza=var.tolist(), varianza_relativa=(var / var[0]).tolist(),
        medias=medias.tolist(), diferencia_medias=dif.mean(1).tolist(), se_diferencia=se_dif.tolist())
    (out / 'varianza_gradiente.json').write_text(json.dumps(resumen, indent=2) + '\n')
    print('Varianzas relativas:', var / var[0], '| cortes:', cortes.sum())
