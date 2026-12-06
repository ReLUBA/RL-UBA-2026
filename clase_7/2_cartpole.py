# %% CartPole: REINFORCE softmax lineal; objetivo descontado y puntaje separado
from pathlib import Path
import argparse
import sys
import json
import numpy as np
import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GAMMA = 0.99

def feats(o):
    return np.append(o, 1.0)

def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def retornos(r):
    G = np.zeros(len(r)); g = 0.0
    for t in reversed(range(len(r))):
        g = r[t] + GAMMA * g; G[t] = g
    return G

# %% Mantener theta y w fijos hasta acumular TODO el gradiente del episodio
# El horizonte de 500 pasos es parte del objetivo de esta demo: cola cero.
def correr(seed, baseline, n_ep, alpha=3e-4, alpha_w=.03):
    rng = np.random.default_rng(seed)
    env = gym.make('CartPole-v1')
    theta, w = np.zeros((5, 2)), np.zeros(5)
    puntajes, objetivos, cortes = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep, bool)
    for e in range(n_ep):
        o, _ = env.reset(seed=int(rng.integers(1 << 31)))
        X, A, R, P = [], [], [], []
        while True:
            x = feats(o); pi = softmax(x @ theta); a = rng.choice(2, p=pi)
            o, r, term, trunc, _ = env.step(a)
            X.append(x); A.append(a); R.append(r); P.append(pi)
            if term or trunc:
                break
        X, P = np.array(X), np.array(P)
        G = retornos(R); pesos = GAMMA ** np.arange(len(G))
        XB = X.copy() if baseline == 'lineal' else np.tile([0., 0., 0., 0., 1.], (len(G), 1))
        b = XB @ w if baseline else np.zeros(len(G))
        d = G - b                         # evaluar ANTES de ajustar w
        residual = np.eye(2)[A] - P       # probabilidades que generaron los datos
        grad = X.T @ ((pesos * d)[:, None] * residual)
        theta += alpha * grad            # una sola actualización del actor
        if baseline:
            w += alpha_w * XB.T @ d / len(G)
        puntajes[e], objetivos[e], cortes[e] = sum(R), G[0], trunc
    env.close()
    return puntajes, objetivos, cortes, theta

# %% Semillas prefijadas; bandas = dispersión entre corridas, no IC de episodios
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true')
    full = parser.parse_args([] if 'ipykernel' in sys.modules else None).full
    n_runs, n_ep = (20, 600) if full else (3, 150)
    base = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    if (base / 'experiments/clase7').is_dir():
        base = base / 'experiments/clase7'
    out = base / 'resultados' / ('completa' if full else 'clase')
    out.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    datos = {}; resumen = dict(semillas=list(range(n_runs)), episodios=n_ep, gamma=GAMMA,
        horizonte=500, alpha=3e-4, alpha_w=.03, gymnasium=gym.__version__, configuraciones={})
    for j, bl in enumerate([None, 'escalar', 'lineal']):
        label = 'sin baseline' if bl is None else f'baseline {bl}'
        res = [correr(s, bl, n_ep) for s in range(n_runs)]
        r, g, c, th = (np.stack([x[k] for x in res]) for k in range(4))
        datos.update({f'puntaje_{j}': r, f'G0_{j}': g, f'cortes_{j}': c, f'theta_{j}': th})
        for ax, v in zip(axs, [r, g]):
            k = 10
            suav = np.array([np.convolve(row, np.ones(k) / k, mode='valid') for row in v])
            q1, med, q3 = np.percentile(suav, [25, 50, 75], axis=0)
            ax.plot(np.arange(k, n_ep + 1), med, label=label)
            ax.fill_between(np.arange(k, n_ep + 1), q1, q3, alpha=.2)
        final = r[:, -50:].mean(1)
        resumen['configuraciones'][label] = dict(puntaje_final_media=float(final.mean()),
            puntaje_final_sd=float(final.std(ddof=1)), G0_final_media=float(g[:, -50:].mean()),
            cortes=int(c.sum()), episodios_totales=int(c.size), transiciones=int(r.sum()))
    axs[0].set(ylabel='puntaje: suma de recompensas', ylim=(0, 510))
    axs[1].set(ylabel='retorno descontado G₀ (γ = 0,99)', ylim=(0, 100))
    for ax in axs:
        ax.set_xlabel('episodio'); ax.legend(fontsize=10)
    fig.suptitle(f'CartPole · {n_runs} semillas · mediana e IQR · promedio móvil de 10 episodios')
    fig.tight_layout(); fig.savefig(out / 'cartpole.png', dpi=180)
    np.savez_compressed(out / 'cartpole.npz', **datos)
    (out / 'cartpole.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
