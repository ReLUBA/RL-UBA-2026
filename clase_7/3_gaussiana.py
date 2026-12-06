# %% Acción real en un problema de un paso: a*(s) = 2s + 0,5; r = -(a-a*)²
from pathlib import Path
import argparse
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def objetivo(theta, eta):
    # Esperanza EXACTA con s uniforme en [-1,1] y sigma = exp(eta)
    return -((theta[0] - 2)**2 / 3 + (theta[1] - .5)**2 + np.exp(2 * eta))

def correr(seed, n_iter, batch=32, alpha=.02):
    rng = np.random.default_rng(seed)
    theta, eta, b = np.zeros(2), 0., 0.
    hist = np.zeros((n_iter + 1, 4))
    hist[0] = [*theta, np.exp(eta), objetivo(theta, eta)]
    for it in range(n_iter):
        s = rng.uniform(-1, 1, batch); x = np.column_stack([s, np.ones(batch)])
        sig = np.exp(eta); mu = x @ theta; a = rng.normal(mu, sig)
        r = -(a - (2 * s + .5))**2
        d = r - b                 # baseline de lotes anteriores
        score_mu = (a - mu) / sig**2
        score_eta = (a - mu)**2 / sig**2 - 1
        grad_theta = x.T @ (d * score_mu) / batch
        grad_eta = np.mean(d * score_eta)
        theta += alpha * grad_theta; eta += alpha * grad_eta
        b += .1 * (r.mean() - b)  # ajustar después de usarlo
        hist[it + 1] = [*theta, np.exp(eta), objetivo(theta, eta)]
    return hist

# %% Todas las semillas; snapshot prefijado de semilla 0, sin selección posterior
if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--full', action='store_true')
    full = parser.parse_args([] if 'ipykernel' in sys.modules else None).full
    n_runs, n_iter = (20, 400) if full else (3, 100)
    base = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    if (base / 'experiments/clase7').is_dir():
        base = base / 'experiments/clase7'
    out = base / 'resultados' / ('completa' if full else 'clase')
    out.mkdir(parents=True, exist_ok=True)
    hist = np.array([correr(s, n_iter) for s in range(n_runs)])
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
    rng = np.random.default_rng(999); ss = np.linspace(-1, 1, 100)
    for ax, it in zip(axs[:2], [0, n_iter]):
        th, sg = hist[0, it, :2], hist[0, it, 2]
        s = rng.uniform(-1, 1, 200)
        ax.scatter(s, rng.normal(th[0] * s + th[1], sg), s=9, alpha=.35)
        ax.plot(ss, th[0] * ss + th[1], label='μ(s)'); ax.plot(ss, 2 * ss + .5, 'k--', label='a*(s)')
        ax.set(title=f'Semilla 0 · iteración {it} · σ={sg:.2f}', xlabel='estado s', ylabel='acción a', ylim=(-4, 4))
        ax.legend(fontsize=10)
    for k, label in enumerate(['θ₀ (objetivo 2)', 'θ₁ (objetivo 0,5)', 'σ']):
        q1, med, q3 = np.percentile(hist[:, :, k], [25, 50, 75], axis=0)
        axs[2].plot(med, label=label); axs[2].fill_between(range(n_iter + 1), q1, q3, alpha=.2)
    axs[2].set(xlabel='actualizaciones', title=f'Mediana e IQR · {n_runs} semillas'); axs[2].legend(fontsize=10)
    fig.tight_layout(); fig.savefig(out / 'gaussiana.png', dpi=180)
    np.savez_compressed(out / 'gaussiana.npz', historia=hist)
    resumen = dict(semillas=list(range(n_runs)), iteraciones=n_iter, batch=32, alpha=.02,
        episodios_por_corrida=n_iter * 32, cortes=0,
        final_media=hist[:, -1].mean(0).tolist(), final_sd=hist[:, -1].std(0, ddof=1).tolist(),
        columnas=['theta_0', 'theta_1', 'sigma', 'J_analitico'])
    (out / 'gaussiana.json').write_text(json.dumps(resumen, indent=2) + '\n')
    print(json.dumps(resumen, indent=2))
