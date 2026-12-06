# %% Pasillo corto: política sin memoria, REINFORCE con parámetros fijos por episodio
from pathlib import Path
import argparse
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MAX_PASOS = 1000

def paso(s, a):
    d = 1 if a == 0 else -1  # acción 0 = derecha nominal
    return max(0, s + (-d if s == 1 else d))

def p_derecha(theta):
    e = np.exp(theta - np.max(theta))
    return e[0] / e.sum()

def valor(p):
    """Valor SIN corte artificial; p debe estar estrictamente entre 0 y 1."""
    p = np.asarray(p)
    with np.errstate(divide='ignore', invalid='ignore'):
        return -(4 - 2 * p) / (p * (1 - p))

def episodio(theta, rng, max_pasos=MAX_PASOS):
    p = p_derecha(theta)
    acciones = np.where(rng.random(max_pasos) < p, 0, 1)
    s = 0
    for t, a in enumerate(acciones):
        s = paso(s, a)
        if s == 3:
            return acciones[:t + 1], False
    return acciones, True

# %% Un episodio, una actualización del actor; baseline del episodio anterior
# Cortar y poner cola cero optimiza E[-min(T, MAX_PASOS)], no E[-T].
def correr(seed, alpha, alpha_w, n_ep):
    rng = np.random.default_rng(seed)
    theta = np.array([np.log(0.05 / 0.95), 0.0])
    w = 0.0
    ret, probs, cortes = np.zeros(n_ep), np.zeros(n_ep + 1), np.zeros(n_ep, bool)
    probs[0] = p_derecha(theta)
    for e in range(n_ep):
        a, cortes[e] = episodio(theta, rng)
        G = -np.arange(len(a), 0, -1, dtype=float)  # gamma = 1
        score0 = (a == 0) - probs[e]
        d = G - (w if alpha_w else 0.0)
        grad0 = np.dot(d, score0)
        theta += alpha * np.array([grad0, -grad0])
        if alpha_w:
            w += alpha_w * (G.mean() - w)  # después de usar el baseline viejo
        ret[e], probs[e + 1] = -len(a), p_derecha(theta)
    return ret, probs, cortes

# %% Configuración breve por defecto; --full regenera las figuras de la clase
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    full = parser.parse_args([] if 'ipykernel' in sys.modules else None).full
    n_runs, n_ep = (100, 1000) if full else (8, 200)
    base = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    if (base / 'experiments/clase7').is_dir():
        base = base / 'experiments/clase7'
    out = base / 'resultados' / ('completa' if full else 'clase')
    out.mkdir(parents=True, exist_ok=True)
    configs = [('sin baseline, paso chico', 2**-13, 0),
               ('sin baseline, paso grande', 2**-9, 0),
               ('baseline escalar, paso grande', 2**-9, 2**-6)]
    arrays, resumen = {}, {'semillas': list(range(n_runs)), 'episodios': n_ep,
                          'max_pasos': MAX_PASOS, 'gamma': 1, 'configuraciones': {}}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for j, (label, alpha, aw) in enumerate(configs):
        resultados = [correr(s, alpha, aw, n_ep) for s in range(n_runs)]
        r, p, c = (np.stack([x[k] for x in resultados]) for k in range(3))
        arrays.update({f'retorno_{j}': r, f'p_{j}': p, f'cortes_{j}': c})
        q1, med, q3 = np.percentile(r, [25, 50, 75], axis=0)
        axs[0].plot(np.arange(1, n_ep + 1), med, label=label)
        axs[0].fill_between(np.arange(1, n_ep + 1), q1, q3, alpha=.18)
        q1, med, q3 = np.percentile(p, [25, 50, 75], axis=0)
        axs[1].plot(med); axs[1].fill_between(range(n_ep + 1), q1, q3, alpha=.18)
        final = r[:, -min(100, n_ep):].mean(axis=1)
        resumen['configuraciones'][label] = dict(alpha=alpha, alpha_w=aw,
            retorno_final_media=float(final.mean()), retorno_final_sd=float(final.std(ddof=1)),
            p_final_mediana=float(np.median(p[:, -1])), cortes=int(c.sum()),
            episodios_totales=int(c.size), transiciones=int(-r.sum()), corridas_con_cortes=int(c.any(axis=1).sum()))
    p_opt = 2 - np.sqrt(2)
    axs[0].set(yscale='symlog', xlabel='episodio', ylabel='retorno observado (mediana e IQR)', ylim=(-1100, -2))
    axs[0].set_yscale('symlog', linthresh=20)
    axs[0].legend(fontsize=9, loc='lower right')
    axs[1].axhline(p_opt, ls='--', c='k', label='óptimo sin corte')
    axs[1].set(xlabel='actualizaciones', ylabel='p(derecha), mediana e IQR', ylim=(0, 1))
    axs[1].legend(fontsize=9)
    pp = np.linspace(.01, .99, 500)
    axs[2].plot(pp, valor(pp), c='#2b6cb0'); axs[2].scatter([p_opt], [valor(p_opt)], c='k')
    axs[2].set(xlabel='p(derecha)', ylabel='valor esperado analítico SIN corte', ylim=(-150, 0))
    axs[2].annotate(f'p* = {p_opt:.3f}\nv(p*) = {valor(p_opt):.2f}', (.42, -37))
    fig.suptitle(f'Pasillo corto · {n_runs} semillas · corte a {MAX_PASOS} pasos · resultados propios')
    fig.tight_layout(); fig.savefig(out / 'pasillo_corto.png', dpi=180)
    np.savez_compressed(out / 'pasillo_corto.npz', **arrays)
    (out / 'pasillo_corto.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(resumen, indent=2, ensure_ascii=False))
