# %% Clase 10 · práctica — PPO mínimo en CartPole (JAX): GAE + ratio con clip + K épocas
# Algoritmo 1 del paper (Schulman et al. 2017) con GAE, sin entropía y con dos redes separadas.
# Demo para ver la forma de las curvas, no un benchmark: pocas semillas.
import pathlib
import time
import numpy as np
import gymnasium as gym
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

FIGS = pathlib.Path.cwd() / "figs"   # correr desde clase_10/practica/ (no __file__: falla celda por celda en Hydrogen)
FIGS.mkdir(exist_ok=True)


def guardar(fig, nombre):
    """Guarda la figura en figs/ y la vuelve a abrir desde el archivo, para ver lo que quedó guardado."""
    ruta = FIGS / nombre
    fig.savefig(ruta, dpi=130, bbox_inches="tight")
    print("guardada:", ruta)
    plt.figure(figsize=fig.get_size_inches())
    plt.imshow(plt.imread(ruta))
    plt.axis("off")
    plt.show()


# %% 1. Las redes: el actor da logits de π_θ(·|s) y el crítico da v_φ(s)
def iniciar(key, tamanos, ultima=1.0):
    params = []
    capas = list(zip(tamanos[:-1], tamanos[1:]))
    for i, (k, (n_in, n_out)) in enumerate(zip(jax.random.split(key, len(capas)), capas)):
        escala = ultima if i == len(capas) - 1 else jnp.sqrt(2.0)
        params.append((jax.random.normal(k, (n_in, n_out)) * escala / jnp.sqrt(n_in), jnp.zeros(n_out)))
    return params


def mlp(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = params[-1]
    return x @ W + b


def logits_actor(params, obs):
    return mlp(params["actor"], obs)


def valor(params, obs):
    return mlp(params["critico"], obs)[..., 0]


@jax.jit
def actuar(params, obs, key):
    logits = logits_actor(params, obs)
    a = jax.random.categorical(key, logits)
    logp = jax.nn.log_softmax(logits)[jnp.arange(obs.shape[0]), a]
    return a, logp, valor(params, obs)


# %% 2. Ventaja: error TD y GAE hacia atrás
GAMMA = 0.99
LAMBDA = 0.95


def gae(r, v, v_ult, d):
    """r, v, d: (T, N). v_ult: (N,) = v_φ(s_T). d[t] = 1 si el episodio terminó en el paso t.
    δ_t = r_{t+1} + γ(1-d_t) v(s_{t+1}) - v(s_t);  Â_t = δ_t + γλ(1-d_t) Â_{t+1};  objetivo del crítico y_t = Â_t + v(s_t)."""
    T = len(r)
    adv, ult = np.zeros_like(r), 0.0
    for t in reversed(range(T)):
        v_sig = v_ult if t == T - 1 else v[t + 1]
        delta = r[t] + GAMMA * (1 - d[t]) * v_sig - v[t]
        ult = delta + GAMMA * LAMBDA * (1 - d[t]) * ult
        adv[t] = ult
    return adv, adv + v


# %% 3. Pérdida con clip: ratio, min y clip
C1 = 0.5


def log_pi(params, obs, a):
    return jax.nn.log_softmax(logits_actor(params, obs))[jnp.arange(len(a)), a]


def perdida(params, obs, a, logp_old, adv, y, eps):
    rho = jnp.exp(log_pi(params, obs, a) - logp_old)
    banda = jnp.clip(rho, 1 - eps, 1 + eps)
    l_clip = jnp.mean(jnp.minimum(rho * adv, banda * adv))
    l_v = jnp.mean((valor(params, obs) - y) ** 2)
    kl = jnp.mean((rho - 1) - jnp.log(rho))           # KL aprox. (k3), para monitorear
    recortados = jnp.mean(jnp.abs(rho - 1) > eps)     # fracción fuera de la banda
    return -l_clip + C1 * l_v, (kl, recortados)


# eps = jnp.inf deja el clip sin efecto: min(ρÂ, ρÂ) = ρÂ, es decir, el surrogate sin clip.

# %% 4. Paso de actualización: Adam sobre -L^CLIP + c1 L^V (una sola vez por minibatch)
LR = 3e-4


@jax.jit
def paso_adam(params, m, v, t, lote, eps, b1=0.9, b2=0.999):
    (_, (kl, recortados)), grad = jax.value_and_grad(perdida, has_aux=True)(params, *lote, eps)
    leaves, _ = jax.tree_util.tree_flatten(grad)
    norma = jnp.sqrt(sum(jnp.sum(g ** 2) for g in leaves))
    grad = jax.tree_util.tree_map(lambda g: g * jnp.minimum(1.0, 0.5 / (norma + 1e-6)), grad)   # recorte de gradiente
    t = t + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, m, grad)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g ** 2, v, grad)
    params = jax.tree_util.tree_map(
        lambda p, m, v: p - LR * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + 1e-8), params, m, v)
    return params, m, v, t, kl, recortados


# %% 5. El loop de PPO: rollout N×T con π_old fija, GAE, y K épocas de minibatches sobre ese mismo lote
N, T, MINIBATCH = 8, 128, 256


def entrenar(K=4, eps=0.2, iteraciones=150, semilla=0):
    rng = np.random.default_rng(semilla)
    key = jax.random.PRNGKey(semilla)
    k1, k2, key = jax.random.split(key, 3)
    params = {"actor": iniciar(k1, [4, 64, 64, 2], ultima=0.01), "critico": iniciar(k2, [4, 64, 64, 1])}
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    t_adam = 0
    envs = [gym.make("CartPole-v1") for _ in range(N)]
    obs = np.stack([e.reset(seed=semilla * 100 + i)[0] for i, e in enumerate(envs)]).astype(np.float32)
    ret_ep, retornos, kls, clips = np.zeros(N), [], [], []
    for it in range(iteraciones):
        S, A, LP, V, R, D = (np.zeros((T, N) + f, np.float32) for f in [(4,), (), (), (), (), ()])
        A = A.astype(np.int32)
        for t in range(T):                                                   # rollout con π_old fija
            key, sub = jax.random.split(key)
            a, logp, val = actuar(params, jnp.asarray(obs), sub)
            S[t], A[t], LP[t], V[t] = obs, np.asarray(a), np.asarray(logp), np.asarray(val)
            for i, e in enumerate(envs):
                o, r, term, trunc, _ = e.step(int(a[i]))
                R[t, i], D[t, i] = r, float(term or trunc)
                ret_ep[i] += r
                if term or trunc:
                    retornos.append((it * N * T + (t + 1) * N, ret_ep[i]))
                    ret_ep[i] = 0.0
                    o, _ = e.reset()
                obs[i] = o
        adv, y = gae(R, V, np.asarray(valor(params, jnp.asarray(obs))), D)
        S, A, LP, adv, y = (x.reshape((N * T,) + x.shape[2:]) for x in (S, A, LP, adv, y))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)                        # normalizar la ventaja del lote
        for k in range(K):                                                   # K épocas sobre el mismo lote
            perm = rng.permutation(N * T)
            for j in range(0, N * T, MINIBATCH):
                idx = perm[j:j + MINIBATCH]
                lote = (S[idx], A[idx], LP[idx], adv[idx], y[idx])
                params, m, v, t_adam, kl, rec = paso_adam(
                    params, m, v, t_adam, lote, eps)
        kls.append(float(kl))
        clips.append(float(rec))
    return np.array(retornos), np.array(kls), np.array(clips)


# %% 6. Experimento: ¿qué hacen K y el clip? Cada corrida se guarda en resultados/ (si ya está, se carga)
RES = pathlib.Path.cwd() / "resultados"
RES.mkdir(exist_ok=True)
CONFIGS = {
    "K=1, clip 0,2": dict(K=1, eps=0.2),
    "K=10, clip 0,2": dict(K=10, eps=0.2),
    "K=10, sin clip": dict(K=10, eps=np.inf),
    "K=30, sin clip": dict(K=30, eps=np.inf),
}
SEMILLAS = range(5)
ITERACIONES = 150      # 150 × N × T = 153 600 pasos de entorno


def correr(nombre, semilla):
    ruta = RES / f"{nombre.replace(' ', '').replace(',', '_')}_s{semilla}.npz"
    if not ruta.exists():
        ret, kl, rec = entrenar(iteraciones=ITERACIONES, semilla=semilla, **CONFIGS[nombre])
        np.savez(ruta, ret=ret, kl=kl, rec=rec)
    d = np.load(ruta)
    return d["ret"], d["kl"], d["rec"]


def curva(ret, malla):
    """Retorno medio de los episodios terminados en cada ventana de pasos (interpolado a una malla común)."""
    pasos, r = ret[:, 0], ret[:, 1]
    suave = np.array([r[max(0, i - 19):i + 1].mean() for i in range(len(r))])
    return np.interp(malla, pasos, suave)


# %% 7. Resultados: retorno por pasos de entorno, y KL / fracción recortada por iteración
t0 = time.time()
malla = np.linspace(5_000, ITERACIONES * N * T, 100)
resultados = {nombre: [correr(nombre, s) for s in SEMILLAS] for nombre in CONFIGS}
print(f"{time.time() - t0:.0f} s")
fig, ejes = plt.subplots(1, 3, figsize=(15, 4))
for (nombre, corridas), c in zip(resultados.items(), ["tab:blue", "tab:green", "tab:red", "tab:purple"]):
    C = np.array([curva(r, malla) for r, _, _ in corridas])
    ejes[0].plot(malla, C.mean(0), color=c, label=nombre)
    ejes[0].fill_between(malla, C.min(0), C.max(0), color=c, alpha=0.15)
    ejes[1].plot(np.mean([k for _, k, _ in corridas], 0), color=c, label=nombre)
    if CONFIGS[nombre]["eps"] < np.inf:                  # sin clip la fracción recortada es 0 por definición
        ejes[2].plot(np.mean([r for _, _, r in corridas], 0), color=c, label=nombre)
ejes[0].set(title="Retorno (media y rango de 5 semillas)", xlabel="pasos de entorno")
ejes[1].set(title="KL aproximada (última época)", xlabel="iteración", yscale="log")
ejes[2].set(title="Fracción de ratios fuera de [1-ε, 1+ε] (solo con clip)", xlabel="iteración")
ejes[0].legend()
guardar(fig, "ppo_ablacion.png")

# %% 8. Resumen: retorno de los últimos 20 episodios de cada corrida, y KL media
for nombre, corridas in resultados.items():
    final = [r[-20:, 1].mean() for r, _, _ in corridas]
    print(f"{nombre:16s} retorno final {np.mean(final):5.0f} ± {np.std(final):3.0f}   KL media {np.mean([k.mean() for _, k, _ in corridas]):.4f}")
