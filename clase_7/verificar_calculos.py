"""Comprobaciones numéricas del apunte. Ejecutar con el mismo entorno de las demos."""
from pathlib import Path
import importlib.util
import itertools
import json
import numpy as np

def modulo(nombre):
    spec = importlib.util.spec_from_file_location(nombre, Path(__file__).with_name(nombre + '.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

pasillo, cart, gau = (modulo(x) for x in ['1_pasillo_corto', '2_cartpole', '3_gaussiana'])
resultados = {}

def fd(f, x, h=1e-5):
    grad = np.zeros_like(x, dtype=float)
    for index in np.ndindex(x.shape):
        d = np.zeros_like(x, dtype=float); d[index] = h
        grad[index] = (f(x + d) - f(x - d)) / (2 * h)
    return grad

def comprobar(nombre, actual, esperado, tol=1e-7):
    error = float(np.max(np.abs(np.asarray(actual) - esperado)))
    assert error < tol, (nombre, error)
    resultados[nombre] = {'error_maximo': error, 'tolerancia': tol}

# Scores reales de las políticas usadas, frente a diferencias finitas.
rng = np.random.default_rng(91)
theta = rng.normal(size=(5, 2)); x = rng.normal(size=5); a = 1
pi = cart.softmax(x @ theta)
score = np.outer(x, np.eye(2)[a] - pi)
comprobar('score_softmax', score, fd(lambda th: np.log(cart.softmax(x @ th)[a]), theta))
pars = np.array([.2, -.1, -.3]); xg = np.array([.7, 1.]); accion = 1.1
mu, sig = xg @ pars[:2], np.exp(pars[2])
g = np.r_[((accion - mu) / sig**2) * xg, (accion - mu)**2 / sig**2 - 1]
def lognormal(p):
    return -p[2] - .5 * ((accion - xg @ p[:2]) / np.exp(p[2]))**2 - .5 * np.log(2 * np.pi)
comprobar('score_gaussiana', g, fd(lognormal, pars))
gj = np.array([-2 * (pars[0] - 2) / 3, -2 * (pars[1] - .5), -2 * np.exp(2 * pars[2])])
comprobar('J_gaussiana', gj, fd(lambda p: gau.objetivo(p[:2], p[2]), pars))

# Enumeración EXACTA del pasillo con horizonte 8: verifica reward-to-go,
# gamma^t y cancelación del baseline, con terminaciones de longitud variable.
H, gamma = 8, .9
ths = np.array([-.4, .3])
def exacto(th, baseline=0.):
    p = pasillo.p_derecha(th); J = 0.; grad = np.zeros(2)
    # Extensiones tras el terminal se integran con sus probabilidades, sin score.
    for acciones in itertools.product([0, 1], repeat=H):
        prob = np.prod([p if a == 0 else 1 - p for a in acciones])
        s, usados = 0, []
        for a in acciones:
            usados.append(a); s = pasillo.paso(s, a)
            if s == 3: break
        T = len(usados)
        G = -(1 - gamma ** np.arange(T, 0, -1)) / (1 - gamma)
        z0 = (np.array(usados) == 0) - p
        scores = np.column_stack([z0, -z0])
        grad += prob * ((gamma ** np.arange(T) * (G - baseline))[:, None] * scores).sum(0)
        J += prob * G[0]
    return J, grad
J, g = exacto(ths)
comprobar('gradiente_episodico_descontado', g, fd(lambda th: exacto(th)[0], ths))
comprobar('baseline_enumeracion_exacta', exacto(ths, -4.3)[1], g)

# Bellman del pasillo sin corte y óptimo dentro de la familia reactiva.
for p in [.05, .5, 2 - np.sqrt(2), .95]:
    Q = np.array([[1-p, p, 0], [p, 0, 1-p], [0, 1-p, 0]])
    v = np.linalg.solve(np.eye(3) - Q, -np.ones(3))
    comprobar(f'valor_pasillo_{p:.4f}', v[0], pasillo.valor(p))
pstar = 2 - np.sqrt(2)
comprobar('optimo_pasillo', fd(lambda p: pasillo.valor(p[0]), np.array([pstar])), 0., 1e-6)

# Un update completo del script del pasillo frente a la derivada del surrogate
# con retornos y baseline congelados, sin utilizar el estimador para construir FD.
old = np.array([np.log(.05/.95), 0.]); acc, _ = pasillo.episodio(old, np.random.default_rng(19))
G = -np.arange(len(acc), 0, -1)
def surrogate(th):
    p = pasillo.p_derecha(th)
    return np.dot(G, np.where(acc == 0, np.log(p), np.log1p(-p)))
expected_theta = old + 2**-13 * fd(surrogate, old)
_, probs, _ = pasillo.correr(19, 2**-13, 0, 1)
comprobar('update_pasillo_parametros_congelados', probs[-1], pasillo.p_derecha(expected_theta))

# Cuentas a mano y gamma CartPole
comprobar('probabilidad_sin_baseline', cart.softmax(np.array([.1, -.1]))[0], .549833997312478)
comprobar('probabilidad_con_baseline', cart.softmax(np.array([-.05, .05]))[0], .47502081252106)
for b, var in [(0, 27.5625), (10.5, 0), (100, 2002.5625)]:
    vals = (np.array([10., 11.]) - b) * np.array([.5, -.5])
    comprobar(f'baseline_{b}_media', vals.mean(), -.25)
    comprobar(f'baseline_{b}_varianza', vals.var(), var)
comprobar('retornos_cartpole', cart.retornos([1, 2, 3]), [5.9203, 4.97, 3.])
# Casos de pared, inversión, meta y corte.
assert pasillo.paso(0, 1) == 0 and pasillo.paso(1, 0) == 0 and pasillo.paso(1, 1) == 2
assert pasillo.paso(2, 0) == 3
assert pasillo.episodio(np.zeros(2), np.random.default_rng(0), max_pasos=1)[1]
resultados['transiciones_y_corte'] = 'OK'
path = Path(__file__).parent / 'resultados' / 'verificacion_calculos.json'
path.parent.mkdir(exist_ok=True); path.write_text(json.dumps(resultados, indent=2) + '\n')
print(f'{len(resultados)} comprobaciones OK; máximo error FD: ', max(v['error_maximo'] for v in resultados.values() if isinstance(v, dict)))
