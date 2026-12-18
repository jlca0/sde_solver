from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from numba import cfunc

import sde

X0 = 100
T = 1
n_realizaciones = 10000
n_nodos = 1000
bloque = 5000 

muestra_bp = [sde.BrownianPath(T, n_nodos, s) for s in range(n_realizaciones)]

# Solo se necesita el valor terminal de la solución exacta.
muestra_gbm = np.array([sde.ExactGeomPath(X0, T, 1, 0.5, bp).get_trayectoria()[-1] for bp in muestra_bp])


print('---Orden de Euler-Maruyama--- \n')

@cfunc("float64(float64, float64)")
def mu_c(t, x):
    return x

@cfunc("float64(float64, float64)")
def sigma_c(t, x):
    return 0.5 * x

malla = [125, 250, 500, 1000]
assert all(n_nodos % M == 0 for M in malla), 'Malla no admisible: M debe dividir a n_nodos.'
t_inicial = perf_counter()

for n_pasos in malla:
    aprox = sde.EulerMaruyama(n_pasos)
    X_T = np.concatenate([
        np.array(
            aprox.solve_mc(
                X0, T,
                mu_c.address, sigma_c.address,
                muestra_bp[i:i + bloque]
            )
        )[:, -1].copy()
        for i in range(0, n_realizaciones, bloque)
    ])
    error1 = np.mean(np.abs(X_T - muestra_gbm))
    if n_pasos != malla[0]:
        print(f'El orden es: {np.log(error0/error1)/np.log(2):.4f}')
    else:
        print('El orden es: ---')
    error0 = error1

t_final = perf_counter()
print(f'Tiempo en CPU (Euler-Maruyama): {t_final - t_inicial:.4f} s.\n')
 

print('---Orden de Milstein--- \n')


@cfunc("float64(float64, float64)")
def mu_c(t, x):
    return x

@cfunc("float64(float64, float64)")
def sigma_c(t, x):
    return 0.5 * x

@cfunc("float64(float64, float64)")
def sigmax_c(t, x):
    return 0.5

malla = [125, 250, 500, 1000]
assert all(n_nodos % M == 0 for M in malla), 'Malla no admisible: M debe dividir a n_nodos.' 
error0 = 1
t_inicial = perf_counter()

for n_pasos in malla:
    aprox = sde.Milstein(n_pasos)  
    X_T = np.concatenate([
        np.array(
            aprox.solve_mc(
                X0, T,
                mu_c.address, sigma_c.address, sigmax_c.address,
                muestra_bp[i:i + bloque]
            )
        )[:, -1].copy()
        for i in range(0, n_realizaciones, bloque)
    ])  
    error1 = np.mean(np.abs(X_T - muestra_gbm)) 
    if n_pasos != malla[0]:
        print(f'El orden es: {np.log(error0/error1)/np.log(2):.4f}')  
    else:
        print('El orden es: ---')  
    error0 = error1

t_final = perf_counter()
print(f'Tiempo en CPU (Milstein): {t_final - t_inicial:.4f} s.\n')
