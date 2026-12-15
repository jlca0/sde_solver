from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

import sde

X0 = 100
T = 1
n_realizaciones = 10000
n_nodos = 1000

muestra_bp = [sde.BrownianPath(T, n_nodos, s) for s in range(n_realizaciones)]

muestra_gbm = np.zeros((n_realizaciones,n_nodos+1))
for k in range(n_realizaciones):
    muestra_gbm[k,:] = sde.ExactGeomPath(X0, T, 1, 0.5, muestra_bp[k]).get_trayectoria()


print('---Orden de Euler-Maruyama--- \n')

def mu(t,x): return x
def sigma(t,x): return 0.5 * x

malla = [125,250,500,1000]
error0 = 1
t_inicial = perf_counter()

for n_pasos in malla:  # Refinamiento
    error1 = 0
    for k in range(n_realizaciones):  # Montecarlo
        aprox = sde.EulerMaruyama(n_pasos)
        aprox.solve(X0, T, mu, sigma, muestra_bp[k])
        aprox_array = np.array(aprox.get_trayectoria())
        error1 += abs(aprox_array[-1]-muestra_gbm[k,-1])
    error1 = error1/n_realizaciones
    if n_pasos != malla[0]:
        print(f'El orden es: {np.log(error0/error1)/np.log(2):.4f}')
    else:
        print('El orden es: ---')
    error0 = error1

t_final = perf_counter()
print(f'Tiempo en CPU: {t_final-t_inicial:.4f} s.')
print('\n')   

print('---Orden de Milstein--- \n')

def mu(t,x):  return x
def sigma(t,x): return 0.5 * x
def sigmax(t, x): return 0.5

malla = [125,250,500,1000]
error0 = 1
t_inicial = perf_counter()

for n_pasos in malla:  # Refinamiento 
    error1 = 0
    for k in range(n_realizaciones):  # Montecarlo
        aprox = sde.Milstein(n_pasos)
        aprox.solve(X0, T, mu, sigma, sigmax, muestra_bp[k])
        aprox_array = np.array(aprox.get_trayectoria())
        error1 += abs(aprox_array[-1]-muestra_gbm[k,-1])
    error1 = error1/n_realizaciones
    if n_pasos != malla[0]:
        print(f'El orden es: {np.log(error0/error1)/np.log(2):.4f}')
    else:
        print('El orden es: ---')
    error0 = error1

t_final = perf_counter()
print(f'Tiempo en CPU: {t_final-t_inicial:.4f} s.')
print('\n')    