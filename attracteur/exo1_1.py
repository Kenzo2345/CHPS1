import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from time import perf_counter

#------attracteur L = 1.6-------
alpha = 1.6
a = 0.2 + 0.09 * alpha   #0.344
b = 0.2 - 0.06 * alpha   #0.104
c = 5.7 - 1.18 * alpha   #3.812

print(f"Paramètres pour l'attracteur L (alpha={alpha}): a={a}, b={b}, c={c}")

#------systeme de rossler--------
def rossler(t, Y, a, b, c):

    x, y, z = Y
    dxdt = -y - z
    dydt = x + a * y
    dzdt = b + z * (x - c)
    return [dxdt, dydt, dzdt]

#on choisit un intervalle de temps long pour voir l’attracteur
t0, tf = 0.0, 300.0
n_points = 50000
t_eval = np.linspace(t0, tf, n_points)

#un point de depart dans l’espace des phases
Y0 = [1.0, 0.0, 0.0]

#on utilise solve_ivp avec la méthode RK45 qui ajuste automatiquement le pas de temps pour controler l’erreur.
#on donne un intervalle long et une condition initiale,
#on obtiens une trajectoire (x,y,z) qui s’enroule autour de l’attracteur.
t_start = perf_counter()
sol = solve_ivp(
    fun=lambda t, Y: rossler(t, Y, a, b, c),
    t_span=(t0, tf),
    y0=Y0,
    t_eval=t_eval,
    method='RK45',
    rtol=1e-8,
    atol=1e-10
)
t_end = perf_counter()
time_solve_ivp = t_end - t_start
print(f"Temps solve_ivp : {time_solve_ivp:.4f} s")

x_s, y_s, z_s = sol.y

#--------Runge-Kutta 4-----------
#formule est  y_(n+1) = y_(n) + h/6 * (k1 + 2k2 + 2k3 + k4)

def rk4_rossler(rossler, t0, tf, Y0, h, a, b, c):

    n_steps = int((tf - t0) / h)
    t_vals = np.linspace(t0, tf, n_steps + 1)

    X = np.zeros(n_steps + 1)
    Y = np.zeros(n_steps + 1)
    Z = np.zeros(n_steps + 1)

    # Condition initiale
    X[0], Y[0], Z[0] = Y0
    t = t0

    for i in range(n_steps):
        Y_vec = np.array([X[i], Y[i], Z[i]])

        # k1, k2, k3, k4 pour le vecteur (x, y, z)
        k1 = np.array(rossler(t,Y_vec,a,b,c))
        k2 = np.array(rossler(t+h/2.0,Y_vec + h/2.0*k1,a,b,c))
        k3 = np.array(rossler(t+h/2.0,Y_vec + h/2.0*k2,a,b,c))
        k4 = np.array(rossler(t+h,Y_vec + h*k3,a,b,c))

        Y_next = Y_vec + (h/6.0) * (k1 + 2*k2 + 2*k3 + k4)

        X[i+1], Y[i+1], Z[i+1] = Y_next
        t += h

    return t_vals, X, Y, Z

#---------------------------------------------

h = (tf - t0) / (n_points - 1)

t_start = perf_counter()
t_rk4, x_rk4, y_rk4, z_rk4 = rk4_rossler(rossler, t0, tf, Y0, h, a, b, c)
t_end = perf_counter()
time_rk4 = t_end - t_start
print(f"Temps RK4 maison : {time_rk4:.4f} s")

fig = plt.figure(figsize=(10, 5))

# Attracteur obtenu avec solve ivp
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
ax1.plot(-x_s, y_s, -z_s, linewidth=0.2)
ax1.set_title("Attracteur de Rössler (solve_ivp)")
ax1.set_xlabel("-x")
ax1.set_ylabel("y")
ax1.set_zlabel("-z")

# Attracteur obtenu avec RK4
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
ax2.plot(-x_rk4, y_rk4, -z_rk4, linewidth=0.2)
ax2.set_title("Attracteur de Rössler (RK4 maison)")
ax2.set_xlabel("-x")
ax2.set_ylabel("y")
ax2.set_zlabel("-z")

plt.suptitle(
    f"Attracteur L (alpha={alpha})\n"
    f"Temps solve_ivp = {time_solve_ivp:.3f}s | Temps RK4 = {time_rk4:.3f}s"
)
plt.tight_layout()
plt.show()