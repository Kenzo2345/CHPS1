from exo1_1 import a, b, c, x_s, y_s, z_s

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

#Calcul des points fixes S+ et S- 

def fixed_points(a, b, c):
    disc = c**2 - 4*a*b
    if disc < 0:
        raise ValueError("Discriminant négatif : pas de points fixes réels.")
    sqrt_disc = np.sqrt(disc)

    x_plus  = (c + sqrt_disc) / 2
    x_minus = (c - sqrt_disc) / 2

    y_plus  = (-c - sqrt_disc) / (2*a)
    y_minus = (-c + sqrt_disc) / (2*a)

    z_plus  = (c + sqrt_disc) / (2*a)
    z_minus = (c - sqrt_disc) / (2*a)

    S_plus  = np.array([x_plus,  y_plus,  z_plus])
    S_minus = np.array([x_minus, y_minus, z_minus])
    return S_plus, S_minus


# On récupère S- basé sur les paramètres de l'exo 1.1
S_plus, S_minus = fixed_points(a, b, c)
x_minus, y_minus, z_minus = S_minus
print("Point critique S- :", S_minus)

#Construction de la section de Poincaré (plan x = x_-)

def poincare_section(x, y, z, x_plane, transient_fraction=0.2):

    n = len(x)
    start = int(transient_fraction * n)  # on ignore le transitoire

    Yp = []
    Zp = []

    for i in range(start, n - 1):
        s1 = x[i] - x_plane
        s2 = x[i+1] - x_plane

        # Cas où x(i) = x_- exactement
        if s1 == 0:
            Yp.append(y[i])
            Zp.append(z[i])

        # Traversée du plan => changement de signe
        elif s1 * s2 < 0:
            tau = s1 / (s1 - s2)   # interpolation linéaire
            y_cross = y[i] + tau * (y[i+1] - y[i])
            z_cross = z[i] + tau * (z[i+1] - z[i])

            Yp.append(y_cross)
            Zp.append(z_cross)

    return np.array(Yp), np.array(Zp)

# Calcul des points de la section
Yp, Zp = poincare_section(x_s, y_s, z_s, x_minus)
print("Nombre de points dans la section de Poincaré :", len(Yp))


# --- Section superposée à l'attracteur en 3D ---
fig = plt.figure(figsize=(7, 5))
ax = fig.add_subplot(111, projection='3d')

# attracteur (solve_ivp)
ax.plot(-x_s, y_s, -z_s, linewidth=0.2, alpha=0.3, label="Attracteur")

# section de Poincaré
ax.scatter(-x_minus * np.ones_like(Yp), Yp, -Zp,
           s=5, c='r', label="Section de Poincaré")

ax.set_xlabel("-x")
ax.set_ylabel("y")
ax.set_zlabel("-z")
ax.set_title("Attracteur + Section de Poincaré (plan x = x_-)")
ax.legend()
plt.tight_layout()
plt.show()

# ---Section projetée dans le plan (y, -z) ---
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(Yp, -Zp, s=5)
ax.set_xlabel("y_n")
ax.set_ylabel("-z_n")
ax.set_title("Section de Poincaré : projection (y_n, -z_n)")
plt.tight_layout()
plt.show()