from exo1_1 import x_s, y_s, z_s
from exo1_2 import x_minus
from exo1_3 import rho, rho_n, rho_np1, Yp, Zp

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

#Fonction de détection des points périodiques

def find_periodic_points(rho, period, eps=1e-3):

    candidates = []
    for i in range(len(rho) - period):
        if abs(rho[i + period] - rho[i]) < eps:
            candidates.append(i)

    # Filtrage simple pour ne garder que quelques représentants
    if not candidates:
        return []

    filtered = [candidates[0]]
    for idx in candidates[1:]:
        # on évite de garder des indices trop proches du précédent
        if idx - filtered[-1] > period:
            filtered.append(idx)

    return filtered

#Recherche des orbites de période 1, 2, 4

periods = [1, 2, 4]
periodic_indices = {}

for p in periods:
    idxs = find_periodic_points(rho, p, eps=1e-3)
    periodic_indices[p] = idxs
    print(f"Indices possibles pour des orbites de période {p} :", idxs)

#Visualisation sur l'application de premier retour

fig, ax = plt.subplots(figsize=(6, 5))

# Tous les points de l'application de retour
ax.scatter(rho_n, rho_np1, s=5, alpha=0.4, label="Tous les points")

colors = {1: 'r', 2: 'g', 4: 'm'}

for p in periods:
    idxs = periodic_indices[p]
    for i in idxs:
        ax.scatter(rho[i], rho[i+1], s=60,
                   facecolors='none', edgecolors=colors[p],
                   label=f"période {p}" if i == idxs[0] else "")

ax.plot([rho.min(), rho.max()], [rho.min(), rho.max()], 'k--', linewidth=1)

ax.set_xlabel(r"$\rho_n$")
ax.set_ylabel(r"$\rho_{n+1}$")
ax.set_title("Application de retour avec points périodiques (p=1,2,4)")
ax.legend()
plt.tight_layout()
plt.show()

#Visualisation de ces orbites sur l’attracteur 3D

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# attracteur en fond (peu visible)
ax.plot(-x_s, y_s, -z_s, linewidth=0.2, alpha=0.3, label="Attracteur")

for p in periods:
    idxs = periodic_indices[p]
    for i in idxs:
        # point correspondant dans la section (y,z)
        y_p = Yp[i]
        z_p = Zp[i]
        ax.scatter(-x_minus, y_p, -z_p,
                   s=60, c=colors[p],
                   label=f"Orbites période {p}" if i == idxs[0] else "")

ax.set_xlabel("-x")
ax.set_ylabel("y")
ax.set_zlabel("-z")
ax.set_title("Attracteur avec orbites périodiques (p=1,2,4)")
ax.legend()
plt.tight_layout()
plt.show()