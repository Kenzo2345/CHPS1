from exo1_2 import Yp, Zp, y_minus, z_minus

import numpy as np
import matplotlib.pyplot as plt

#Construction de la variable rho_n

# distance radiale entre les points de Poincaré et S-
rho = np.sqrt((Yp - y_minus)**2 + (Zp - z_minus)**2)

# On construit les couples (rho_n, rho_{n+1})
rho_n   = rho[:-1]
rho_np1 = rho[1:]

print("Nombre de points pour l'application de retour :", len(rho_n))

#Tracé de l'application de premier retour

plt.figure(figsize=(6,5))
plt.scatter(rho_n, rho_np1, s=5)

# ligne diagonale pour comparaison
plt.plot([rho.min(), rho.max()], [rho.min(), rho.max()], 'k--', linewidth=1)

plt.xlabel(r"$\rho_n$")
plt.ylabel(r"$\rho_{n+1}$")
plt.title("Application de premier retour : $\\rho_{n+1} = f(\\rho_n)$")
plt.tight_layout()
plt.show()