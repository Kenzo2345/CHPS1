from mpi4py import MPI
import numpy as np
import time
import math

SAMPLES_PER_BATCH = 10_000_0  # nb de points par paquet (à ajuster)

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

def sample_batch(n_samples: int):
    """Retourne (Nin, Ntotal) pour n_samples points tirés dans [0,1]x[0,1]."""
    x = np.random.rand(n_samples)
    y = np.random.rand(n_samples)
    inside = (x * x + y * y) < 1.0
    Nin = int(np.count_nonzero(inside))
    return Nin, n_samples

def server():
    global_Nin = 0
    global_Ntotal = 0

    start_time = time.time()
    prev_pi = 0.0
    EPS = 1e-4      # tolérance sur la variation de pi
    MAX_TIME = 10.0 # temps max en secondes
    active_clients = size - 1

    if active_clients <= 0:
        print("Pas de clients, il faut au moins 2 processus MPI.")
        return

    print(f"[serveur] démarrage avec {active_clients} clients")

    while active_clients > 0:
        data = comm.recv(source=MPI.ANY_SOURCE, tag=0)
        src = data["rank"]
        Nin = data["Nin"]
        Ntotal = data["Ntotal"]

        global_Nin += Nin
        global_Ntotal += Ntotal

        pi_est = 4.0 * global_Nin / global_Ntotal
        elapsed = time.time() - start_time
        err = abs(pi_est - math.pi)

        print(f"[serveur] de {src}: π_est={pi_est:.6f}, "
              f"err={err:.2e}, t={elapsed:.2f}s, N={global_Ntotal}")

        # critère d'arrêt : temps dépassé OU variation faible de pi
        if elapsed >= MAX_TIME or abs(pi_est - prev_pi) < EPS:
            comm.send("STOP", dest=src, tag=1)
            active_clients -= 1
            print(f"[serveur] STOP → client {src} (restants={active_clients})")
        else:
            comm.send("CONTINUE", dest=src, tag=1)

        prev_pi = pi_est

    print(f"[serveur] terminé : π ≈ {pi_est:.8f}, err={err:.2e}, "
          f"temps={elapsed:.2f}s, Ntotal={global_Ntotal}")

def client():
    if size < 2:
        print("Ce programme nécessite au moins 2 processus MPI.")
        return

    while True:
        Nin, Ntotal = sample_batch(SAMPLES_PER_BATCH)

        msg = {"rank": rank, "Nin": Nin, "Ntotal": Ntotal}
        comm.send(msg, dest=0, tag=0)

        cmd = comm.recv(source=0, tag=1)
        if cmd == "STOP":
            print(f"[client {rank}] STOP reçu, fin.")
            break
        # sinon, on boucle et on refait un paquet

if __name__ == "__main__":
    if rank == 0:
        server()
    else:
        client()

# mpirun --oversubscribe -np 5 python3 pi.py