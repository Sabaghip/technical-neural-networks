"""
Assignment 34: exponential decay of the SOM learning rate eta(t),
eta(t) = eta_init * (eta_final/eta_init)^(t/t_max)
(the standard formula used e.g. at https://demogng.de, matching the lecture's own
example parameters on SOM Examples slides: eta(t0)=0.1, eta(tmax)=0.005).
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ETA_INIT = 0.1
ETA_FINAL = 0.005
T_MAX = 40000

t = np.linspace(0, T_MAX, 1000)
eta = ETA_INIT * (ETA_FINAL / ETA_INIT) ** (t / T_MAX)

plt.figure(figsize=(7, 4.5))
plt.plot(t, eta)
plt.xlabel("training step t")
plt.ylabel(r"learning rate $\eta(t)$")
plt.title(r"$\eta(t) = \eta_{init}\cdot(\eta_{final}/\eta_{init})^{t/t_{max}}$"
          f"\n(eta_init={ETA_INIT}, eta_final={ETA_FINAL}, t_max={T_MAX})")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("eta_decay.png", dpi=130)
print("saved eta_decay.png")
