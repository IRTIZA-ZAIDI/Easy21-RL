import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os


def plot_value_function(V, title, filename):
    dealer = np.arange(1, 11)
    player = np.arange(1, 22)
    Dealer, Player = np.meshgrid(dealer, player)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(Dealer, Player, V[1:11, 1:22].T, cmap="viridis")
    ax.set_xlabel("Dealer Showing")
    ax.set_ylabel("Player Sum")
    ax.set_zlabel("Value")
    ax.set_title(title)
    fig.colorbar(surf)
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


def create_results_directory():
    os.makedirs("easy21_results", exist_ok=True)
