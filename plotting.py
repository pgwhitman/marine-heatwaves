import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

def plot_depth(grid, state):

    plt.figure(figsize=(7, 5))

    plt.contourf(
        grid.X,
        grid.Y,
        state.D,
        levels=200
    )

    plt.colorbar(label="Fluid depth D")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Fluid depth at final time")

    plt.tight_layout()
    plt.show()

def plot_buoyancy(grid, state):

    plt.figure(figsize=(7, 5))

    plt.contourf(
        grid.X,
        grid.Y,
        np.sqrt(state.Q / state.D),
        levels=200
    )

    plt.colorbar(label="Buoyancy theta")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Buoyancy at final time")

    plt.tight_layout()
    plt.show()

def plot_buoyancy(grid, state):

    plt.figure(figsize=(7, 5))

    plt.contourf(
        grid.X,
        grid.Y,
        state.u,
        levels=200
    )

    plt.colorbar(label="x velocity u")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("x velocity at final time")

    plt.tight_layout()
    plt.show()

import numpy as np
import matplotlib.pyplot as plt

from operators import xface_to_cell, yface_to_cell


def plot_velocity(grid, state, stride=3):

    # Interpolate staggered velocities to cell centres
    u = xface_to_cell(state.u)
    v = yface_to_cell(state.v)

    # Velocity magnitude
    speed = np.sqrt(u**2 + v**2)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Background velocity magnitude
    contour = ax.contourf(
        grid.X,
        grid.Y,
        speed,
        levels=100,
        cmap="viridis"
    )

    cbar = fig.colorbar(contour, ax=ax, label="Velocity magnitude")
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    # Subsample arrows
    ax.quiver(
        grid.X[::stride, ::stride],
        grid.Y[::stride, ::stride],
        u[::stride, ::stride],
        v[::stride, ::stride],
        color="white",
        scale=None,
        pivot="mid"
    )

    ax.set_xlabel("x", fontsize=15)
    ax.set_ylabel("y", fontsize=15)
    ax.set_title("No buoyancy gradient: Velocity field at final time", fontsize=15)

    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()