import numpy as np
import matplotlib.pyplot as plt

from config import ModelConfig
from grid import Grid
from model import Model
from initial_conditions import initialise
from time_evolution import evolve
from plotting import plot_depth, plot_buoyancy, plot_velocity


#Set up configuration and grid
config = ModelConfig()
grid = Grid(config)

#Initialise Fields
state, b = initialise(grid, config)

#Initialise model
model = Model(config, b)

#Time integration
nsteps = int(config.t_end / config.dt)

# Evolve the solution
state = evolve(state, model, config)

# Plot final solution
plot_depth(grid, state)
plot_buoyancy(grid, state)

plot_velocity(grid, state)

import numpy as np


def calculate_circulation(grid, state, config):

    u = state.u
    v = state.v

    dx = config.dx
    dy = config.dy

    # Relative vorticity at grid corners
    zeta = (
        (np.roll(v, -1, axis=1) - v) / dx
        - (np.roll(u, -1, axis=0) - u) / dy
    )

    # Centre of domain
    x0 = config.Lx / 2
    y0 = config.Ly / 2

    # Central box dimensions
    L_box_x = config.Lx / 2
    L_box_y = config.Ly / 2

    # Corner coordinates
    x = np.linspace(0, config.Lx, config.nx, endpoint=False)
    y = np.linspace(0, config.Ly, config.ny, endpoint=False)

    X, Y = np.meshgrid(x, y)

    # Select vorticity inside central box
    mask = (
        (X >= x0 - L_box_x / 2)
        & (X < x0 + L_box_x / 2)
        & (Y >= y0 - L_box_y / 2)
        & (Y < y0 + L_box_y / 2)
    )

    circulation = np.sum(zeta[mask]) * dx * dy

    return circulation

circulation = calculate_circulation(grid, state, config)

print(f"Circulation in central box: {circulation:.6e}")