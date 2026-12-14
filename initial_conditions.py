import numpy as np
from state import State

def gaussian(X, Y, amplitude=1.0, x0=0.5, y0=0.5, sigma=0.1, background=0.0):
    
    return background + amplitude * np.exp(
        -((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2)
    )




def initialise(grid, config):

    #bathymetry
    #b = np.zeros((config.ny, config.nx))
    b = 0.2 + 0.2 * np.sin(
    2.0 * np.pi * grid.X / config.Lx
    )

    # D = 1 + (0.1 * np.cos(2.0 * np.pi * grid.X / config.Lx)
    # *np.cos(2.0 * np.pi * grid.Y / config.Ly))

    D = np.ones((config.ny, config.nx))

    #u and v are horizontal and vertical velocity, not vector u and v
    #u = np.ones((config.ny, config.nx))
    #v = np.zeros((config.ny, config.nx))

    # u = (0.5 * np.sin(np.pi * grid.X / config.Lx)
    # *np.sin(2.0 * np.pi * grid.Y / config.Ly))
    #u = 0.5 * np.ones(config.ny, config.nx)

    # v = (0.5 * np.sin(2.0 * np.pi * grid.X / config.Lx)*
    # np.sin(np.pi * grid.Y / config.Ly)
    # )
    #v = np.zeros(config.ny, config.nx)

    u = np.zeros((config.ny, config.nx))
    v = np.zeros((config.ny, config.nx))

    #theta = 1 + (0.2 * np.sin(np.pi * grid.X / config.Lx) *
    #np.sin(np.pi * grid.Y / config.Ly)
    #)

    # theta = 1.0 + 0.3 * np.sin(
    # 2.0 * np.pi * grid.Y / config.Ly
    # )
    theta = np.ones((config.ny, config.nx))

    gamma = np.sqrt(theta)

    #gamma = np.ones((config.ny, config.nx))

    # Conserved buoyancy density.
    Q = D * gamma

    state = State(
        D=D,
        u=u,
        v=v,
        Q=Q
    )

    return state, b