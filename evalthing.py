import click
import numpy as np
from utils.graph import erdos_renyi, ring
from utils.thisthing import qaoa_energy

@click.command()
@click.option('--n', type=int, default=10)
@click.option('--p', type=int, default=2)
@click.option('--edges', type=str, default='erdos')
@click.option('--prob', type=float, default=0.3)
@click.option('--seed', type=int, default=42)
@click.option('--trials', type=int, default=2000)
@click.option('--grid', type=int, default=20)
@click.option('--use_aer/--no-aer', default=False)
@click.option('--noise', type=str, default='')
@click.option('--shots', type=int, default=0)
def main(n,p,edges,prob,seed,trials,grid,use_aer,noise,shots):
    graph = erdos_renyi(n, prob, seed) if edges=='erdos' else ring(n)
    nm = None
    if noise:
        from utils.noise import make_depolarizing_noise
        kind, val = noise.split(':')
        if kind=='depol': nm = make_depolarizing_noise(float(val))
    # Random baseline
    rng = np.random.default_rng(seed)
    best_rand = float('inf')
    for _ in range(trials):
        gammas = rng.uniform(-np.pi, np.pi, size=p)
        betas = rng.uniform(-np.pi, np.pi, size=p)
        e = qaoa_energy(graph.n, graph.edges, p, gammas.tolist(), betas.tolist(), use_aer=use_aer, noise_model=nm, shots=(shots or None))
        best_rand = min(best_rand, e)
    print(f"Random best energy: {best_rand:.4f}")

    # Grid baseline (coarse)
    gridvals = np.linspace(-np.pi, np.pi, grid)
    best_grid = float('inf')
    for g in gridvals:
        for b in gridvals:
            gammas = np.full(p, g)
            betas = np.full(p, b)
            e = qaoa_energy(graph.n, graph.edges, p, gammas.tolist(), betas.tolist(), use_aer=use_aer, noise_model=nm, shots=(shots or None))
            best_grid = min(best_grid, e)
    print(f"Grid best energy (diagonal grid): {best_grid:.4f}")

if __name__ == '__main__':
    main()
