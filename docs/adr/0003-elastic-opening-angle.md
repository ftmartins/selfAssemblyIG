---
status: accepted
---

# Elastic opening angle as an optional particle model

Each particle may carry its own opening angle θ_i with energy ½K(θ_i − θ₀)², where the design angle θ₀ and the stiffness K are design parameters; K = ∞ is the rigid model, which stays the default. The partition functions (`analysis/elastic_partition.py`, `analysis/mixed_partition.py`) and the MD engine (`--opening_stiffness`) implement the same model:

- θ_i is confined to (60°, 180°). Below about 60° the two patches of one particle can bind one partner patch together, and in MD two particles collapse into a dimer whose four patches overlap (two A–B bonds plus A–A and B–B), which breaks the one-bond-per-patch premise of the cluster model. The theory restricts the Gaussian to this interval; the MD uses stiff walls.
- Patches of the same particle do not interact.
- MD uses a Langevin thermostat for this model: a free particle's opening angle is a harmonic oscillator, and one global Nose–Hoover chain leaves such nearly independent oscillators unthermalised.

## Consequences

- Trajectories of elastic runs store per-particle opening angles (`openings`), and the bond-graph analysis uses them.
- With like-patch energies comparable to E_AB, A–A and B–B contacts must count as bonds (`like_bonds=True`) to match `analysis/mixed_partition.py`.
- Partition-function maps computed with θ_i on (0°, 180°) (the first K scans) are not the model above at small K; only maps with θ_min = 60° compare with MD.
