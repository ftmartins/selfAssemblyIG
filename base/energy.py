"""
Energy functions for 2-patch patchy particles.

Contents:

0. Numpy/JAX-agnostic scalar-field primitives reused by every energy below:
   :func:`minimum_image`, :func:`morse_well`, :func:`soft_sphere_repulsion`,
   :func:`smooth_cutoff_weight`.

1. :func:`total_energy` — a pure-JAX, **free-space** (no PBC) pairwise energy of
   ``n`` particles whose state is the flat vector ``q`` of shape ``(3n,)``.
   Differentiable in ``q``, ``E_AB`` and ``alpha_morse``.  Used by the ring
   minimisation.  (Same smooth Morse window as every other energy.)

2. Periodic, ``params``-dict energies used by the hybrid GCMC engine:
   :func:`particle_energy` (O(N), numpy — for incremental MC moves),
   :func:`total_energy_pbc` (O(N^2) diagnostic), and :func:`total_energy_jax`
   (differentiable, for BAOAB forces).  These share :func:`_patch_morse` and use
   the smooth C1 Morse window (``r_onset`` .. ``r_cutoff``).

3. :func:`build_pair_energy_fn` — the single JAX-MD ``rigid_body.point_energy``
   builder (soft-sphere core repulsion + Morse patch attraction) shared by every
   canonical-ensemble MD driver.

4. Elastic opening angle: :func:`opening_energy`, :func:`flexible_points`,
   :func:`build_flexible_energy_fn` and its neighbor-list twin
   :func:`build_flexible_energy_fn_neighbor_list`.  Each particle carries its own
   opening angle ``theta_i`` with energy ``K/2 (theta_i - theta_0)^2`` plus stiff
   walls keeping ``theta_i`` in ``(OPENING_MIN, OPENING_MAX) = (60, 180) deg``; the state is a plain ``(N, 4)``
   array ``(x, y, orientation, opening)``.  Patches of the same particle do not
   interact (as in ``analysis.elastic_partition``).
"""

from typing import Callable

import numpy as np
import jax.numpy as jnp
from jax_md import dataclasses as jmd_dataclasses, space, energy as jmd_energy, partition, rigid_body

from base.config import (ALPHA, MORSE_R_ONSET, MORSE_R_CUTOFF, CENTER_RADIUS,
                         CORE_EPSILON, CORE_EXPONENT)
from base.geometry import thetas_to_shape, patch_positions


# ══════════════════════════════════════════════════════════════════════════
# 0. Shared scalar-field primitives  (numpy- or jax-array agnostic)
# ══════════════════════════════════════════════════════════════════════════

def _xp(a):
    return jnp if isinstance(a, jnp.ndarray) else np


def minimum_image(dr, L):
    """Minimum-image displacement for any shape of ``dr`` (numpy or jax)."""
    return dr - L * _xp(dr).round(dr / L)


def morse_well(r, eps, alpha):
    """Raw Morse potential ``eps * (1 - exp(-alpha r))**2 - eps``."""
    return eps * (1.0 - _xp(r).exp(-alpha * r)) ** 2 - eps


def soft_sphere_repulsion(r, sigma, prefactor, exponent=CORE_EXPONENT):
    """Truncated soft-sphere core repulsion
    ``prefactor / exponent * (1 - r/sigma)**exponent`` for ``r < sigma`` (0
    beyond): jax-md's ``soft_sphere`` form, shared by every engine."""
    xp = _xp(r)
    overlap = xp.maximum(1.0 - r / sigma, 0.0)
    return prefactor / exponent * overlap ** exponent


def smooth_cutoff_weight(r, r_onset, r_cutoff):
    """C1 multiplicative window identical to jax-md's
    ``multiplicative_isotropic_cutoff``: 1 below ``r_onset``, 0 from
    ``r_cutoff`` on, smooth in between (ADR-0001)."""
    xp = _xp(r)
    r2, c2, o2 = r ** 2, r_cutoff ** 2, r_onset ** 2
    inner = xp.where(
        r < r_cutoff, (c2 - r2) ** 2 * (c2 + 2.0 * r2 - 3.0 * o2) / (c2 - o2) ** 3, 0.0
    )
    return xp.where(r < r_onset, 1.0, inner)


# ══════════════════════════════════════════════════════════════════════════
# 1. Free-space JAX energy  (q: (3n,))
# ══════════════════════════════════════════════════════════════════════════

def total_energy(
    q,
    opening_angle,
    E_AB,
    alpha_morse,
    E_AA=1.0,
    E_BB=1.0,
    r_patch=1.0,
    rep_A=CORE_EPSILON,
    r_onset=MORSE_R_ONSET,
    r_cutoff=MORSE_R_CUTOFF,
):
    """
    Total pairwise interaction energy of ``n`` 2-patch patchy particles in free
    space.  ``q`` is ``[x1, y1, theta1, x2, y2, theta2, ...]``.
    """
    n = q.shape[0] // 3
    q_r = q.reshape(n, 3)
    centers = q_r[:, :2]
    thetas = q_r[:, 2]

    pA, pB = patch_positions(centers, thetas, opening_angle, r_patch)

    i_idx, j_idx = jnp.triu_indices(n, k=1)

    r_cc = jnp.sqrt(jnp.sum((centers[i_idx] - centers[j_idx]) ** 2, axis=-1))
    v_rep = soft_sphere_repulsion(r_cc, 2.0 * r_patch, rep_A)

    def morse_pair(pos_i, pos_j, eps):
        r = jnp.sqrt(jnp.sum((pos_i - pos_j) ** 2, axis=-1))
        return smooth_cutoff_weight(r, r_onset, r_cutoff) * morse_well(r, eps, alpha_morse)

    v_AA = morse_pair(pA[i_idx], pA[j_idx], E_AA)
    v_BB = morse_pair(pB[i_idx], pB[j_idx], E_BB)
    v_AB = morse_pair(pA[i_idx], pB[j_idx], E_AB)
    v_BA = morse_pair(pB[i_idx], pA[j_idx], E_AB)
    return jnp.sum(v_rep + v_AA + v_BB + v_AB + v_BA)


# ══════════════════════════════════════════════════════════════════════════
# 2. Periodic, params-dict energies  (q: (N, 3))
# ══════════════════════════════════════════════════════════════════════════

def _patch_morse(pi, pj, L, eps, alpha, r_onset, r_cutoff):
    """Smooth-cutoff Morse energy between two aligned sets of patch positions,
    minimum-image applied."""
    r = _xp(pi).sqrt(_xp(pi).sum(minimum_image(pi - pj, L) ** 2, axis=-1))
    return smooth_cutoff_weight(r, r_onset, r_cutoff) * morse_well(r, eps, alpha)


def particle_energy(i, q, L, params):
    """Energy of particle ``i`` with every other particle (numpy, O(N))."""
    N = len(q)
    if N <= 1:
        return 0.0

    mask = np.ones(N, dtype=bool)
    mask[i] = False
    q_j = q[mask]
    oa, rp = params['opening_angle'], params['r_patch']

    r_cc = np.sqrt(np.sum(minimum_image(q[i, :2][None, :] - q_j[:, :2], L) ** 2, axis=-1))
    v_rep = soft_sphere_repulsion(r_cc, 2.0 * rp, params['rep_A'])

    (pAi, pBi) = patch_positions(q[i:i + 1, :2], q[i:i + 1, 2], oa, rp)
    pAj, pBj = patch_positions(q_j[:, :2], q_j[:, 2], oa, rp)
    pAi, pBi = pAi[0], pBi[0]

    def m(pi, pj, eps):
        return _patch_morse(pi, pj, L, eps, params['alpha'],
                            params['r_onset'], params['r_cutoff'])

    return float(np.sum(
        v_rep
        + m(pAi, pAj, params['E_AA'])
        + m(pBi, pBj, params['E_BB'])
        + m(pAi, pBj, params['E_AB'])
        + m(pBi, pAj, params['E_AB'])
    ))


def total_energy_pbc(q, L, params):
    """O(N^2) full-system periodic energy (numpy).  Diagnostics only."""
    if len(q) == 0:
        return 0.0
    return 0.5 * sum(particle_energy(i, q, L, params) for i in range(len(q)))


def total_energy_jax(q_flat, L, params):
    """Pure-JAX periodic energy, ``q_flat`` shape ``(3N,)``.  Mirrors
    :func:`total_energy_pbc`; used via ``jax.grad`` for BAOAB forces."""
    N = q_flat.shape[0] // 3
    q = q_flat.reshape(N, 3)
    c = q[:, :2]
    oa, rp = params['opening_angle'], params['r_patch']

    pA, pB = patch_positions(c, q[:, 2], oa, rp)
    i_idx, j_idx = jnp.triu_indices(N, k=1)

    def morse(pi, pj, eps):
        return _patch_morse(pi, pj, L, eps, params['alpha'],
                            params['r_onset'], params['r_cutoff'])

    r_cc = jnp.sqrt(jnp.sum(minimum_image(c[i_idx] - c[j_idx], L) ** 2, axis=-1))
    v_rep = soft_sphere_repulsion(r_cc, 2.0 * rp, params['rep_A'])
    return jnp.sum(
        v_rep
        + morse(pA[i_idx], pA[j_idx], params['E_AA'])
        + morse(pB[i_idx], pB[j_idx], params['E_BB'])
        + morse(pA[i_idx], pB[j_idx], params['E_AB'])
        + morse(pB[i_idx], pA[j_idx], params['E_AB'])
    )


# ══════════════════════════════════════════════════════════════════════════
# 3. JAX-MD rigid-body pair energy (canonical MD)
# ══════════════════════════════════════════════════════════════════════════

def build_pair_energy_fn(
    thetas,
    eng_mat,
    box_size,
    *,
    rep_A,
    alpha_morse=ALPHA,
    r_onset=MORSE_R_ONSET,
    r_cutoff=MORSE_R_CUTOFF,
    center_radius=CENTER_RADIUS,
):
    """
    Build the periodic JAX-MD rigid-body energy function: soft-sphere core
    repulsion (core-core only, prefactor ``rep_A``) plus Morse patch attraction
    with per-patch-pair well depths ``eng_mat``.

    Parameters
    ----------
    thetas : (n_patch,) array — body-frame patch angles ``[0, opening_angle]``
    eng_mat : (n_patch, n_patch) array — symmetric Morse well-depth matrix
    box_size : float — periodic box side length
    rep_A : float — soft-sphere repulsion prefactor
    alpha_morse, r_onset, r_cutoff, center_radius : Morse / geometry parameters

    Returns
    -------
    (energy_fn, shift_fn)
        ``energy_fn(rigid_body_position) -> scalar`` and the periodic
        ``shift_fn`` for the integrator.
    """
    displacement, shift = space.periodic(box_size)
    n_species = 1 + len(thetas)

    morse_eps = jnp.pad(eng_mat, pad_width=(1, 0))
    soft_sphere_eps = jnp.zeros((n_species, n_species)).at[0, 0].set(rep_A)

    pair_soft = jmd_energy.soft_sphere_pair(
        displacement, species=n_species,
        sigma=center_radius * 2, epsilon=soft_sphere_eps, alpha=CORE_EXPONENT,
    )
    pair_morse = jmd_energy.morse_pair(
        displacement, species=n_species,
        sigma=0.0, epsilon=morse_eps, alpha=alpha_morse, r_onset=r_onset, r_cutoff=r_cutoff,
    )
    pair_fn = lambda R, **kw: pair_soft(R, **kw) + pair_morse(R, **kw)

    shape = thetas_to_shape(thetas, radius=center_radius)
    return rigid_body.point_energy(pair_fn, shape), shift


@jmd_dataclasses.dataclass
class PairLists:
    """The two Verlet lists of the neighbor-list energy: core-core pairs among the
    N particle centres, and inter-particle pairs among the 2N patches."""
    soft: partition.NeighborList
    morse: partition.NeighborList
    update_fn: Callable = jmd_dataclasses.static_field()

    @property
    def did_buffer_overflow(self):
        return self.soft.did_buffer_overflow | self.morse.did_buffer_overflow

    def update(self, body, **kwargs):
        return self.update_fn(body, self, **kwargs)


def build_pair_energy_fn_neighbor_list(
    thetas,
    eng_mat,
    box_size,
    *,
    rep_A,
    alpha_morse=ALPHA,
    r_onset=MORSE_R_ONSET,
    r_cutoff=MORSE_R_CUTOFF,
    center_radius=CENTER_RADIUS,
    dr_threshold=0.5,
    capacity_multiplier=2.0,
):
    """
    Neighbor-list twin of :func:`build_pair_energy_fn`: the same energy, summed
    over Verlet lists, so the cost per step is O(N).

    The dense energy runs every interaction over all point pairs, but only two
    kinds are non-zero: core repulsion between particle centres and Morse
    attraction between patches of different particles.  Here each gets its own
    list, over the N centres and over the 2N patches (same-particle patch pairs
    masked out), so the ~70% of pairs in a single all-points list that carry
    no force are never visited.  The patch pair inside one particle is a rigid-body
    constant; it is added back as ``N * E_intra`` so energies match the dense
    function exactly.

    ``dr_threshold`` is the skin: a list is rebuilt once any point has moved more
    than half of it.  Lists are built from points wrapped into the box (the cell
    list drops points outside ``[0, L)``).

    Returns
    -------
    (neighbor_fns, energy_fn, shift_fn)
        ``neighbor_fns.allocate(body, extra_capacity=0)`` / ``.update(body, lists)``
        act on the ``RigidBody`` and give a :class:`PairLists`;
        ``energy_fn(body, neighbor)`` -> scalar.
    """
    displacement, shift = space.periodic(box_size)
    L = float(box_size)
    n_patch = len(thetas)
    core_sigma = center_radius * 2
    if float(r_cutoff) > float(core_sigma):
        raise ValueError('lists are sized by the core diameter; Morse r_cutoff '
                         'must not exceed it')
    shape = thetas_to_shape(thetas, radius=center_radius)

    soft_list, morse_list, pair_energy = _centre_patch_lists(
        displacement, L, n_patch, eng_mat, rep_A=rep_A, alpha_morse=alpha_morse,
        r_onset=r_onset, r_cutoff=r_cutoff, core_sigma=core_sigma,
        dr_threshold=dr_threshold, capacity_multiplier=capacity_multiplier)

    def split(body):
        pts, _ = rigid_body.union_to_points(body, shape, None)
        pts = pts.reshape(-1, 1 + n_patch, 2)
        return pts[:, 0], pts[:, 1:].reshape(-1, 2)

    def split_wrapped(body):
        centres, patches = split(body)
        return jnp.mod(centres, L), jnp.mod(patches, L)

    def allocate(body, extra_capacity=0, **kwargs):
        centres, patches = split_wrapped(body)
        return PairLists(
            soft_list.allocate(centres, extra_capacity=extra_capacity, **kwargs),
            morse_list.allocate(patches, extra_capacity=extra_capacity, **kwargs),
            update_fn=update)

    def update(body, lists, **kwargs):
        centres, patches = split_wrapped(body)
        return PairLists(
            soft_list.update(centres, lists.soft, **kwargs),
            morse_list.update(patches, lists.morse, **kwargs),
            update_fn=update)

    # Energy of one isolated particle: its own patch pair, constant under rigid motion.
    dense_fn, _ = build_pair_energy_fn(
        thetas, eng_mat, box_size, rep_A=rep_A, alpha_morse=alpha_morse,
        r_onset=r_onset, r_cutoff=r_cutoff, center_radius=center_radius)
    E_intra = float(dense_fn(rigid_body.RigidBody(
        jnp.full((1, 2), L / 2), jnp.zeros(1))))

    def energy_fn(body, neighbor, **kwargs):
        centres, patches = split(body)
        return pair_energy(centres, patches, neighbor) + centres.shape[0] * E_intra

    return partition.NeighborListFns(allocate, update), energy_fn, shift


def _centre_patch_lists(displacement, L, n_patch, eng_mat, *, rep_A, alpha_morse,
                        r_onset, r_cutoff, core_sigma, dr_threshold,
                        capacity_multiplier):
    """The centre-centre and patch-patch Verlet lists shared by the rigid and the
    flexible neighbor-list energies, and ``pair_energy(centres, patches, lists)``
    (core repulsion + Morse between patches of different particles; ``patches``
    is ``(n_patch * N, 2)`` with each particle's patches consecutive)."""
    _, soft_fn = jmd_energy.soft_sphere_neighbor_list(
        displacement, L, sigma=core_sigma, epsilon=rep_A,
        alpha=CORE_EXPONENT, dr_threshold=dr_threshold,
    )
    _, morse_fn = jmd_energy.morse_neighbor_list(
        displacement, L, species=n_patch, sigma=0.0, epsilon=eng_mat,
        alpha=alpha_morse, r_onset=r_onset, r_cutoff=r_cutoff,
        dr_threshold=dr_threshold,
    )
    # The lists are built here with plain-float settings: jax-md's helpers hand
    # them jnp scalars, which jit cannot compare as static metadata when a second
    # system re-enters a cached jitted function.
    def different_particle(idx):
        n = idx.shape[0]
        same = idx // n_patch == (jnp.arange(n) // n_patch)[:, None]
        return jnp.where(same, n, idx)

    common = dict(capacity_multiplier=float(capacity_multiplier),
                  format=partition.OrderedSparse)
    soft_list = partition.neighbor_list(
        displacement, L, float(core_sigma), float(dr_threshold), **common)
    morse_list = partition.neighbor_list(
        displacement, L, float(r_cutoff), float(dr_threshold),
        custom_mask_function=different_particle, **common)

    def pair_energy(centres, patches, neighbor):
        patch_species = jnp.tile(jnp.arange(n_patch), centres.shape[0])
        return (soft_fn(centres, neighbor.soft)
                + morse_fn(patches, neighbor.morse, species=patch_species))

    return soft_list, morse_list, pair_energy


# ══════════════════════════════════════════════════════════════════════════
# 4. Elastic opening angle (flexible two-patch particles)
# ══════════════════════════════════════════════════════════════════════════

#: Stiffness (kT/rad^2) of the walls that keep each opening angle in
#: ``(OPENING_MIN, OPENING_MAX)``, matching the truncated Gaussian of
#: ``analysis.elastic_partition`` (run with ``theta_min=OPENING_MIN``).
OPENING_WALL = 1.0e3
#: Lower bound of the opening angle.  Below ~60 deg the two patches of a particle
#: are close enough to bind one partner patch together, and two particles can
#: collapse into a dimer whose four patches overlap (2 AB + AA + BB bonds), which
#: breaks the one-bond-per-patch cluster model.  60 deg (the triangle's angle)
#: keeps the patch sites at least one core radius apart.
OPENING_MIN = np.pi / 3
OPENING_MAX = np.pi


def opening_energy(opening, theta0, stiffness, wall=OPENING_WALL,
                   opening_min=OPENING_MIN, opening_max=OPENING_MAX):
    """Per-particle internal energy ``K/2 (theta - theta0)^2`` plus quadratic
    walls of stiffness ``wall`` outside ``(opening_min, opening_max)``.  numpy or
    jax arrays."""
    xp = _xp(opening)
    out_hi = xp.maximum(opening - opening_max, 0.0)
    out_lo = xp.maximum(opening_min - opening, 0.0)
    return (0.5 * stiffness * (opening - theta0) ** 2
            + 0.5 * wall * (out_hi ** 2 + out_lo ** 2))


def flexible_points(q, center_radius=CENTER_RADIUS):
    """Centres ``(N, 2)`` and patches ``(2N, 2)`` (A_0, B_0, A_1, B_1, ...) of the
    flexible state ``q = (x, y, orientation, opening)``: patch A along the
    orientation, patch B ``opening`` counter-clockwise from it."""
    c, phi, th = q[:, :2], q[:, 2], q[:, 3]
    a = c + center_radius * jnp.stack([jnp.cos(phi), jnp.sin(phi)], axis=-1)
    b = c + center_radius * jnp.stack([jnp.cos(phi + th), jnp.sin(phi + th)], axis=-1)
    return c, jnp.stack([a, b], axis=1).reshape(-1, 2)


def flexible_shift(box_size):
    """``shift_fn(q, dq)`` for the flexible state: periodic in the centre, free in
    the two angles."""
    _, periodic_shift = space.periodic(box_size)

    def shift(q, dq, **kwargs):
        return jnp.concatenate([periodic_shift(q[:, :2], dq[:, :2], **kwargs),
                                q[:, 2:] + dq[:, 2:]], axis=1)
    return shift


def build_flexible_energy_fn(eng_mat, box_size, *, theta0, stiffness, rep_A,
                             wall=OPENING_WALL, opening_min=OPENING_MIN,
                             opening_max=OPENING_MAX, alpha_morse=ALPHA,
                             r_onset=MORSE_R_ONSET, r_cutoff=MORSE_R_CUTOFF,
                             center_radius=CENTER_RADIUS):
    """
    Dense O(N^2) energy of flexible two-patch particles (the reference for the
    neighbor-list version): soft-sphere core repulsion between centres, Morse
    attraction between patches of different particles with depths ``eng_mat``
    (2x2, A/B), and :func:`opening_energy` per particle.

    Returns ``(energy_fn, shift_fn)`` acting on ``q`` of shape ``(N, 4)``.
    """
    displacement, _ = space.periodic(box_size)
    eng_mat = jnp.asarray(eng_mat)
    d_map = space.map_product(space.metric(displacement))

    def energy_fn(q, **kwargs):
        centres, patches = flexible_points(q, center_radius)
        n = centres.shape[0]
        r_cc = d_map(centres, centres)
        core = soft_sphere_repulsion(jnp.where(jnp.eye(n, dtype=bool), 10.0 * center_radius, r_cc),
                                     2.0 * center_radius, rep_A)
        r_pp = d_map(patches, patches)
        owner = jnp.arange(2 * n) // 2
        kind = jnp.arange(2 * n) % 2
        eps = eng_mat[kind[:, None], kind[None, :]]
        other = owner[:, None] != owner[None, :]
        morse = jnp.where(other, smooth_cutoff_weight(r_pp, r_onset, r_cutoff)
                          * morse_well(r_pp, eps, alpha_morse), 0.0)
        return (0.5 * jnp.sum(core) + 0.5 * jnp.sum(morse)
                + jnp.sum(opening_energy(q[:, 3], theta0, stiffness, wall,
                                         opening_min, opening_max)))

    return energy_fn, flexible_shift(box_size)


def build_flexible_energy_fn_neighbor_list(eng_mat, box_size, *, theta0, stiffness,
                                           rep_A, wall=OPENING_WALL,
                                           opening_min=OPENING_MIN, opening_max=OPENING_MAX,
                                           alpha_morse=ALPHA,
                                           r_onset=MORSE_R_ONSET, r_cutoff=MORSE_R_CUTOFF,
                                           center_radius=CENTER_RADIUS,
                                           dr_threshold=0.5, capacity_multiplier=2.0):
    """
    Neighbor-list twin of :func:`build_flexible_energy_fn` (same energy, O(N) per
    step), with the centre-centre and patch-patch lists of
    :func:`build_pair_energy_fn_neighbor_list`.

    Returns ``(neighbor_fns, energy_fn, shift_fn)``; ``neighbor_fns`` and
    ``energy_fn(q, neighbor)`` act on ``q`` of shape ``(N, 4)``.
    """
    displacement, _ = space.periodic(box_size)
    L = float(box_size)
    core_sigma = center_radius * 2
    if float(r_cutoff) > float(core_sigma):
        raise ValueError('lists are sized by the core diameter; Morse r_cutoff '
                         'must not exceed it')
    soft_list, morse_list, pair_energy = _centre_patch_lists(
        displacement, L, 2, jnp.asarray(eng_mat), rep_A=rep_A, alpha_morse=alpha_morse,
        r_onset=r_onset, r_cutoff=r_cutoff, core_sigma=core_sigma,
        dr_threshold=dr_threshold, capacity_multiplier=capacity_multiplier)

    def wrapped(q):
        centres, patches = flexible_points(q, center_radius)
        return jnp.mod(centres, L), jnp.mod(patches, L)

    def allocate(q, extra_capacity=0, **kwargs):
        centres, patches = wrapped(q)
        return PairLists(
            soft_list.allocate(centres, extra_capacity=extra_capacity, **kwargs),
            morse_list.allocate(patches, extra_capacity=extra_capacity, **kwargs),
            update_fn=update)

    def update(q, lists, **kwargs):
        centres, patches = wrapped(q)
        return PairLists(
            soft_list.update(centres, lists.soft, **kwargs),
            morse_list.update(patches, lists.morse, **kwargs),
            update_fn=update)

    def energy_fn(q, neighbor, **kwargs):
        centres, patches = flexible_points(q, center_radius)
        return (pair_energy(centres, patches, neighbor)
                + jnp.sum(opening_energy(q[:, 3], theta0, stiffness, wall,
                                         opening_min, opening_max)))

    return partition.NeighborListFns(allocate, update), energy_fn, flexible_shift(box_size)
