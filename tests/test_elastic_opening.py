"""Elastic opening-angle model: energy, MD driver, trajectory store, bond graph."""
import numpy as np
import pytest

from base.jax_setup import configure_jax

configure_jax()

import jax.numpy as jnp  # noqa: E402
from jax_md import rigid_body  # noqa: E402

from analysis.bond_graph import classify_frame, yields  # noqa: E402
from base.energy import (OPENING_MIN, build_flexible_energy_fn,  # noqa: E402
                         build_flexible_energy_fn_neighbor_list, build_pair_energy_fn,
                         opening_energy)
from base.geometry import energy_matrix  # noqa: E402
from base.initial_conditions import preassembled_rings  # noqa: E402
from base.trajectory import TrajectoryWriter, open_trajectory  # noqa: E402

TH0 = np.deg2rad(105.0)
ENG = energy_matrix(jnp.array([10.0, 20.0, 10.0]))      # E_AA, E_AB, E_BB


def _ring_state(n=60, L=30.0, jitter=0.05, seed=0):
    pos, ori = preassembled_rings(n, L, TH0, seed=1)
    op = TH0 + jitter * np.random.default_rng(seed).standard_normal(len(ori))
    return jnp.asarray(np.column_stack([pos, ori, op])), L


def test_opening_energy_quadratic_and_walls():
    th = np.array([OPENING_MIN - 0.1, 1.5, np.pi + 0.1])
    e = opening_energy(th, 1.5, 3.0, wall=1e3)
    assert e[1] == 0.0
    assert e[0] == pytest.approx(0.5 * 3.0 * (OPENING_MIN - 0.1 - 1.5) ** 2 + 0.5 * 1e3 * 0.01)
    assert e[2] == pytest.approx(0.5 * 3.0 * (np.pi + 0.1 - 1.5) ** 2 + 0.5 * 1e3 * 0.01)


def test_neighbor_list_matches_dense():
    q, L = _ring_state()
    dense, _ = build_flexible_energy_fn(ENG, L, theta0=TH0, stiffness=3.0, rep_A=1e4)
    nf, nl, _ = build_flexible_energy_fn_neighbor_list(ENG, L, theta0=TH0, stiffness=3.0, rep_A=1e4)
    assert float(nl(q, nf.allocate(q))) == pytest.approx(float(dense(q)), rel=1e-10, abs=1e-8)


def test_reduces_to_rigid_energy_at_design_angle():
    """With every opening at theta0 the elastic energy is the rigid one minus the
    constant intra-particle patch term (masked in the elastic model)."""
    q, L = _ring_state(jitter=0.0)
    dense, _ = build_flexible_energy_fn(ENG, L, theta0=TH0, stiffness=3.0, rep_A=1e4)
    rig, _ = build_pair_energy_fn(jnp.array([0.0, TH0]), ENG, L, rep_A=1e4)
    one = float(rig(rigid_body.RigidBody(jnp.full((1, 2), L / 2), jnp.zeros(1))))
    rigid = float(rig(rigid_body.RigidBody(q[:, :2], q[:, 2]))) - len(q) * one
    assert float(dense(q)) == pytest.approx(rigid, rel=1e-10)


def test_trajectory_openings_roundtrip_and_truncation(tmp_path):
    p = tmp_path / 't.h5'
    with TrajectoryWriter(p, {'opening_angle': TH0, 'box_size': 10.0}) as w:
        for k in range(3):
            w.append_frame(np.zeros((4, 2)) + k, np.zeros(4), -1.0, k, openings=np.full(4, 1.0 + k))
            w.write_restart('production', k, [np.zeros(1)])
        w.append_frame(np.zeros((4, 2)), np.zeros(4), -1.0, 3, openings=np.full(4, 9.0))
    with TrajectoryWriter(p, resume=True) as w:          # frame after the restart is dropped
        assert w.n_frames('production') == 3
    with open_trajectory(p) as r:
        assert [f.openings[0] for f in r.frames('production')] == [1.0, 2.0, 3.0]
    with TrajectoryWriter(p, resume=True) as w, pytest.raises(ValueError):
        w.append_frame(np.zeros((4, 2)), np.zeros(4), 0.0, 9)      # openings are required


def test_bond_graph_per_particle_openings_and_like_bonds():
    # dimer bonded through A_0-A_1 only (patches facing), with per-particle openings
    pos = np.array([[5.0, 5.0], [7.0, 5.0]])
    ori = np.array([0.0, np.pi])                  # A of 0 points at 1, A of 1 points at 0
    opn = np.array([1.2, 2.0])
    s = classify_frame(pos, ori, 20.0, 1.9, openings=opn)
    assert s.particle_counts == {'monomer': 2}
    s = classify_frame(pos, ori, 20.0, 1.9, openings=opn, like_bonds=True)
    assert s.particle_counts == {'chain_2': 2}
    # an A-B dimer: B of 1 must face A of 0, so particle 1's orientation sets B at pi
    ori_ab = np.array([0.0, np.pi - opn[1]])
    s = classify_frame(pos, ori_ab, 20.0, 1.9, openings=opn)
    assert s.particle_counts == {'chain_2': 2}


def test_short_md_thermalises_free_openings(tmp_path):
    """No bonds: openings follow the truncated Gaussian, kinetic T = 1 (4 dof)."""
    from scipy.stats import truncnorm
    from base.initial_conditions import rsa_2d
    from base.params import SimpleParams
    from simulation.src.canonical_md import run_many_particle_md
    import jax

    N, L, K, th0 = 32, 150.0, 3.0, np.deg2rad(110)
    params = SimpleParams(kBT=1.0, E_RR=0.0, E_BB=0.0, E_RB=0.0, morse_a=7.0, morse_r0=0.0,
                          rep_A=1e4, rep_alpha=2.5, morse_rcut=0.38, r_patch=1.0)
    params.alpha = th0
    pos, ori = rsa_2d(N, L, seed=0, centered=False)
    path = tmp_path / 'free.h5'
    run_many_particle_md(N, L, params, 40_000, 1.0, jax.random.PRNGKey(0), 1e-3, pos, ori,
                         sample_interval=200, trajectory_path=str(path), precision='float64',
                         checkpoint_interval=20_000, opening_stiffness=K,
                         thermostat='langevin')
    r = open_trajectory(path)
    fr = r.frames('production')[40:]
    op = np.concatenate([f.openings for f in fr])
    s = 1 / np.sqrt(K)
    tn = truncnorm((OPENING_MIN - th0) / s, (np.pi - th0) / s, loc=th0, scale=s)
    assert op.mean() == pytest.approx(tn.mean(), abs=0.05)
    assert op.var() == pytest.approx(tn.var(), rel=0.25)
    ke = r.series('production', 'kinetic_energy')[40:].mean() / (2 * N)
    assert ke == pytest.approx(1.0, rel=0.1)
    assert r.attrs['opening_model'] == 'elastic' and r.attrs['thermostat'] == 'langevin_baoab'


def test_preassembled_elastic_rings_keep_their_bonds(tmp_path):
    """Regression for the neighbor-list refresh: deep bonds must hold."""
    from simulation.src.run import run_simulation
    path = tmp_path / 'rings.h5'
    run_simulation('canonical', str(path), opening_angle=np.deg2rad(108), E_AB=20.0,
                   E_AA=10.0, E_BB=10.0, box_area=60 * np.pi / 0.1, N=60, n_equil=0,
                   n_prod=10_000, sample_interval=2_000, seed=3, precision='float64',
                   initial_condition='preassembled', opening_stiffness=3.0,
                   checkpoint_interval=10_000)
    y = yields(str(path))
    assert y.particle_yield.get('ring_5', 0.0) > 0.95
