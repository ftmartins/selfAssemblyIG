#!/bin/bash
# submit_nvt_elastic.sh — SLURM array: canonical MD of particles with an elastic
# opening angle, sweeping the design angle theta_0 from two starts.
#
# Checks the partition-function phase diagram of the elastic, mixed-bond model
# (analysis/mixed_partition.py, theta_min = 60 deg) at one (K, lambda, E_AB):
# defaults K = 3 kT/rad^2, E_AA = E_BB = lambda * E_AB with lambda = 0.5, E_AB = 20,
# area fraction 0.1 (the phi of the maps).
#
# Tasks run over angles x starts (start fastest): every theta_0 is simulated from
# a dispersed start and from pre-assembled rings.  At E_AB = 20 bonds rarely break
# on MD time scales, so agreement between the two starts is the equilibration
# check; where they disagree they bracket the equilibrium answer.
#   default: 13 angles (80..140 by 5) x 2 starts = 26 tasks -> --array=0-25
#
# Runs resume from their checkpoint (--resume), so a requeued, timed-out or
# resubmitted task continues; raise N_PROD and resubmit to extend.
#
# Usage (everything overridable from the environment):
#   sbatch simulation/runners/slurm/submit_nvt_elastic.sh
#   K=3 LAMBDA=0.5 E_AB=20 N_PROD=40000000 sbatch simulation/runners/slurm/submit_nvt_elastic.sh
#   ANGLES="100 105 110 115" STARTS="dispersed" sbatch --array=0-3 simulation/runners/slurm/submit_nvt_elastic.sh
# Pre-assembled rings default to the size matching each theta_0; RING_SIZE=3 forces
# 3-rings for every task (e.g. to start from the K = 3 prediction instead).
# On a GPU (Langevin has no Nose-Hoover chain, the part that dominates a GPU step):
#   PLAT=gpu sbatch --partition=liu_titan --qos=liu --gres=gpu:1 --cpus-per-task=2 \
#        simulation/runners/slurm/submit_nvt_elastic.sh
#
# Cost (CPU, one core, N = 1000, phi = 0.1): ~2 ms per step, so the default
# 2e7 steps (2e4 time units at dt = 1e-3) take ~12 h.
#
#SBATCH -t 2-00:00:00
#SBATCH --qos=low
#SBATCH --partition=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --array=0-25
#SBATCH --requeue
#SBATCH --job-name=NVTelastic
#SBATCH --output=Logs/NVTelastic_%A_%a.out
#SBATCH --error=Logs/NVTelastic_%A_%a.err

N=${N:-1000}
PHI=${PHI:-0.1}                    # area fraction (the partition-function maps use 0.1)
K=${K:-3}                          # opening-angle stiffness, kT/rad^2
LAMBDA=${LAMBDA:-0.5}              # E_AA = E_BB = LAMBDA * E_AB
E_AB=${E_AB:-20}
OPENING_MIN=${OPENING_MIN:-1.0471975511965976}   # pi/3: lower wall of every opening angle
N_PROD=${N_PROD:-20000000}         # MD steps
DT=${DT:-1e-3}
SAMPLE_INTERVAL=${SAMPLE_INTERVAL:-10000}
CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-500000}
GAMMA=${GAMMA:-1.0}                # Langevin friction
SEED=${SEED:-42}
PLAT=${PLAT:-cpu}
RING_SIZE=${RING_SIZE:-}           # pre-assembled ring size (empty: match theta_0)
E_LIKE=$(python3 -c "print(${LAMBDA} * ${E_AB})")
OUT_DIR=${OUT_DIR:-/data2/shared/felipetm/selfAssembly/elastic_K${K}_lam${LAMBDA}_EAB${E_AB}_N${N}_phi${PHI}_${N_PROD}steps}

read -a ANGLES_DEG <<< "${ANGLES:-80 85 90 95 100 105 110 115 120 125 130 135 140}"
read -a START_LIST <<< "${STARTS:-dispersed preassembled}"
N_STARTS=${#START_LIST[@]}
ANGLE_DEG=${ANGLES_DEG[$(( SLURM_ARRAY_TASK_ID / N_STARTS ))]}
START=${START_LIST[$(( SLURM_ARRAY_TASK_ID % N_STARTS ))]}
if [ -z "${ANGLE_DEG}" ]; then
    echo "task ${SLURM_ARRAY_TASK_ID} is beyond the grid (${#ANGLES_DEG[@]} angles x ${N_STARTS} starts)"
    exit 0
fi
OPENING_ANGLE=$(python3 -c "import math; print(math.radians(${ANGLE_DEG}))")
BOX_AREA=$(python3 -c "import math; print(${N} * math.pi / ${PHI})")
RING_ARG=""
TAG=${START}
if [ "${START}" = preassembled ] && [ -n "${RING_SIZE}" ]; then
    RING_ARG="--preassembled_ring_size ${RING_SIZE}"
    TAG=preassembled${RING_SIZE}
fi

cd $SLURM_SUBMIT_DIR
mkdir -p Logs ${OUT_DIR}

eval "$(conda shell.bash hook)"
conda activate selfAssemblyIG
if [ "$PLAT" = cpu ]; then
    export JAX_PLATFORMS=cpu
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
fi

echo "Job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date)"
echo "theta0=${ANGLE_DEG} deg  start=${TAG}  K=${K}  E_AB=${E_AB}  E_AA=E_BB=${E_LIKE}"
echo "N=${N}  phi=${PHI}  box_area=${BOX_AREA}  steps=${N_PROD}  dt=${DT}  platform=${PLAT}"

python simulation/runners/run.py --ensemble canonical \
    --opening_angle ${OPENING_ANGLE} \
    --E_AB ${E_AB} --E_AA ${E_LIKE} --E_BB ${E_LIKE} \
    --opening_stiffness ${K} --opening_min ${OPENING_MIN} \
    --thermostat langevin --langevin_gamma ${GAMMA} \
    --box_area ${BOX_AREA} --N ${N} --dt ${DT} \
    --n_equil 0 --n_prod ${N_PROD} \
    --sample_interval ${SAMPLE_INTERVAL} --checkpoint_interval ${CHECKPOINT_INTERVAL} \
    --initial_condition ${START} ${RING_ARG} \
    --seed ${SEED} --resume \
    --output ${OUT_DIR}/theta${ANGLE_DEG}_${TAG}_seed${SEED}.h5

echo "Task ${SLURM_ARRAY_TASK_ID} finished at $(date)"
