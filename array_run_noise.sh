#!/bin/bash
#SBATCH -J tae_mxc
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --array=1-120%7

#  sbatch --export=METHOD=sinusoidal,ENTRY=BIAS,SHOTS=10000,BIASRUNS=20,CD=true,TROTTER=0.25  array_run.sh
#  sbatch --export=METHOD=sinusoidal,ENTRY=TAE,SHOTS=10000,CD=true,TROTTER=0.25  array_run.sh

ml load qmio/hpc gcc/12.3.0 hpcx-ompi flexiblas/3.3.0 boost cmake/3.27.6 gcccore/12.3.0 eigen/5.0.0 ninja/1.9.0 nlohmann_json/3.12.0 pybind11/2.13.6-python-3.11.9 qiskit/1.2.4-python-3.11.9 networkx/3.3-python-3.11.9


# echo $(printenv | grep LD_LIBRARY_PATH) 243 
TAE_DIR="$SLURM_SUBMIT_DIR"
cd "$TAE_DIR" || exit 1
export PYTHONPATH="$TAE_DIR:$PYTHONPATH"

id=$SLURM_ARRAY_TASK_ID

# --- Parameter sweep ---
param_file="$TAE_DIR/params/param_tae_30.txt"
param_combination=$(sed -n "${id}p" "$param_file")

eval "set -- $param_combination"

instance="$1"
seed="$2"
depth="$3"
trotter="$4"

X="${5#X=}"
Y="${6#Y=}"

echo "instance=$instance"
echo "seed=$seed"
echo "depth=$depth"
echo "trotter=$trotter"
echo "X=$X"
echo "Y=$Y"

echo "Task ID: $id, Depth: $depth", Seed: $seed, Instance: $instance
echo $SLURM_CPUS_PER_TASK

# --- Method ---
ENTRY="${ENTRY:-TAE}"                                 # tae.py|wstae.py
METHOD="${METHOD:-differential}"                      # differential|sinusoidal|linear|alpha_spline|singular|pool|ramdomized
SHOTS="${SHOTS:-10000}"
THREADS="${THREADS:-1}"
AER_THREADS="${AER_THREADS:-1}"
FLAG="${FLAG:-STANDARD}"                              # STANDARD|CUNQA
PROBLEM="${PROBLEM:-MAXCUT}"  
NUM_QPUS="${NUM_QPUS:-4}"                            
NOISE="${NOISE:-false}"                            # true|false

# --- Optional args ---
TROTTER="${TROTTER:-$trotter}"
X="${X:-}"          
Y="${Y:-}"                                            # "0.5 0.6 0.7 0.8"
POOL_JSON="${POOL_JSON:-$TAE_DIR/params/pool.json}"
CD="${CD:-false}"
GPU="${GPU:-false}"
ITERATIONS="${ITERATIONS:-100}"
EPOCHS="${EPOCHS:-5}"
MUTATION="${MUTATION:-5}"
BIASRUNS="${BIASRUNS:-5}"

# --- Cases to srun ---
case "$METHOD" in
  differential)
    cmd=(python scripts/tae.py --seed "$seed" --depth "$depth" --n 15 --instance "$instance"
         --method differential --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM" --num_qpus "$NUM_QPUS" --noise "$NOISE")
    srun --export=ALL "${cmd[@]}"
    ;;

  sinusoidal)
    cmd=(python scripts/tae.py --seed "$seed" --depth "$depth" --n 15 --instance "$instance"
         --method sinusoidal --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM" --num_qpus "$NUM_QPUS" --noise "$NOISE")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;

  linear)
    cmd=(python scripts/tae.py --seed "$seed" --depth "$depth" --n 15 --instance "$instance"
         --method linear --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM" --num_qpus "$NUM_QPUS" --noise "$NOISE")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;

  alpha_spline)
    cmd=(python scripts/tae.py --seed "$seed" --depth "$depth" --n 15 --instance "$instance"
         --method alpha_spline --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd true --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM" --num_qpus "$NUM_QPUS" --noise "$NOISE")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$X" ] && cmd+=(--x $X)
    [ -n "$Y" ] && cmd+=(--y $Y)
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;

  singular)
    cmd=(python scripts/tae.py --seed "$seed" --depth "$depth" --n 6 --instance "$instance"
         --method singular --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM" --num_qpus "$NUM_QPUS" --noise "$NOISE")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$X" ] && cmd+=(--x $X)
    [ -n "$Y" ] && cmd+=(--y $Y)
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;

  pool)
    cmd=(python scripts/tae.py --seed "$seed" --depth "$depth" --n 15 --instance "$instance"
         --method pool --type "$ENTRY" --pool_json "$POOL_JSON" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;
  
  randomized)
    cmd=(python scripts/tae.py --seed "$seed" --depth 20 --n 25 --instance "$instance"
         --method randomized --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --iterations "$ITERATIONS" --epochs "$EPOCHS" --mutation "$MUTATION" --aer_threads "$AER_THREADS" --flag "$FLAG")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;

  *)
    echo "Unknown METHOD=$METHOD (use differential|sinusoidal|linear|alpha_spline|singular|pool|randomized)"
    exit 2
    ;;
esac

