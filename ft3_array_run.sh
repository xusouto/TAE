#!/bin/bash
#SBATCH -J tae_gpu
#SBATCH --time=5:00:00
#SBATCH --ntasks=1
#SBATCH --array=1-1%1
#SBATCH --gres=gpu:a100:1 
#SBATCH -c 32               # Cores per task requested
#SBATCH --mem=100G 

module load cesga/2020 gcc/system openmpi/4.1.4_ft3_cuda qiskit/1.2.4-aer-gpu-cu11-3.9.9 
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi || true

python - <<'PY'
from qiskit_aer import AerSimulator
backend = AerSimulator()
print("Aer available devices:", backend.available_devices())
print("Aer available methods:", backend.available_methods())
PY

TAE_DIR="$SLURM_SUBMIT_DIR"
cd "$TAE_DIR" || exit 1
export PYTHONPATH="$TAE_DIR:$PYTHONPATH"

id=$SLURM_ARRAY_TASK_ID

# --- Parameter sweep ---
param_file="$TAE_DIR/params/param_tae_only30.txt"
param_combination=$(sed -n "${id}p" "$param_file")

instance=$(echo $param_combination | cut -d ' ' -f1)  # First column is instance
seed=$(echo $param_combination | cut -d ' ' -f2)      # Second column is seed
depth=$(echo $param_combination | cut -d ' ' -f3)     # Third column is depth

echo "Task ID: $id, Depth: $depth", Seed: $seed, Instance: $instance

# --- Method ---
ENTRY="${ENTRY:-TAE}"                                 # tae.py|wstae.py
METHOD="${METHOD:-differential}"                      # differential|sinusoidal|linear|alpha_spline|singular|pool|ramdomized
SHOTS="${SHOTS:-10000}"
THREADS="${THREADS:-1}"
AER_THREADS="${AER_THREADS:-1}"
FLAG="${FLAG:-STANDARD}"                              # STANDARD|CUNQA
PROBLEM="${PROBLEM:-MAXCUT}"  
NUM_QPUS="${NUM_QPUS:-4}"  

# --- Optional args ---
TROTTER="${TROTTER:-}"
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
         --method differential --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM" --num_qpus "$NUM_QPUS")
    srun --export=ALL "${cmd[@]}"
    ;;

  sinusoidal)
    cmd=(python scripts/tae.py --seed "$seed" --depth 15 --n 25 --instance "$instance"
         --method sinusoidal --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;

  linear)
    cmd=(python scripts/tae.py --seed "$seed" --depth 15 --n 25 --instance "$instance"
         --method linear --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;

  alpha_spline)
    cmd=(python scripts/tae.py --seed "$seed" --depth "$depth" --n 15 --instance "$instance"
         --method alpha_spline --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd true --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM")
    [ -n "$TROTTER" ] && cmd+=(--trotter "$TROTTER")
    [ -n "$X" ] && cmd+=(--x $X)
    [ -n "$Y" ] && cmd+=(--y $Y)
    [ -n "$BIASRUNS" ] && cmd+=(--bias_runs "$BIASRUNS")
    srun --export=ALL "${cmd[@]}"
    ;;

  singular)
    cmd=(python scripts/tae.py --seed "$seed" --depth 15 --n 25 --instance "$instance"
         --method singular --type "$ENTRY" --shots "$SHOTS" --threads "$THREADS" --cd "$CD" --gpu "$GPU" --aer_threads "$AER_THREADS" --flag "$FLAG" --problem "$PROBLEM" --num_qpus "$NUM_QPUS")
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

