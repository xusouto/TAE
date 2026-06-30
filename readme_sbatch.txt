
Examples for running TAE script:

ADD --export=ALL,.... before the rest of the arguments
--------------------------------------------------------------------------------------------------------------------------------------------

# Differential splines - no additional arguments required 
--------------------------------------------------------------------------------------------------------------------------------------------
sbatch --export=METHOD=differential array_run.sh                       (TAE)
sbatch --export=METHOD=differential,CD=true array_run.sh               (CDTAE)
sbatch --export=METHOD=differential,CD=true,GPU=true,SHOTS=20000 ft3_array_run.sh  

# Pool evaluation - trotter step is optional 
--------------------------------------------------------------------------------------------------------------------------------------------
sbatch --export=METHOD=pool,TROTTER=0.12,POOL_JSON=params/pool.json array_run.sh
sbatch --export=METHOD=pool,POOL_JSON=params/pool.json array_run.sh

# Sinusoidal scheduler - trotter step is optional
--------------------------------------------------------------------------------------------------------------------------------------------
sbatch --export=METHOD=sinusoidal array_run.sh
sbatch --export=METHOD=sinusoidal,TROTTER=0.12  array_run.sh

# Linear scheduler - trotter step is optional
--------------------------------------------------------------------------------------------------------------------------------------------
sbatch --export=METHOD=linear array_run.sh

# Singular - specify spline, trotter step or both
--------------------------------------------------------------------------------------------------------------------------------------------
sbatch --export=METHOD=singular,X="0.1 0.2 0.3 0.4",Y="0.5 0.6 0.7 0.8" array_run.sh
sbatch --export=METHOD=singular,X="0.1 0.2 0.3 0.4",Y="0.5 0.6 0.7 0.8",TROTTER=0.12  array_run.sh
sbatch --export=METHOD=singular,TROTTER=0.12  array_run.sh

# Differential spline optimization for alpha (counterdiabatic only)
--------------------------------------------------------------------------------------------------------------------------------------------
sbatch --export=METHOD=alpha_spline,X="0.1 0.2 0.3 0.4",Y="0.5 0.6 0.7 0.8",TROTTER=0.12  array_run.sh

# Randomized splines optimization
--------------------------------------------------------------------------------------------------------------------------------------------
sbatch --export=METHOD=randomized,ITERATIONS=100,EPOCHS=5,MUTATION=5,TROTTER=0.12  array_run.sh


# Running options and algorithm tweaks
--------------------------------------------------------------------------------------------------------------------------------------------
* counterdiabatic -> add CD=true,false (false is default, except for alpha_spline which is always CD)
    \____ example: sbatch --export=METHOD=singular,TROTTER=0.12,CD=true  array_run.sh


* run with GPUs -> add GPU=true,false (false is default) (only works in ft3 gpu nodes, same class for both clusters)
    \____ example: sbatch --export=METHOD=singular,TROTTER=0.12,GPU=true  ft3_array_run.sh 
                                                                            \_____ different .sh file to launch

* warm-start -> add ENTRY=WS (TAE is deafult, no warm-start)
    \____ example: sbatch --export=METHOD=singular,TROTTER=0.12,ENTRY=WS array_run.sh
    \____ to parse the regularization parameter eps (set to 0.25): it is required to modify it in tae.py sorry :_(

* bias-field -> add ENTRY=BIAS (TAE is deafult, no bias)
    \____ example: sbatch --export=METHOD=singular,TROTTER=0.12,ENTRY=BIAS,BIASRUNS=10 array_run.sh
                                                                             \____ to apply antibias field set the bias runs negative

* differential evolution needs to be configured from TAE class manually 
--------------------------------------------------------------------------------------------------------------------------------------------

sbatch --export=ALL,METHOD=singular,X="0.509 0.798 0.970 0.916",Y="0.259 0.202 0.323 0.626",PROBLEM=MAXCUT,THREADS=1,AER_THREADS=60,FLAG=CUNQA,NUM_QPUS=8,ENTRY=QPE,TROTTER=0.18 array_run.sh

sbatch --export=ALL,METHOD=differential,PROBLEM=MAXCUT,THREADS=1,AER_THREADS=60,FLAG=CUNQA,NUM_QPUS=1,ENTRY=WS array_run.sh

sbatch --export=ALL,METHOD=singular,X="0.509 0.798 0.970 0.916",Y="0.259 0.202 0.323 0.626",PROBLEM=CUSTOM,THREADS=1,AER_THREADS=60,FLAG=CUNQA,NUM_QPUS=6,ENTRY=QPE,TROTTER=0.18 array_run.sh

sbatch --export=ALL,METHOD=singular,X="0.9775687761675432 0.20475565769812581 0.6885926840346018 0.8567603844570845",Y="0.621871740227255 0.5058666001765884 0.4890861094552811 0.14703586136863567",TROTTER=0.25,PROBLEM=MAXCUT,THREADS=1,AER_THREADS=60,ENTRY=TAE,FLAG=CUNQA,NUM_QPUS=1,NOISE=true,SHOTS=10000 array_run.sh


n15 --> sbatch --export=ALL,METHOD=singular,X="0.1928293787376429 0.5727058195236143 0.5451430119077787 0.9780812574753319",Y="0.08878305213548487 0.30483142025136245 0.0433639922087794 0.07539999792828361",PROBLEM=MAXCUT,THREADS=1,AER_THREADS=64,FLAG=CUNQA,NUM_QPUS=1,ENTRY=TAE,TROTTER=0.19 array_run.sh

n10 --> sbatch --export=ALL,METHOD=singular,X="0.40012585206525153 0.6081085958044758 0.9161098242853586 0.9081284433002831",Y="0.25528964900542717 0.18956076007419692 0.21792775104888767 0.3806157626217744",PROBLEM=MAXCUT,THREADS=1,AER_THREADS=128,FLAG=CUNQA,NUM_QPUS=2,ENTRY=TAE,TROTTER=0.19 array_run.sh

n5 ---> sbatch --export=ALL,METHOD=singular,X="0.43894267666342546 0.6686533255392143 0.6382650964339515 0.81976409950678",Y="0.26892440755779173 0.4944471387836641 0.21658684153615448 0.40570609392205637",PROBLEM=MAXCUT,THREADS=1,AER_THREADS=128,FLAG=CUNQA,NUM_QPUS=2,ENTRY=TAE,TROTTER=0.19 array_run.sh
