#!/bin/bash

sbatch <<EOT
#!/bin/bash

#SBATCH --account="${11}"
#SBATCH -J predictions_experiment_v1
#SBATCH --partition="$3"
#SBATCH --exclusive
#SBATCH -t $4:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=$5/slurm-execution-%j.out

module purge
module load any/python/3.8.3-conda

$6/unified_experiments/run_prediction_experiment.sh $1 $2 $5 $6 $7 $8 $9 ${10}
EOT
