#!/bin/bash

sbatch <<EOT
#!/bin/bash

#SBATCH --account="${11}"
#SBATCH -J predictions_experiment_v1
#SBATCH --partition="$3"
#SBATCH -t $4:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=$5/slurm-execution-%j.out

module purge
module load any/python/3.8.3-conda

$6/experiments/1m_clust_asgmnt_exp.sh $1 $2 $5 $6 $7 $8 $9 ${10} ${12}
EOT
