#!/bin/bash
#SBATCH -J FeRh_strain           # Job name
#SBATCH -o FeRh_%j.out          # Output file name (%j expands to jobID)
#SBATCH -e FeRh_%j.err          # Error file name (%j expands to jobID)
#SBATCH -p skx-normal           # Queue (partition) name - Stampede3 Skylake nodes
#SBATCH -N 2                    # Total number of nodes
#SBATCH -n 96                   # Total number of MPI tasks (48 cores per SKX node)
#SBATCH -t 24:00:00             # Run time (hh:mm:ss)
#SBATCH -A TG-DMR180025         # Allocation name (replace with your allocation)
#SBATCH --mail-type=all         # Send email at begin and end of job
#SBATCH --mail-user=your_email@domain.com  # Email address (replace with yours)

# Load required modules on Stampede3
module purge
module load intel/19.1.1
module load impi/19.0.9
module load python3/3.9.7
module load vasp/6.3.2

# Set environment variables
export OMP_NUM_THREADS=1
export VASP_PP_PATH=$WORK/potcars  # Path to your POTCAR directory
export PYTHONPATH=$HOME/.local/lib/python3.9/site-packages:$PYTHONPATH

# Create a Python virtual environment if it doesn't exist
if [ ! -d "$HOME/ferh_env" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv $HOME/ferh_env
fi

# Activate virtual environment
source $HOME/ferh_env/bin/activate

# Install required packages if not already installed
pip install --upgrade pip
pip install -r requirements.txt

# Set up VASP command for the workflow
export VASP_COMMAND="ibrun -n $SLURM_NTASKS vasp_std"

# Update the POTCAR_DIR in main.py to point to your POTCAR directory
sed -i "s|POTCAR_DIR = \"/path/to/your/potcars\"|POTCAR_DIR = \"$VASP_PP_PATH\"|g" main.py
sed -i "s|VASP_CMD = \"vasp_std\"|VASP_CMD = \"$VASP_COMMAND\"|g" main.py

# Print job information
echo "Job started at: $(date)"
echo "Running on nodes: $SLURM_JOB_NODELIST"
echo "Number of tasks: $SLURM_NTASKS"
echo "Working directory: $(pwd)"

# Run the main Python workflow
echo "Starting FeRh strain workflow..."
python3 main.py

# Run any additional analysis or plotting
if [ -f "plot.py" ]; then
    echo "Running plotting script..."
    python3 plot.py
fi

echo "Job completed at: $(date)"

# Deactivate virtual environment
deactivate