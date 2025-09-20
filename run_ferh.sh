#!/bin/bash

# FeRh Strain Study - Job Submission and Management Script
# Usage: ./run_ferh.sh [submit|status|cancel|setup]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLURM_SCRIPT="run_ferh_stampede3.slurm"
JOB_NAME="FeRh_strain"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_usage() {
    echo "Usage: $0 [command]"
    echo ""
    echo "Commands:"
    echo "  submit   - Submit the SLURM job"
    echo "  status   - Check job status"
    echo "  cancel   - Cancel running job"
    echo "  setup    - Set up environment and check prerequisites"
    echo "  clean    - Clean up output files"
    echo "  help     - Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 setup    # First time setup"
    echo "  $0 submit   # Submit job to queue"
    echo "  $0 status   # Check if job is running"
}

setup_environment() {
    echo -e "${BLUE}Setting up FeRh calculation environment...${NC}"
    
    # Check if we're on Stampede3
    if [[ ! $(hostname) =~ stampede3 ]]; then
        echo -e "${YELLOW}Warning: This script is designed for Stampede3. You may need to modify module loads.${NC}"
    fi
    
    # Check for required files
    if [[ ! -f "$SCRIPT_DIR/main.py" ]]; then
        echo -e "${RED}Error: main.py not found in $SCRIPT_DIR${NC}"
        exit 1
    fi
    
    if [[ ! -f "$SCRIPT_DIR/requirements.txt" ]]; then
        echo -e "${RED}Error: requirements.txt not found in $SCRIPT_DIR${NC}"
        exit 1
    fi
    
    if [[ ! -f "$SCRIPT_DIR/$SLURM_SCRIPT" ]]; then
        echo -e "${RED}Error: $SLURM_SCRIPT not found in $SCRIPT_DIR${NC}"
        exit 1
    fi
    
    # Check POTCAR directory
    if [[ -z "$VASP_PP_PATH" ]]; then
        echo -e "${YELLOW}Warning: VASP_PP_PATH not set. Please set it to your POTCAR directory.${NC}"
        echo "Example: export VASP_PP_PATH=\$WORK/potcars"
    else
        echo -e "${GREEN}POTCAR path set to: $VASP_PP_PATH${NC}"
        if [[ ! -d "$VASP_PP_PATH" ]]; then
            echo -e "${RED}Warning: POTCAR directory $VASP_PP_PATH does not exist${NC}"
        fi
    fi
    
    # Make scripts executable
    chmod +x "$SCRIPT_DIR/$SLURM_SCRIPT"
    chmod +x "$SCRIPT_DIR/run_ferh.sh"
    
    echo -e "${GREEN}Setup complete!${NC}"
    echo ""
    echo "Next steps:"
    echo "1. Ensure your POTCAR files are in \$VASP_PP_PATH"
    echo "2. Update your allocation name in $SLURM_SCRIPT"
    echo "3. Update your email address in $SLURM_SCRIPT"
    echo "4. Run: $0 submit"
}

submit_job() {
    echo -e "${BLUE}Submitting FeRh strain calculation job...${NC}"
    
    cd "$SCRIPT_DIR"
    
    # Check if job is already running
    if squeue -u $USER --name=$JOB_NAME --noheader | grep -q $JOB_NAME; then
        echo -e "${YELLOW}Warning: Job $JOB_NAME is already running or queued.${NC}"
        echo "Use '$0 status' to check job status or '$0 cancel' to cancel it."
        return 1
    fi
    
    # Submit the job
    JOB_ID=$(sbatch $SLURM_SCRIPT | awk '{print $4}')
    
    if [[ -n "$JOB_ID" ]]; then
        echo -e "${GREEN}Job submitted successfully!${NC}"
        echo "Job ID: $JOB_ID"
        echo "Job name: $JOB_NAME"
        echo ""
        echo "Monitor job with: $0 status"
        echo "View output with: tail -f FeRh_${JOB_ID}.out"
        echo "View errors with: tail -f FeRh_${JOB_ID}.err"
    else
        echo -e "${RED}Failed to submit job${NC}"
        return 1
    fi
}

check_status() {
    echo -e "${BLUE}Checking job status...${NC}"
    
    # Check for running/queued jobs
    JOBS=$(squeue -u $USER --name=$JOB_NAME --format="%.10i %.12j %.8T %.10M %.6D %R" --noheader)
    
    if [[ -n "$JOBS" ]]; then
        echo "Current jobs:"
        echo "   JOBID       NAME     STATE       TIME  NODES NODELIST(REASON)"
        echo "$JOBS"
    else
        echo "No running or queued jobs found."
        
        # Check for recent completed jobs
        echo ""
        echo "Recent completed jobs (last 24 hours):"
        sacct -u $USER --name=$JOB_NAME --starttime=now-1day --format=JobID,JobName,State,ExitCode,Start,End,Elapsed --noheader | head -5
    fi
    
    # Check for output files
    echo ""
    echo "Output files in current directory:"
    ls -lt FeRh_*.out FeRh_*.err 2>/dev/null | head -3 || echo "No output files found."
}

cancel_job() {
    echo -e "${BLUE}Canceling FeRh jobs...${NC}"
    
    JOB_IDS=$(squeue -u $USER --name=$JOB_NAME --format="%.10i" --noheader)
    
    if [[ -n "$JOB_IDS" ]]; then
        for job_id in $JOB_IDS; do
            echo "Canceling job $job_id..."
            scancel $job_id
        done
        echo -e "${GREEN}Jobs canceled.${NC}"
    else
        echo "No running jobs found to cancel."
    fi
}

clean_outputs() {
    echo -e "${BLUE}Cleaning up output files...${NC}"
    
    echo "Removing SLURM output files..."
    rm -f FeRh_*.out FeRh_*.err
    
    echo "Removing calculation directories..."
    rm -rf FeRh_strain_study/
    
    echo -e "${GREEN}Cleanup complete.${NC}"
}

# Main script logic
case "${1:-help}" in
    submit)
        submit_job
        ;;
    status)
        check_status
        ;;
    cancel)
        cancel_job
        ;;
    setup)
        setup_environment
        ;;
    clean)
        clean_outputs
        ;;
    help|--help|-h)
        print_usage
        ;;
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        echo ""
        print_usage
        exit 1
        ;;
esac