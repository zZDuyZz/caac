#!/usr/bin/env bash
# =============================================================================
# ONE COMMAND FOR ALL OF SESSION 2 (setup + smoke + pool test + A3 + A4 + collect results)
#
#   cd /workspace && git clone https://github.com/zZDuyZz/caac.git && cd caac
#   tmux new -s caac 'bash session2_all.sh 2>&1 | tee /workspace/s2.log'
#
# Results leave the machine as a tarball (scp). Do NOT put a GH_TOKEN/PAT on the rented machine.
# Leave tmux with the job running: Ctrl+b then d.  Come back: tmux attach -t caac.
# Rerun the same command after an interruption -> finished stages are skipped, an unfinished pool resumes.
# =============================================================================
set -uo pipefail
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
echo "GPU: $GPU"
# (the GPU type is no longer checked; every pool of one run must use the same GPU type)
cd /workspace/caac
if [ ! -f /workspace/.s2_setup_done ]; then
  # pipefail: the status is that of session2_setup.sh (set -e inside), not of tee
  if bash session2_setup.sh 2>&1 | tee /workspace/s2_setup.log; then
    touch /workspace/.s2_setup_done
  else
    echo "!!!!!! SETUP FAILED: see /workspace/s2_setup.log. STOP (no generation time spent yet). !!!!!!"; exit 1
  fi
fi
exec bash session2_run.sh
