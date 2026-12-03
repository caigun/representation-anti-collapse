# Repository workflow

- Use English for tracked source, comments, documentation, job messages, and commit messages.
- Keep collaborator-specific usernames, Slurm accounts, paths, and credentials in local configuration. Use `hpc.env.example` as the template and keep personal configuration, datasets, checkpoints, and raw logs out of Git.
- Create an `experiment/<method>` branch from `main` before making changes or running a new method. This includes changes to regularizers, objectives, or experimental variants.
- Commit the experiment code and configuration before submission. Keep outputs in an experiment-specific `HPC_RUN_DIR` and record the commit, seed, and configuration with the run.
- Keep each submitted job's checkout on its original branch through completion. Use a separate Git worktree when another job is queued or running from the current checkout.
- Keep comparison and tuning on the validation split. Use the reserved test split after the evaluation protocol is fixed.
