# HPC assistant, Qwen3-8B student: training pipeline

The scripts that trained and evaluated the Qwen3-8B student on the Curiosity B300 cluster (Oct 30-31 2026). They build on `research/curiosity_pipeline` in pparitoshh/alembic. Paths are the Curiosity ones.
The scripts exactly as they ran are commit `18f593e`; bugs found in a later review are fixed since, and the published scores are unchanged.

Model and scores: https://huggingface.co/VaibhavKKM/hpc-assistant-qwen3-8b

Final result: thinking on 0.9091 and 0.9157 (mean 0.9124), thinking off 0.8746 and 0.8577, against 0.8665 and 0.8558 for the 4B release. The student learned from 136,300 question and answer pairs. The score is the mean of three test sets: Slurm dev (66 questions), Slurm (146) and GPU/MPI (106). Each score is a win rate against the base 4B closed-book answer, not accuracy. All runs are in `RESULTS.md`. The last round (`run_p.sh`) scored 0.9110 in one run, level with the published weights, so they stay; its weights were not uploaded.

| Script | What it does |
|---|---|
| `check_prompts.py` | Gate before training: template match, no think tokens in teacher output, held-out pattern count |
| `bakeoff.sh` | Controls and teacher candidates on the same evaluation |
| `run_8b.sh` | The 1.3 recipe from Qwen3-8B, then the thinking stage |
| `run_both4.sh` | The thinking stage on 4 GPUs |
| `run_extra.sh` | Extra rounds from the best model so far |
| `run_prod.sh` | Mentor cases and the European QA sweep, thinking off and on |
| `train_kd.py` | Full-parameter distillation, resumable, with a fit test on the longest sequence |
| `teacher_gen2.py` | Thinking-teacher answers, soft targets or re-tokenised text |
| `eval.sh`, `answer.py` | The evaluation, thinking off or on |
| `finalize.sh`, `report.py` | Results table, GGUF files, upload |

## Tests

The tests need no GPU, cluster or network: programs are replaced by small fakes, and `train_kd.py` trains a tiny random model on the CPU.

```bash
uv run --no-project --python 3.12 --with pytest,numpy,torch,transformers,accelerate pytest -q
```

Not covered: the vLLM, llama.cpp and Slurm steps on the real cluster.

## Licence

The model is under CC BY-NC-SA 4.0, which follows from its training data (`pipeline/MODEL_LICENSE`). The base model Qwen3-8B is under Apache 2.0.
