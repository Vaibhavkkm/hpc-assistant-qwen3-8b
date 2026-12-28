#!/bin/bash
# Report of every run, GGUF Q8 + Q4 of the published model, upload. The model card and licence on Hugging Face are kept.
source $HOME/cp/8b/bin/lib.sh; TASK=8b-final; R=$CP/8b/final; mkdir -p $R
python $CP/8b/bin/report.py > $R/RESULTS.md 2>> $CP/8b/logs/final.log || { log "STOP: report failed"; exit 1; }
log "report written: $R/RESULTS.md"
BEST=$(cat $R/FINAL_MODEL 2>/dev/null)
[ -d "$BEST" ] || { log "no final model"; exit 0; }
cd $CP/llama.cpp
# a failed or cut-off GGUF must not be published: stop instead
python convert_hf_to_gguf.py "$BEST" --outtype f16 --outfile $R/8b-f16.gguf >> $CP/8b/logs/final.log 2>&1 || { log "STOP: gguf convert failed"; exit 1; }
for q in Q8_0 Q4_K_M; do build/bin/llama-quantize $R/8b-f16.gguf $R/8b-$q.gguf $q >> $CP/8b/logs/final.log 2>&1 || { log "STOP: quantize $q failed"; exit 1; }; done
rm -f $R/8b-f16.gguf; ls -la $R >> $CP/8b/logs/final.log
# Upload (user: VaibhavKKM/hpc-assistant-qwen3-8b). Rounds continue until access ends: the token file is removed after the last one.
unset HF_HUB_OFFLINE; export HF_HOME=$CP/hf; REPO_ID=VaibhavKKM/hpc-assistant-qwen3-8b; S=$R/upload; rm -rf $S; mkdir -p $S/training $S/gguf
cp -L "$BEST"/* $S/; mv $R/8b-*.gguf $S/gguf/
# KD_TRAIN.json and SOUP.json name their inputs: without the home folder of the cluster account
python - $S <<'PY'
import os, sys
for f in ('KD_TRAIN.json', 'SOUP.json'):
    p = os.path.join(sys.argv[1], f)
    if os.path.exists(p):
        s = open(p).read()
        open(p, 'w').write(s.replace(os.path.expanduser('~') + '/', ''))
PY
cp $CP/8b/bin/*.py $CP/8b/bin/*.sh $CP/8b/bin/*.sbatch $CP/8b/bin/MODEL_LICENSE $S/training/; cp $R/RESULTS.md $S/RESULTS.md
PICK=$(basename $(dirname "$BEST")); TEACHER=$(cat $CP/exp8b/THINK_TEACHER 2>/dev/null || echo none)
{ printf -- '---\nlicense: cc-by-nc-sa-4.0\nbase_model: Qwen/Qwen3-8B\nlibrary_name: transformers\npipeline_tag: text-generation\ntags:\n- hpc\n- slurm\n---\n\n'
  printf '# HPC assistant, Qwen3-8B student\n\nQwen3-8B distilled from larger Qwen models for HPC and Slurm questions by the recipe of the 4B release VaibhavKKM/hpc-assistant-qwen3-4b. Published run: %s. Answer data: Qwen3-235B-A22B-Instruct-2507; `e8_both` adds a thinking stage from %s (final text only, no soft targets). Thinking is switched with the chat template argument `enable_thinking` (on by default).\n\n' "$PICK" "$TEACHER"
  printf '## How to read the scores\n\nEach score is a win rate, not accuracy: three judge models compare the answer with the closed-book answer of the base Qwen3-4B, in both orders, with a majority vote; ties count one half. Answers use retrieved documentation excerpts. Thinking is stripped before judging, and a reply whose thinking does not finish counts as a non-answer. Run-to-run noise of the same weights was about 0.01 (the 4B release scored 0.8665 and 0.8558), so small gaps mean little. e8_all (thinking off) was fixed in advance as the primary result; the other runs are extra candidates, so the best of them is a best-of-several figure.\n\nKnown limits: prompts over 10,000 tokens lost their start in thinking-off training (46 of 136,452 sequences); over-long thinking answers were skipped. Training prompts hold a few traces of the held-out Aalto family (about 3 per 30,000 sampled), as the 4B data does. Tool calling and the product test suites were not re-run for this model.\n\n'
  cat $R/RESULTS.md; printf '\nThe pipeline is in `training/`; GGUF files are in `gguf/`.\n'; } > $S/README.md
cp $CP/8b/bin/MODEL_LICENSE $S/LICENSE  # CC BY-NC-SA 4.0, from the training data; only the base model is Apache-2.0
grep -rlE 'hf_[A-Za-z0-9]{20,}' $S/training $S/README.md && { log "UPLOAD STOPPED: token in files"; exit 1; }
[ -s $R/SUMMARY.md ] && python3 -c "
import sys
p, q = sys.argv[1:3]; s = open(p).read(); a = '## How to read the scores'
open(p, 'w').write(s.replace(a, open(q).read() + a, 1))" $S/README.md $R/SUMMARY.md
# The card above is only for a first upload: later the one on Hugging Face, which is edited by hand, stays.
CARD=$(python -c "from huggingface_hub import HfApi; print(HfApi().file_exists('$REPO_ID', 'README.md'))" 2>> $CP/8b/logs/final.log)
case $CARD in
    True) rm $S/README.md $S/LICENSE; log "the card on Hugging Face stays: update its scores by hand" ;;
    False) ;;
    *) log "STOP: cannot tell whether $REPO_ID has a card"; exit 1 ;;
esac
ok=0; for i in 1 2 3; do
    hf repo create $REPO_ID --repo-type model --exist-ok >> $CP/8b/logs/final.log 2>&1
    hf upload $REPO_ID $S . --repo-type model >> $CP/8b/logs/final.log 2>&1 && { ok=1; break; }; sleep 120
done
if [ $ok = 1 ]; then log "uploaded to $REPO_ID: $(ls $S | wc -l) entries"; else log "UPLOAD FAILED (logs: 8b/logs/final.log)"; exit 1; fi
