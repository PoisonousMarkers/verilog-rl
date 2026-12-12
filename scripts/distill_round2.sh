# Distillation round 2 (expert iteration): resample with the round-1 model, re-distill over all samples, SFT.
# Every step is skipped when its output exists, so rerunning this after a shutdown resumes it.
cd /home/vrl/verilog-rl
set -a; source train.env; set +a
source .venv/bin/activate
set -e
M=runs/distill-r1/merged
[ -f data/distill_gen_r2.all.jsonl ] || python -m scripts.make_distill_data gen --round 2
[ -f results/distill-r2-all.summary.json ] || python -m scripts.eval_model --model $M --data data/distill_gen_r2.all.jsonl --n 8 --temperature 0.8 --tag distill-r2-all
echo "== gen done $(date +%H:%M)"
[ -f results/data_distill_r2.json ] || python -m scripts.make_distill_data build --round 2 --samples bloatgen-train,distill-r1-rest,distill-r2-all --out data/distill_smallest_r2.jsonl
echo "== build done $(date +%H:%M)"
[ -f runs/distill-r2/final_adapter/adapter_config.json ] || python -m scripts.sft_train --model $M --data data/distill_smallest_r2.jsonl --output-dir runs/distill-r2 --epochs 1 --lr 2e-5 --max-seq 2048 --save-steps 25 --gpu-mem $GPU_MEM
echo "== sft done $(date +%H:%M)"
E="python -m scripts.eval_model --model $M --lora runs/distill-r2/final_adapter"
[ -f results/distill2-val-n20.summary.json ] || $E --data data/val_rl.clean.jsonl --n 20 --tag distill2-val-n20
[ -f results/distill2-varea-n20.summary.json ] || $E --data data/val_area.jsonl --n 20 --tag distill2-varea-n20
[ -f results/distill2-varea-n20.equiv.json ] || python -m scripts.verify_smaller distill2-varea-n20
[ -f results/distill2.summary.json ] || $E --tag distill2
for t in distill1-varea-n20 distill2-varea-n20; do [ -f results/$t.best_of_n.json ] || python -m scripts.best_of_n $t; done
python -m scripts.collect_results
echo DISTILL2_DONE
