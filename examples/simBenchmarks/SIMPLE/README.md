# SIMPLE with OpenLambda

SIMPLE is the six-task humanoid simulation benchmark, **distinct from
SimplerEnv**, the manipulation benchmark already supported elsewhere in starVLA.
Use separate model and simulation environments as described in the
[OpenLambda integration guide](../../modelExtensions/OpenLambda/README.md).

Install SIMPLE's assets/runtime following openlambda's
[`docs/simple_evaluation.md`](https://github.com/LambdaHumanoid/openlambda/blob/fc4afcf83a88c78ccb9ec96a010e63a1ccdeeeeb/docs/simple_evaluation.md).
The `lambda0-simple-eval:v1` image already includes the six-task scene assets,
robot models and evaluation datasets under `/workspace/SIMPLE/data`. A custom
data mount is optional.

Both launchers execute scripts from `OPENLAMBDA_ROOT`; upgrading the installed
Python package alone does not update these simulator adapters. Use the same
revision as the optional model requirements. From the starVLA repository root:

```bash
git clone https://github.com/LambdaHumanoid/openlambda.git /absolute/path/openlambda
git -C /absolute/path/openlambda checkout fc4afcf83a88c78ccb9ec96a010e63a1ccdeeeeb
```

If you already have a checkout, fetch and check out this revision there instead.

```bash
export OPENLAMBDA_ROOT=/absolute/path/openlambda
export LAMBDA0_PYTHON=/absolute/path/model-env/bin/python
export SIMPLE_PYTHON=/absolute/path/SIMPLE/.venv/bin/python
export CHECKPOINT=/absolute/path/lambda0-simple-checkpoints/xmove_pick

bash examples/simBenchmarks/SIMPLE/eval_files/serve_lambda0.sh \
  --model "$CHECKPOINT" \
  --normalization "$CHECKPOINT/data_bundle/stats/psi_simple_task_03.json" \
  --default-embodiment-id 7 --default-action-space-id 3 \
  --inference-steps 10 --inference-seed 0 \
  --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8000 \
  --output /absolute/path/new-server-output
```

In another terminal:

```bash
bash examples/simBenchmarks/SIMPLE/eval_files/evaluate_lambda0.sh \
  --task xmove_pick --level level-0 --host 127.0.0.1 --port 8000 \
  --data-root /absolute/path/SIMPLE/data/evals/simple-eval/G1WholebodyXMovePickTeleop-v0/level-0 \
  --num-episodes 10 --output /absolute/path/new-simple-evaluation
```

Use the checkpoint and stats for the selected task from the upstream guide.
Keep RTC disabled; the upstream evaluator controls action execution and simulator
settings. AMO tasks (`bend_pick`, `tabletop_grasp`) execute 50 frames per chunk;
decoupled WBC tasks execute 20 of the 50 predicted frames. `--action-horizon`
explicitly overrides this task default. Keep the default for upstream comparisons.

The pinned adapters use deterministic episode session IDs (also used to derive
inference seeds) and float32 WBC target poses. Older adapters can produce different
rollouts even with the same checkpoint and base seed. For Docker, mount this
updated OpenLambda checkout and follow the upstream runtime instructions; the
`--data-root` path refers to the dataset inside the container.

For native starVLA training, prepare the upstream SIMPLE data bundle, then:

```bash
export LAMBDA0_CHECKPOINT=/absolute/path/native-simple-lambda0-checkpoint
export LAMBDA0_BUNDLE=/absolute/path/prepared-simple-bundle
export SIMPLE_DATA_ROOT=/absolute/path/simple-training-data
bash examples/simBenchmarks/SIMPLE/train_files/lambda0/train.sh
```

Export resulting starVLA weights with
`"$LAMBDA0_PYTHON" -m examples.modelExtensions.OpenLambda.lambda0_checkpoint` before passing them
to the upstream SIMPLE policy server.
