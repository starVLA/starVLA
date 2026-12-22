# General capabilities after robot trajectory SFT

These scripts measure math, knowledge and visual question answering after SFT on robot trajectories. In the archived Qwen3.5-9B experiments, each checkpoint's answers were paired by question ID with saved predictions from the base model and an earlier SFT checkpoint. [StarRUA training guide](../../README.md)

| Script | Role |
| --- | --- |
| [historical.py](historical.py) | Reproduces the evaluation of the 580-step checkpoint. It replays the original eight inference shards per modality on two GPUs and pairs answers with the reference predictions by question ID. |
| [run.py](run.py) | Evaluates the checkpoint trained for 965 updates on mixed robot trajectories. It verifies the checkpoint, frozen training index and evaluation scripts, dispatches the text and vision workers, and combines their scores across nodes. |
| [eval_worker.py](eval_worker.py) | Runs one text shard on one GPU. It scores numerical answers on GSM8K and multiple-choice answers on MMLU-Pro, saving the generated response and the score for each question. |
| [eval_visual_worker.py](eval_visual_worker.py) | Runs one RealWorldQA shard on one GPU. It presents the image and question, extracts the final answer and scores it against the reference. |

To reproduce a historical run, use the script copy in its archived run directory. Relative to that directory, the 580-step entry point is `retention_protocol/run.py` and the 965-step entry point is `long_eval/retention/run.py`. These paths match the layout and source fingerprints recorded when each experiment was launched.

To configure paths for local execution, set `STARRUA_WORK_DIR` (dataset and reference model root, defaulting to the parent run directory) and `STARRUA_CACHE_DIR` (node-local compiler/vLLM cache root, defaulting to `<tempdir>/starrua`). When replaying archived records, also provide `RUN_DIR` pointing to the run directory containing `model/` and reference manifests.

Both evaluation entry points write `retention_comparison.json` in their respective run directories. The archived Qwen3.5-9B runs reported the following counts of correct answers.

| Checkpoint | GSM8K | MMLU-Pro | RealWorldQA |
| --- | ---: | ---: | ---: |
| Successful LIBERO trajectories, step 580 | 1,263/1,319 | 9,062/12,032 | 527/765 |
| LIBERO and other robot trajectories, step 965 | 1,271/1,319 | 8,935/12,032 | 515/765 |
