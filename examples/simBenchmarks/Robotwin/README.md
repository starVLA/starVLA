# 🚀 RoboTwin 2.0 Evaluation

This document provides instructions for evaluating StarVLA checkpoints on [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) (`demo_clean` and `demo_randomized`).
By default, evaluation uses [**RoboScope Kit**](https://github.com/MINT-SJTU/RoboScope-Kit) (`roboscope-kit>=0.12.0`), which installs the pinned RoboTwin simulator environment and verified seed cache in one command (no manual RoboTwin checkout or `eval_policy.py` patch required) and runs StarVLA checkpoints under the exact same observation preprocessing and `abs` action contract as the WebSocket path. Default commands run at `K1/G1` (`--concurrency 1 --replicas 1`, autotune off), with optional autotune or multi-worker/multi-GPU scaling when you want higher throughput.

The evaluation process consists of two steps:

1. Install `roboscope-kit` and build the RoboTwin runtime into `./robotwin` once (`roboscope build robotwin ./robotwin`).
2. Run evaluation with a single command (`roboscope eval robotwin ...` or `bash examples/simBenchmarks/Robotwin/eval_files/start_eval_roboscope.sh ...`).

We have verified that this workflow runs successfully on **NVIDIA RTX 4090** GPUs.

# Results


<details open>
<summary><b>RoboTwin 2.0 Benchmark Results over 50 Tasks (data-scaling settings) </b></summary>

### Training Dataset

The model is trained using the official **RoboTwin 2.0 dataset**.

* Clean Demonstrations: 50 tasks × 50 trajectories per task
* Randomized Demonstrations: 50 tasks × 500 trajectories per task

| Task Name | VLAct-OFT Clean | VLAct-OFT Random | VLAct-GR00T Clean | VLAct-GR00T Random | VLAct-PI Clean | VLAct-PI Random | StarVLA-OFT Easy | StarVLA-OFT Hard | π0 Easy | π0 Hard | π0.5 Easy | π0.5 Hard | X-VLA Easy | X-VLA Hard | Motus Easy | Motus Hard | lingbot-vla w/o depth Easy | lingbot-vla w/o depth Hard | lingbot-vla w/ depth Easy | lingbot-vla w/ depth Hard |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Adjust Bottle | 100 | 99 | 100 | 96 | 100 | 100 | 100 | 99 | 99 | 95 | 100 | 99 | 100 | 99 | 89 | 93 | 100 | 100 | 100 | 100 |
| Beat Block Hammer | 91 | 82 | 93 | 94 | 93 | 93 | 93 | 92 | 79 | 84 | 96 | 93 | 92 | 88 | 95 | 88 | 87 | 91 | 92 | 89 |
| Blocks Ranking RGB | 100 | 99 | 92 | 84 | 100 | 100 | 99 | 98 | 80 | 63 | 92 | 85 | 83 | 83 | 99 | 97 | 92 | 91 | 92 | 91 |
| Blocks Ranking Size | 94 | 91 | 85 | 82 | 94 | 87 | 79 | 80 | 14 | 5 | 49 | 26 | 67 | 74 | 75 | 63 | 66 | 73 | 76 | 70 |
| Click Alarmclock | 91 | 96 | 100 | 100 | 90 | 88 | 58 | 51 | 77 | 68 | 98 | 89 | 99 | 99 | 100 | 100 | 93 | 26 | 97 | 43 |
| Click Bell | 100 | 99 | 100 | 100 | 100 | 99 | 23 | 27 | 71 | 48 | 99 | 66 | 100 | 100 | 100 | 100 | 32 | 19 | 43 | 36 |
| Dump Bin Bigbin | 98 | 99 | 85 | 93 | 98 | 96 | 91 | 94 | 88 | 83 | 92 | 97 | 79 | 77 | 95 | 91 | 97 | 92 | 97 | 97 |
| Grab Roller | 95 | 100 | 98 | 99 | 97 | 98 | 100 | 100 | 98 | 94 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99 | 100 | 100 |
| Handover Block | 95 | 89 | 92 | 89 | 97 | 89 | 97 | 93 | 47 | 31 | 66 | 57 | 73 | 37 | 86 | 73 | 80 | 83 | 83 | 95 |
| Handover Mic | 99 | 99 | 94 | 96 | 99 | 98 | 98 | 96 | 97 | 97 | 98 | 97 | 0 | 0 | 78 | 63 | 94 | 98 | 94 | 99 |
| Hanging Mug | 42 | 44 | 44 | 49 | 33 | 41 | 34 | 29 | 14 | 11 | 18 | 17 | 23 | 27 | 38 | 38 | 32 | 27 | 34 | 53 |
| Lift Pot | 100 | 99 | 100 | 100 | 100 | 100 | 100 | 100 | 80 | 72 | 96 | 85 | 99 | 100 | 96 | 99 | 100 | 99 | 100 | 100 |
| Move Can Pot | 89 | 94 | 88 | 85 | 84 | 91 | 91 | 90 | 68 | 48 | 51 | 55 | 89 | 86 | 34 | 74 | 79 | 84 | 89 | 87 |
| Move Pillbottle Pad | 98 | 100 | 98 | 98 | 99 | 100 | 98 | 100 | 67 | 46 | 84 | 61 | 73 | 71 | 93 | 96 | 93 | 94 | 92 | 90 |
| Move Playingcard Away | 99 | 99 | 100 | 100 | 100 | 100 | 100 | 98 | 74 | 65 | 96 | 84 | 93 | 98 | 100 | 96 | 96 | 99 | 98 | 100 |
| Move Stapler Pad | 86 | 88 | 82 | 87 | 81 | 81 | 74 | 90 | 41 | 24 | 56 | 42 | 78 | 73 | 83 | 85 | 74 | 49 | 74 | 48 |
| Open Laptop | 100 | 100 | 98 | 99 | 98 | 99 | 98 | 100 | 71 | 81 | 90 | 96 | 93 | 100 | 95 | 91 | 96 | 96 | 98 | 96 |
| Open Microwave | 100 | 95 | 59 | 66 | 99 | 99 | 28 | 39 | 4 | 32 | 34 | 77 | 79 | 71 | 95 | 91 | 91 | 75 | 91 | 92 |
| Pick Diverse Bottles | 81 | 84 | 88 | 91 | 83 | 91 | 87 | 86 | 69 | 31 | 81 | 71 | 58 | 36 | 90 | 91 | 79 | 86 | 88 | 85 |
| Pick Dual Bottles | 95 | 95 | 100 | 100 | 98 | 92 | 91 | 93 | 59 | 37 | 93 | 63 | 47 | 36 | 96 | 90 | 82 | 95 | 99 | 90 |
| Place A2B Left | 93 | 96 | 93 | 95 | 96 | 97 | 90 | 95 | 43 | 47 | 87 | 82 | 48 | 49 | 82 | 79 | 86 | 83 | 89 | 85 |
| Place A2B Right | 95 | 97 | 93 | 93 | 100 | 98 | 88 | 95 | 39 | 34 | 87 | 84 | 36 | 36 | 90 | 87 | 74 | 77 | 80 | 80 |
| Place Bread Basket | 94 | 93 | 90 | 92 | 96 | 96 | 91 | 78 | 62 | 46 | 77 | 64 | 81 | 71 | 91 | 94 | 92 | 93 | 95 | 93 |
| Place Bread Skillet | 95 | 89 | 91 | 87 | 92 | 91 | 89 | 80 | 66 | 49 | 85 | 66 | 77 | 67 | 86 | 83 | 90 | 89 | 90 | 92 |
| Place Burger Fries | 98 | 100 | 97 | 97 | 99 | 100 | 100 | 100 | 81 | 76 | 94 | 87 | 94 | 94 | 98 | 98 | 95 | 96 | 98 | 94 |
| Place Can Basket | 83 | 81 | 80 | 72 | 81 | 81 | 75 | 75 | 55 | 46 | 62 | 62 | 49 | 52 | 81 | 76 | 68 | 78 | 75 | 72 |
| Place Cans Plasticbox | 100 | 99 | 100 | 97 | 99 | 99 | 100 | 99 | 63 | 45 | 94 | 84 | 97 | 98 | 98 | 94 | 97 | 100 | 100 | 98 |
| Place Container Plate | 98 | 100 | 98 | 100 | 99 | 100 | 99 | 99 | 97 | 92 | 99 | 95 | 97 | 95 | 98 | 99 | 99 | 99 | 99 | 100 |
| Place Dual Shoes | 99 | 96 | 97 | 98 | 96 | 94 | 91 | 89 | 59 | 51 | 75 | 75 | 79 | 88 | 93 | 87 | 80 | 83 | 87 | 86 |
| Place Empty Cup | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 91 | 85 | 100 | 99 | 100 | 98 | 99 | 98 | 100 | 100 | 100 | 100 |
| Place Fan | 98 | 99 | 94 | 96 | 100 | 97 | 94 | 95 | 66 | 71 | 87 | 85 | 80 | 75 | 91 | 87 | 91 | 79 | 92 | 87 |
| Place Mouse Pad | 85 | 94 | 88 | 86 | 92 | 94 | 87 | 94 | 20 | 20 | 60 | 39 | 70 | 70 | 66 | 68 | 82 | 78 | 86 | 79 |
| Place Object Basket | 88 | 81 | 86 | 86 | 87 | 89 | 93 | 94 | 67 | 70 | 80 | 76 | 44 | 39 | 81 | 87 | 90 | 91 | 90 | 88 |
| Place Object Scale | 99 | 94 | 94 | 92 | 98 | 99 | 93 | 93 | 57 | 52 | 86 | 80 | 52 | 74 | 88 | 85 | 84 | 90 | 90 | 88 |
| Place Object Stand | 98 | 100 | 93 | 91 | 96 | 95 | 99 | 98 | 82 | 68 | 91 | 85 | 86 | 88 | 98 | 97 | 97 | 93 | 93 | 88 |
| Place Phone Stand | 90 | 98 | 94 | 97 | 91 | 97 | 86 | 95 | 49 | 53 | 81 | 81 | 88 | 87 | 87 | 86 | 92 | 93 | 90 | 87 |
| Place Shoe | 100 | 100 | 99 | 100 | 99 | 100 | 96 | 100 | 76 | 76 | 92 | 93 | 96 | 95 | 99 | 97 | 99 | 94 | 99 | 99 |
| Press Stapler | 96 | 98 | 98 | 96 | 98 | 97 | 99 | 96 | 44 | 37 | 87 | 83 | 92 | 98 | 93 | 98 | 90 | 88 | 86 | 93 |
| Put Bottles Dustbin | 94 | 98 | 92 | 96 | 95 | 96 | 90 | 85 | 65 | 56 | 84 | 79 | 74 | 77 | 81 | 79 | 88 | 92 | 92 | 93 |
| Put Object Cabinet | 89 | 87 | 91 | 92 | 91 | 93 | 89 | 91 | 73 | 60 | 80 | 79 | 46 | 48 | 88 | 71 | 92 | 86 | 85 | 88 |
| Rotate QRcode | 83 | 85 | 90 | 92 | 89 | 96 | 88 | 90 | 74 | 70 | 89 | 87 | 34 | 33 | 89 | 73 | 93 | 84 | 86 | 82 |
| Scan Object | 95 | 96 | 96 | 98 | 96 | 97 | 94 | 91 | 55 | 42 | 72 | 65 | 14 | 36 | 67 | 66 | 91 | 97 | 92 | 96 |
| Shake Bottle Horizontally | 100 | 99 | 99 | 100 | 100 | 99 | 100 | 100 | 98 | 92 | 99 | 99 | 100 | 100 | 100 | 98 | 100 | 100 | 99 | 98 |
| Shake Bottle | 100 | 99 | 100 | 99 | 100 | 100 | 100 | 100 | 94 | 91 | 99 | 97 | 99 | 100 | 100 | 97 | 99 | 100 | 100 | 99 |
| Stack Blocks Three | 94 | 86 | 73 | 80 | 94 | 94 | 94 | 86 | 72 | 52 | 91 | 76 | 6 | 10 | 91 | 95 | 92 | 99 | 96 | 95 |
| Stack Blocks Two | 99 | 99 | 98 | 96 | 99 | 100 | 100 | 100 | 93 | 79 | 97 | 100 | 92 | 87 | 100 | 98 | 100 | 100 | 100 | 99 |
| Stack Bowls Three | 85 | 88 | 82 | 79 | 92 | 92 | 95 | 91 | 77 | 75 | 77 | 71 | 76 | 86 | 79 | 87 | 72 | 83 | 71 | 77 |
| Stack Bowls Two | 96 | 99 | 94 | 90 | 99 | 100 | 99 | 100 | 94 | 95 | 95 | 96 | 96 | 93 | 98 | 98 | 92 | 95 | 90 | 97 |
| Stamp Seal | 83 | 95 | 75 | 84 | 85 | 93 | 86 | 90 | 46 | 33 | 79 | 55 | 76 | 82 | 93 | 92 | 76 | 86 | 74 | 77 |
| Turn Switch | 74 | 78 | 81 | 81 | 67 | 83 | 65 | 62 | 41 | 42 | 62 | 54 | 40 | 61 | 84 | 78 | 61 | 65 | 67 | 63 |
| **Average** | **93.1** | **93.5** | **91.0** | **91.4** | **93.4** | **94.2** | **88.18** | **88.32** | **65.92** | **58.40** | **82.74** | **76.76** | **72.80** | **72.84** | **88.66** | **87.02** | **86.50** | **85.34** | **88.56** | **86.68** |

*Note: All 50 tasks are trained within a single model, using 50 clean and 500 randomized demonstrations per task for co-training. Checkpoints can be downloaded at [Qwen3-VL-OFT-Robotwin2-All](https://huggingface.co/StarVLA/Qwen3-VL-OFT-RoboTwin2-All)*.

</details>


<details close>
<summary><b>RoboTwin 2.0 Benchmark Results over 50 Tasks </b></summary>


| Task Name | VLAct-OFT Clean | RDT Easy | RDT Hard | Pi0 Easy | Pi0 Hard | ACT Easy | ACT Hard | DP Easy | DP Hard | DP3 Easy | DP3 Hard | StarVLA-OFT Easy |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Adjust Bottle | 100 | 81 | 75 | 90 | 56 | 97 | 23 | 97 | 0 | 99 | 3 | 96 |
| Beat Block Hammer | 89 | 77 | 37 | 43 | 21 | 56 | 3 | 42 | 0 | 72 | 8 | 58 |
| Blocks Ranking RGB | 92 | 3 | 0 | 19 | 5 | 1 | 0 | 0 | 0 | 3 | 0 | 45 |
| Blocks Ranking Size | 69 | 0 | 0 | 7 | 1 | 0 | 0 | 1 | 0 | 2 | 0 | 27 |
| Click Alarmclock | 98 | 61 | 12 | 63 | 11 | 32 | 4 | 61 | 5 | 77 | 14 | 91 |
| Click Bell | 99 | 80 | 9 | 44 | 3 | 58 | 3 | 54 | 0 | 90 | 0 | 94 |
| Dump Bin Bigbin | 98 | 64 | 32 | 83 | 24 | 68 | 1 | 49 | 0 | 85 | 53 | 68 |
| Grab Roller | 99 | 74 | 43 | 96 | 80 | 94 | 25 | 98 | 0 | 98 | 2 | 93 |
| Handover Block | 67 | 45 | 14 | 45 | 8 | 42 | 0 | 10 | 0 | 70 | 0 | 0 |
| Handover Mic | 100 | 90 | 31 | 98 | 13 | 85 | 0 | 53 | 0 | 100 | 3 | 39 |
| Hanging Mug | 34 | 23 | 16 | 11 | 3 | 7 | 0 | 8 | 0 | 17 | 1 | 15 |
| Lift Pot | 87 | 72 | 9 | 84 | 36 | 88 | 0 | 39 | 0 | 97 | 0 | 0 |
| Move Can Pot | 71 | 25 | 12 | 58 | 21 | 22 | 4 | 39 | 0 | 70 | 6 | 50 |
| Move Pillbottle Pad | 88 | 8 | 0 | 21 | 1 | 0 | 0 | 1 | 0 | 41 | 0 | 54 |
| Move Playingcard Away | 95 | 43 | 11 | 53 | 22 | 36 | 0 | 47 | 0 | 68 | 3 | 69 |
| Move Stapler Pad | 38 | 2 | 0 | 0 | 2 | 0 | 0 | 1 | 0 | 12 | 0 | 12 |
| Open Laptop | 72 | 59 | 32 | 85 | 46 | 56 | 0 | 49 | 0 | 82 | 7 | 31 |
| Open Microwave | 81 | 37 | 20 | 80 | 50 | 86 | 0 | 5 | 0 | 61 | 22 | -- |
| Pick Diverse Bottles | 50 | 2 | 0 | 27 | 6 | 7 | 0 | 6 | 0 | 52 | 1 | 30 |
| Pick Dual Bottles | 76 | 42 | 13 | 57 | 12 | 31 | 0 | 24 | 0 | 60 | 1 | 43 |
| Place A2B Left | 87 | 3 | 1 | 31 | 1 | 1 | 0 | 2 | 0 | 46 | 2 | 20 |
| Place A2B Right | 77 | 1 | 1 | 27 | 6 | 0 | 0 | 13 | 0 | 49 | 0 | 22 |
| Place Bread Basket | 86 | 10 | 2 | 17 | 4 | 6 | 0 | 14 | 0 | 26 | 1 | 52 |
| Place Bread Skillet | 84 | 5 | 1 | 23 | 1 | 7 | 0 | 11 | 0 | 19 | 0 | 56 |
| Place Burger Fries | 98 | 50 | 27 | 80 | 4 | 49 | 0 | 72 | 0 | 72 | 18 | 96 |
| Place Can Basket | 68 | 19 | 6 | 41 | 5 | 1 | 0 | 18 | 0 | 67 | 2 | 63 |
| Place Cans Plasticbox | 100 | 6 | 5 | 34 | 2 | 16 | 0 | 40 | 0 | 48 | 3 | 81 |
| Place Container Plate | 100 | 78 | 17 | 88 | 45 | 72 | 1 | 41 | 0 | 86 | 1 | 99 |
| Place Dual Shoes | 82 | 4 | 4 | 15 | 0 | 9 | 0 | 8 | 0 | 13 | 0 | 28 |
| Place Empty Cup | 96 | 56 | 7 | 37 | 11 | 61 | 0 | 37 | 0 | 65 | 1 | 72 |
| Place Fan | 77 | 12 | 2 | 20 | 10 | 1 | 0 | 3 | 0 | 36 | 1 | 28 |
| Place Mouse Pad | 45 | 1 | 0 | 7 | 1 | 0 | 0 | 0 | 0 | 4 | 1 | 9 |
| Place Object Basket | 78 | 33 | 17 | 16 | 2 | 15 | 0 | 15 | 0 | 65 | 0 | 40 |
| Place Object Scale | 85 | 1 | 0 | 10 | 0 | 0 | 0 | 1 | 0 | 15 | 0 | 19 |
| Place Object Stand | 93 | 15 | 5 | 36 | 11 | 1 | 0 | 22 | 0 | 60 | 0 | 48 |
| Place Phone Stand | 68 | 15 | 6 | 35 | 7 | 2 | 0 | 13 | 0 | 44 | 2 | 24 |
| Place Shoe | 90 | 35 | 7 | 28 | 6 | 5 | 0 | 23 | 0 | 58 | 2 | 63 |
| Press Stapler | 86 | 41 | 24 | 62 | 29 | 31 | 6 | 6 | 0 | 69 | 3 | 60 |
| Put Bottles Dustbin | 70 | 21 | 4 | 54 | 13 | 27 | 1 | 22 | 0 | 60 | 21 | -- |
| Put Object Cabinet | 48 | 33 | 18 | 68 | 18 | 15 | 0 | 42 | 0 | 72 | 1 | 35 |
| Rotate QRcode | 79 | 50 | 5 | 68 | 15 | 1 | 0 | 13 | 0 | 74 | 1 | 50 |
| Scan Object | 83 | 4 | 1 | 18 | 1 | 2 | 0 | 9 | 0 | 31 | 1 | 13 |
| Shake Bottle Horizontally | 100 | 84 | 51 | 99 | 51 | 63 | 4 | 59 | 18 | 100 | 25 | 98 |
| Shake Bottle | 100 | 74 | 45 | 97 | 60 | 74 | 10 | 65 | 8 | 98 | 19 | 98 |
| Stack Blocks Three | 82 | 2 | 0 | 17 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 41 |
| Stack Blocks Two | 93 | 21 | 2 | 42 | 1 | 25 | 0 | 7 | 0 | 24 | 0 | 83 |
| Stack Bowls Three | 87 | 51 | 17 | 66 | 24 | 48 | 0 | 63 | 0 | 57 | 5 | 62 |
| Stack Bowls Two | 99 | 76 | 30 | 91 | 41 | 82 | 0 | 61 | 0 | 83 | 6 | 90 |
| Stamp Seal | 45 | 1 | 0 | 3 | 4 | 2 | 0 | 2 | 0 | 18 | 0 | 27 |
| Turn Switch | 36 | 35 | 15 | 27 | 23 | 5 | 2 | 36 | 1 | 46 | 8 | 26 |
| **Average** | 80.5 | **34.50** | **13.72** | **46.42** | **16.34** | **29.74** | **1.74** | **28.04** | **0.64** | **55.24** | **4.96** | **50.38** |

*Note: All 50 tasks are trained within a single model, using 50 demonstrations per task (50×50 total demonstrations). Checkpoints can be downloaded at [Qwen3-VL-OFT-Robotwin2](https://huggingface.co/StarVLA/Qwen3-VL-OFT-Robotwin2)*.

</details>


<details open>
<summary><b>RoboTwin 2.0 data-scaling settings </b></summary>

### Training Dataset

The model is trained using the official **RobotWin 2.0 dataset**.

* Clean Demonstrations: 50 tasks × 50 trajectories per task
* Randomized Demonstrations: 50 tasks × 500 trajectories per task

### StarVLA-OFT

| Task                      | Easy       | Hard       |
| ------------------------- | ---------- | ---------- |
| stack_blocks_two          | 1.0000     | 1.0000     |
| place_cans_plasticbox     | 1.0000     | 0.9900     |
| grab_roller               | 1.0000     | 1.0000     |
| place_empty_cup           | 1.0000     | 1.0000     |
| shake_bottle_horizontally | 1.0000     | 1.0000     |
| lift_pot                  | 1.0000     | 1.0000     |
| place_burger_fries        | 1.0000     | 1.0000     |
| move_playingcard_away     | 1.0000     | 0.9800     |
| adjust_bottle             | 1.0000     | 0.9900     |
| shake_bottle              | 1.0000     | 1.0000     |
| blocks_ranking_rgb        | 0.9900     | 0.9800     |
| stack_bowls_two           | 0.9900     | 1.0000     |
| place_container_plate     | 0.9900     | 0.9900     |
| press_stapler             | 0.9900     | 0.9600     |
| place_object_stand        | 0.9900     | 0.9800     |
| open_laptop               | 0.9800     | 1.0000     |
| handover_mic              | 0.9800     | 0.9600     |
| move_pillbottle_pad       | 0.9800     | 1.0000     |
| handover_block            | 0.9700     | 0.9300     |
| place_shoe                | 0.9600     | 1.0000     |
| stack_bowls_three         | 0.9500     | 0.9100     |
| place_fan                 | 0.9400     | 0.9500     |
| scan_object               | 0.9400     | 0.9100     |
| stack_blocks_three        | 0.9400     | 0.8600     |
| place_object_basket       | 0.9300     | 0.9400     |
| beat_block_hammer         | 0.9300     | 0.9200     |
| place_object_scale        | 0.9300     | 0.9300     |
| place_dual_shoes          | 0.9100     | 0.8900     |
| pick_dual_bottles         | 0.9100     | 0.9300     |
| place_bread_basket        | 0.9100     | 0.7800     |
| dump_bin_bigbin           | 0.9100     | 0.9400     |
| move_can_pot              | 0.9100     | 0.9000     |
| put_bottles_dustbin       | 0.9000     | 0.8500     |
| place_a2b_left            | 0.9000     | 0.9500     |
| place_bread_skillet       | 0.8900     | 0.8000     |
| put_object_cabinet        | 0.8900     | 0.9100     |
| place_a2b_right           | 0.8800     | 0.9500     |
| rotate_qrcode             | 0.8800     | 0.9000     |
| pick_diverse_bottles      | 0.8700     | 0.8600     |
| place_mouse_pad           | 0.8700     | 0.9400     |
| stamp_seal                | 0.8600     | 0.9000     |
| place_phone_stand         | 0.8600     | 0.9500     |
| blocks_ranking_size       | 0.7900     | 0.8000     |
| place_can_basket          | 0.7500     | 0.7500     |
| move_stapler_pad          | 0.7400     | 0.9000     |
| turn_switch               | 0.6500     | 0.6200     |
| click_alarmclock          | 0.5800     | 0.5100     |
| hanging_mug               | 0.3400     | 0.2900     |
| open_microwave            | 0.2800     | 0.3900     |
| click_bell                | 0.2300     | 0.2700     |
| **Average**               | **0.8818** | **0.8832** |

*Note: All 50 tasks are trained within a single model, using 50 + 500 demonstrations per task (50×550 total demonstrations). Checkpoints can be downloaded at [Qwen3-VL-OFT-Robotwin2-All](https://huggingface.co/StarVLA/Qwen3-VL-OFT-RoboTwin2-All)*.


</details>

---



# Evaluation

## 📦 1. Environment Setup

`roboscope-kit` requires **Python 3.11+** (Linux x86_64 with `conda` or `micromamba`). From the StarVLA repository root, if your `starVLA` environment already uses Python 3.11+, install `roboscope-kit` directly into it and build the RoboTwin runtime into `./robotwin`:

```bash
pip install roboscope-kit
roboscope build robotwin ./robotwin
```

If your `starVLA` environment uses Python 3.10, install `roboscope-kit` in a lightweight Python 3.12 environment (the `roboscope` CLI will launch the Policy with your `starVLA` Python; make sure `msgpack` is installed in your `starVLA` environment via `pip install msgpack` if not already present):

```bash
conda create -n roboscope python=3.12 -y
conda activate roboscope
pip install roboscope-kit
roboscope build robotwin ./robotwin
```

`roboscope build robotwin ./robotwin` creates a local `./robotwin` directory (with the pinned RoboTwin 2.0 simulator environment, assets, verified seed cache, and `benchmark-manifest.json`) and registers it for `roboscope eval` — no manual RoboTwin clone or `script/eval_policy.py` patch is needed. To share one ~45 GB runtime across checkouts, omit `./robotwin` (`roboscope build robotwin`, which installs into `~/.roboscope/benchmarks/robotwin`) or pass any custom path. If a download or build step is interrupted, re-run the same `roboscope build robotwin ./robotwin` command to continue from completed steps.

> **Protocol notes:**
> - **Fixed verified seeds (`robotwin2-native-step-lim-v3`, `roboscope-kit>=0.12.0`):** Both `demo_clean` (candidate seeds from `1000000+`) and `demo_randomized` (candidate seeds from `100000+`, matching upstream `eval_policy.py --seed 0`) have **0 / 5,000** overlap with the official RoboTwin 2.0 training demonstrations and use deterministic per-seed instruction sampling.
> - **Action mode:** `roboscope_robotwin_policy.py` implements `abs` joint-action evaluation (matching StarVLA's RoboTwin training configs).

## 🚀 2. Evaluation Workflow

Run the evaluation **from the StarVLA repository root**.

### Default: Single-command evaluation with RoboScope Kit

Evaluate all 50 tasks on `demo_clean` (or replace `demo_clean` with `demo_randomized`) at the default `K1/G1` setting (autotune off):

```bash
roboscope eval robotwin demo_clean \
  --runtime ./robotwin \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/checkpoint.pt \
  --policy examples/simBenchmarks/Robotwin/eval_files/roboscope_robotwin_policy.py
```

Evaluate selected tasks or fewer episodes per task (e.g., 2 tasks × 10 episodes = 20 episodes below, or omit `--tasks` with `--episodes 10` for 50 × 10 = 500 episodes, or pass `--quick-test`):

```bash
roboscope eval robotwin demo_clean \
  --runtime ./robotwin \
  --concurrency 1 --replicas 1 \
  --tasks adjust_bottle,open_laptop \
  --episodes 10 \
  --checkpoint /path/to/checkpoint.pt \
  --policy examples/simBenchmarks/Robotwin/eval_files/roboscope_robotwin_policy.py
```

If `roboscope` runs in a separate environment from `starVLA`, specify the `starVLA` Python interpreter inside `--policy`:

```bash
roboscope eval robotwin demo_clean \
  --runtime ./robotwin \
  --concurrency 1 --replicas 1 \
  --checkpoint /path/to/checkpoint.pt \
  --policy "/path/to/starVLA/bin/python examples/simBenchmarks/Robotwin/eval_files/roboscope_robotwin_policy.py"
```

**Multi-GPU and parallel throughput:** Fixed `K1/G1` uses one GPU and runs one episode at a time (~20.5 hours for all 5,000 `demo_clean` episodes on a single RTX 4090). On a single high-VRAM GPU, pass `--concurrency 8 --replicas 1` (or omit `--concurrency`/`--replicas` to enable autotune, optionally adding `--cuda-mps`). On an `N`-GPU machine (e.g., 8 GPUs via `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`), scale both workers and policy replicas (e.g., `--concurrency 8 --replicas 8` or higher `--concurrency`), or batch tasks with `--tasks` if you want incremental checkpoints:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 roboscope eval robotwin demo_clean \
  --runtime ./robotwin \
  --concurrency 8 --replicas 8 \
  --checkpoint /path/to/checkpoint.pt \
  --policy "/path/to/starVLA/bin/python examples/simBenchmarks/Robotwin/eval_files/roboscope_robotwin_policy.py"
```

Results, per-episode outcomes, and logs are written under `./roboscope-runs/robotwin-<suite>-<timestamp>/` (or `--output-dir`).

### Wrapper entrypoint: `start_eval_roboscope.sh`

`start_eval_roboscope.sh` is a thin wrapper around `roboscope eval robotwin` that defaults to `K1/G1` (autotune off), auto-detects `./robotwin` (falling back to `~/.roboscope`), forwards all extra arguments directly to `roboscope eval`, and leaves `start_eval.sh` untouched (omit `STARVLA_PYTHON` if `roboscope-kit` is installed inside the same Python 3.11+ `starVLA` environment):

```bash
# Selected tasks with 10 episodes each (default K1/G1)
STARVLA_PYTHON=/path/to/starVLA/bin/python \
bash examples/simBenchmarks/Robotwin/eval_files/start_eval_roboscope.sh \
    -m demo_clean \
    -c /path/to/checkpoint.pt \
    --tasks adjust_bottle,open_laptop,lift_pot \
    --episodes 10

# All 50 tasks on demo_randomized with parallel workers on a single GPU
STARVLA_PYTHON=/path/to/starVLA/bin/python \
bash examples/simBenchmarks/Robotwin/eval_files/start_eval_roboscope.sh \
    -m demo_randomized \
    -c /path/to/checkpoint.pt \
    --concurrency 8 --replicas 1
```

Environment variables: `STARVLA_PYTHON` (when `roboscope` runs in a separate Python 3.12 env), `UNNORM_KEY`, `ROBOTWIN_USE_BF16=0`, `RUNTIME`, `AUTOTUNE=1`. Any `roboscope eval` flag (`--tasks`, `--episodes`, `--concurrency`, `--replicas`, `--cuda-mps`, `--quick-test`, `--runtime`, `--output-dir`, etc.) can be passed directly.

<details>
<summary><b>WebSocket evaluation (original workflow &amp; manual RoboTwin checkout)</b></summary>

The original WebSocket launcher (`start_eval.sh`, `run_policy_server.sh`, `eval.sh`, `deploy_policy.yml`, `model2robotwin_interface.py`) remains completely untouched if you prefer your own local RoboTwin checkout.

#### 1. Environment Setup

Please first follow the [official RoboTwin installation guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) to create the base `robotwin` environment.

Then prepare the two runtime environments once:

1. Install the StarVLA dependencies in the `starvla` environment:
   ```bash
   conda activate starvla
   pip install -r requirements.txt
   ```
2. Install the RoboTwin eval-side dependencies in the `robotwin` environment:
   ```bash
   conda activate robotwin
   pip install -r examples/simBenchmarks/Robotwin/eval_files/requirements.txt
   ```
3. Point the launcher to your local RoboTwin checkout:
   ```bash
   export ROBOTWIN_PATH=/path/to/RoboTwin
   ```
4. Patch your own local RoboTwin checkout so `script/eval_policy.py` accepts `--policy_ckpt_path`:

```diff
diff --git a/script/eval_policy.py b/script/eval_policy.py
index eded198..9fb36e3 100644
--- a/script/eval_policy.py
+++ b/script/eval_policy.py
@@ -69,6 +69,7 @@ def main(usr_args):
     # checkpoint_num = usr_args['checkpoint_num']
     policy_name = usr_args["policy_name"]
     instruction_type = usr_args["instruction_type"]
+    policy_ckpt_path = usr_args["policy_ckpt_path"]
     save_dir = None
     video_save_dir = None
     video_size = None
@@ -81,6 +82,7 @@ def main(usr_args):
     args['task_name'] = task_name
     args["task_config"] = task_config
     args["ckpt_setting"] = ckpt_setting
+    args["policy_ckpt_path"] = policy_ckpt_path

     embodiment_type = args.get("embodiment")
     embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
@@ -327,11 +329,13 @@ def eval_policy(task_name,
 def parse_args_and_config():
     parser = argparse.ArgumentParser()
     parser.add_argument("--config", type=str, required=True)
+    parser.add_argument("--policy_ckpt_path", type=str, required=True)
     parser.add_argument("--overrides", nargs=argparse.REMAINDER)
     args = parser.parse_args()

     with open(args.config, "r", encoding="utf-8") as f:
         config = yaml.safe_load(f)
+    config["policy_ckpt_path"] = args.policy_ckpt_path

     # Parse overrides
     def parse_override_pairs(pairs):
```

This patch is intentionally documented here rather than vendored into `starVLA`, because RoboTwin is maintained in a separate repository. The StarVLA launcher passes `--policy_ckpt_path` at runtime; without this patch, RoboTwin cannot forward the checkpoint path into `model2robotwin_interface.py`.

Optional:
- Set `export ROBOTWIN_AUTO_INSTALL_DEPS=1` to let `start_eval.sh` run the bootstrap `pip install` steps.
- Set `ROBOTWIN_STARVLA_ENV` and `ROBOTWIN_ENV` if your conda env names differ.

#### 2. Unified entrypoint: `start_eval.sh`

```bash
bash examples/simBenchmarks/Robotwin/eval_files/start_eval.sh -m <mode> -n <policy_name> -c <ckpt_path> [options] <tasks...>
```

| Flag | Default | Description |
|------|---------|-------------|
| `-m`, `--mode` | required | Eval mode: `demo_clean` or `demo_randomized` |
| `-n`, `--name` | required | Policy name (used for log directory naming, forwarded to RoboTwin as `ckpt_setting`) |
| `-c`, `--ckpt` | required | Path to the StarVLA checkpoint file |
| `-s`, `--seed` | `0` | Eval seed (also via `ROBOTWIN_SEED`) |
| `-j`, `--jobs-per-gpu` | `1` | Concurrent jobs per visible GPU (also via `ROBOTWIN_JOBS_PER_GPU`) |
| `-p`, `--base-port` | `5694` | First port to allocate (also via `ROBOTWIN_BASE_PORT`) |
| `--server-timeout` | `600` | Seconds to wait for the policy server to start (also via `ROBOTWIN_SERVER_TIMEOUT`) |
| `--install-deps` | off | Run pip install bootstrap steps once (also via `ROBOTWIN_AUTO_INSTALL_DEPS=1`) |

Positional `<tasks...>` accepts space-separated task names, `all` (all 50 tasks), or a task-list file.

```bash
export ROBOTWIN_PATH=/path/to/RoboTwin
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

bash examples/simBenchmarks/Robotwin/eval_files/start_eval.sh \
    -m demo_randomized -n full_eval \
    -c /path/to/checkpoint.pt \
    all
```

Logs are written under `<ckpt_dir>/robotwin_eval_logs/<name>_<mode>_<ckpt_stem>_<timestamp>/` (override via `ROBOTWIN_LOG_ROOT`). `start_eval.sh` reads `ROBOTWIN_PATH`, `ROBOTWIN_STARVLA_ENV`, `ROBOTWIN_ENV`, `STARVLA_PYTHON`, `ROBOTWIN_PYTHON`, `ROBOTWIN_SEED`, `ROBOTWIN_JOBS_PER_GPU`, `ROBOTWIN_BASE_PORT`, `ROBOTWIN_SERVER_TIMEOUT`, `ROBOTWIN_AUTO_INSTALL_DEPS`, and `ROBOTWIN_LOG_ROOT`.

`examples/simBenchmarks/Robotwin/eval_files/deploy_policy.yml` controls `normalization_mode` (`min_max` or `q99`), `unnorm_key`, and `action_mode` (`abs`); `host` and `port` are overridden at runtime.

#### 3. Low-level manual mode

```bash
# Terminal 1 (starvla env)
bash examples/simBenchmarks/Robotwin/eval_files/run_policy_server.sh /path/to/checkpoint.pt [gpu_id] [port]

# Terminal 2 (robotwin env)
conda activate robotwin
cd examples/simBenchmarks/Robotwin/eval_files
bash eval.sh adjust_bottle demo_clean my_eval 0 0 /path/to/checkpoint.pt 5694
```

</details>

### RoboTwin 2.0 task list

All tasks in RoboTwin 2.0 include:

```txt
adjust_bottle
beat_block_hammer
blocks_ranking_rgb
blocks_ranking_size
click_alarmclock
click_bell
dump_bin_bigbin
grab_roller
handover_block
handover_mic
hanging_mug
lift_pot
move_can_pot
move_pillbottle_pad
move_playingcard_away
move_stapler_pad
open_laptop
open_microwave
pick_diverse_bottles
pick_dual_bottles
place_a2b_left
place_a2b_right
place_bread_basket
place_bread_skillet
place_burger_fries
place_can_basket
place_cans_plasticbox
place_container_plate
place_dual_shoes
place_empty_cup
place_fan
place_mouse_pad
place_object_basket
place_object_scale
place_object_stand
place_phone_stand
place_shoe
press_stapler
put_bottles_dustbin
put_object_cabinet
rotate_qrcode
scan_object
shake_bottle_horizontally
shake_bottle
stack_blocks_three
stack_blocks_two
stack_bowls_three
stack_bowls_two
stamp_seal
turn_switch
```

All modes include `demo_clean` and `demo_randomized`.
