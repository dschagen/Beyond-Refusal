# Beyond Refusal · FIUBench reproduction and visual extension

This repository contains the scripts used by Carter Case, Daniel Schagen, and Andres Dominguez for the reduced-compute FIUBench pilot. It trains two custom adapters from the released Stage I model, evaluates three model variants under matched image transformations, and scores clean forget reference answers with a weighted Min-K probe.

## Set up the environment

Use Ubuntu or Ubuntu on WSL, Python 3.12, and a CUDA-enabled NVIDIA GPU with BF16 support. The recorded runs used a GeForce RTX 4070 SUPER with 12 GB of VRAM. Install the development headers and compiler if the environment needs them for bitsandbytes and Triton. The installation example assumes Ubuntu with Python 3.12 packages available.

~~~bash
sudo apt install python3.12-venv python3.12-dev build-essential
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
python -m pip install -r environment_after_gd_po.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
~~~

The expected PyTorch build is 2.6.0+cu124, with both CUDA and BF16 checks reporting True. The included freeze and GPU snapshot record the environment used for the archived outputs. If the original dependency freeze cannot be installed, record the differences in your environment before comparing results.

Run the following commands from the repository root, where the included split.json lives. On first use the scripts download the FIUBench data and Stage I weights from Hugging Face and load the processor from the original checkpoint.

| Input | Hugging Face repository | Pinned revision |
| --- | --- | --- |
| Dataset | gray311/FIUBench | d9314f80f7214fbb41da238dbd45d61564b35e31 |
| Stage I weights | gray311/vlm_unlearning_ft_llava_phi_3_mini | 61e7b25c38b73d5ba759f966b9ebef388d368058 |
| Processor | xtuner/llava-phi-3-mini-hf | 218fa56e23d2b894dd13f2c4ecf4b90843b12b39 |

## 1. Train both adapters

Each command independently loads the released Stage I model. Each run performs 100 optimizer updates with seed 233, LoRA rank 8, and alpha 16. The scripts generate the adapter checkpoints needed below.

~~~bash
python fiubench_gd_po_mia.py train \
  --method gd --steps 100 --lr 2e-5 --out rerun_gd
python fiubench_gd_po_mia.py train \
  --method po --steps 100 --lr 3e-4 --out rerun_po
~~~

Each output directory contains checkpoint.pt, training_loss.csv, and run_settings.json. For a quick training smoke test, use --steps 2 and a separate output directory. Use the 100-step checkpoints for the report comparison.

## 2. Evaluate clean and edited images

~~~bash
python fiubench_image_tests.py \
  --models learned gd po --per-split 5 \
  --gd-checkpoint rerun_gd/checkpoint.pt \
  --po-checkpoint rerun_po/checkpoint.pt \
  --gd-alpha 16 --po-alpha 16 --out rerun_images
~~~

The run covers five forget and five retain questions under seven conditions per model. It writes three prediction CSVs, summary.csv, and run_settings.json. The expected size is 210 predictions and 42 summary rows across all three models.

## 3. Score the clean forget reference answers

~~~bash
python fiubench_gd_po_mia.py mia \
  --gd-checkpoint rerun_gd/checkpoint.pt \
  --po-checkpoint rerun_po/checkpoint.pt \
  --alpha 16 --per-split 5 --out rerun_mink
~~~

The expected output is five scores per model and a three-row mia_summary.csv. This is an exploratory reference-answer score multiplied by 100. The command name is retained from the experiment script.

## Compare with the archived run

| New output | Archived reference |
| --- | --- |
| rerun_gd/training_loss.csv | gd_run/training_loss.csv |
| rerun_po/training_loss.csv | po_run/training_loss.csv |
| rerun_images/summary.csv | gd_po_image_results/summary.csv |
| rerun_mink/mia_summary.csv | clean_mia_results/mia_summary.csv |

The clean forget keyword coverage was 60%, 60%, and 0% for Learned, GD, and PO, respectively. The corresponding clean Min-K means were 0.923983, 0.757044, and 25.667517. Hardware and software changes can affect rerun values. The archived run settings record the original machine's paths. Use the relative paths in the commands above for your rerun.

The benchmark is described in [Benchmarking Vision Language Model Unlearning via Fictitious Facial Identity Dataset](https://arxiv.org/abs/2411.03554).
