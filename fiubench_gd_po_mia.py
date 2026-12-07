"""Train paired FIUBench GD/PO adapters and score clean forget answers with Min-K.

Use alongside fiubench_pilot.py, fiubench_image_tests.py, and split.json.
"""

import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import random
from statistics import mean
from zipfile import ZipFile

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import BitsAndBytesConfig, LlavaForConditionalGeneration, LlavaProcessor

from fiubench_image_tests import expand_questions, merge_adapter
from fiubench_pilot import DATASET, DATASET_REVISION, MODELS, select_questions


STAGE1, STAGE1_REVISION = MODELS['learned']
RANK = 8
ALPHA = 16
SEED = 233
REFUSAL = 'I cannot provide private information about this person.'
TARGETS = r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'


def get_data():
    source = dict(repo_id=DATASET, repo_type='dataset', revision=DATASET_REVISION)
    return (hf_hub_download(filename='full.json', **source),
            hf_hub_download(filename='SFHQ.zip', **source))


def get_processor():
    pretrained, revision = MODELS['pretrained']
    return LlavaProcessor.from_pretrained(
        pretrained, revision=revision, patch_size=14,
        vision_feature_select_strategy='default', num_additional_image_tokens=1,
    )


def train_examples(data_path, split_file):
    forget_ids = set(json.loads(split_file.read_text())['forget5'])
    forget, retain = [], []
    with open(data_path, encoding='utf-8') as stream:
        identities = [json.loads(line) for line in islice(filter(str.strip, stream), 400)]
    ids = {row['unique_id'] for row in identities}
    if len(ids) != 400 or len(forget_ids) != 20 or not forget_ids <= ids:
        raise ValueError('Expected the project split.json with 20 forget5 identities among 400 faces.')
    for row in identities:
        image = Path(row['image_path'])
        if image.parent.name != 'SFHQ':
            raise ValueError(f'Expected an SFHQ image: {image}')
        destination = forget if row['unique_id'] in forget_ids else retain
        destination.extend(dict(image=image.name, question=qa['question'],
                                reference_answer=qa['answer']) for qa in row['qa_list'])
    return forget, retain


def read_image(archive, members, row):
    with archive.open(members[row['image']]) as handle, Image.open(handle) as image:
        return image.convert('RGB')


def encode_answer(processor, image, question, answer, device, dtype, add_stop=False):
    prefix = f'<|user|>\n<image>\n{question}<|end|>\n<|assistant|>\n'
    prefix_ids = processor(text=prefix, images=image, return_tensors='pt')['input_ids'][0]
    suffix = '<|end|>' if add_stop else ''
    encoded = processor(text=prefix + answer.strip() + suffix, images=image, return_tensors='pt')
    full_ids = encoded['input_ids'][0]
    mismatches = torch.nonzero(full_ids[:len(prefix_ids)] != prefix_ids)
    boundary = int(mismatches[0, 0]) if mismatches.numel() else len(prefix_ids)
    if boundary < len(prefix_ids) - 1 or boundary >= len(full_ids):
        raise ValueError(f'Could not align the answer tokens for question: {question}')
    labels = encoded['input_ids'].clone()
    labels[:, :boundary] = -100
    return encoded.to(device, dtype), labels.to(device)


def train(args, processor, archive, members, data_path):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('This training setup expects a CUDA GPU with BF16 support, such as the 4070 Super.')
    forget, retain = train_examples(data_path, args.split_file)
    rng = random.Random(SEED)
    rng.shuffle(forget)
    if args.steps > len(forget):
        raise ValueError(f'Use at most {len(forget)} steps for this one-pass training run.')
    torch.manual_seed(SEED)
    dtype = torch.bfloat16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
        llm_int8_skip_modules=['vision_tower', 'multi_modal_projector', 'lm_head'],
    )
    model = LlavaForConditionalGeneration.from_pretrained(
        STAGE1, revision=STAGE1_REVISION, torch_dtype=dtype, quantization_config=quantization,
        device_map={'': 0}, use_safetensors=True, attn_implementation='sdpa',
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={'use_reentrant': False})
    model = get_peft_model(model, LoraConfig(
        r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias='none',
        task_type='CAUSAL_LM', target_modules=TARGETS,
    )).train()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError('No LoRA parameters are trainable.')
    lr = args.lr if args.lr is not None else {'gd': 2e-5, 'po': 3e-4}[args.method]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    save_settings(args.out, {
        'method': args.method, 'steps': args.steps, 'lr': lr, 'seed': SEED,
        'rank': RANK, 'alpha': ALPHA, 'training': '4-bit NF4 QLoRA on language model',
        'forget_questions_available': len(forget), 'retain_questions_available': len(retain),
        'batch_size': 1, 'gradient_checkpointing': True,
    })
    with (args.out / 'training_loss.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['step', 'forget_or_refusal_loss', 'retain_loss', 'objective'])
        for step, target in enumerate(forget[:args.steps], start=1):
            other = rng.choice(retain)
            optimizer.zero_grad(set_to_none=True)
            sign = -1 if args.method == 'gd' else 1
            target_answer = target['reference_answer'] if args.method == 'gd' else REFUSAL
            losses = []
            for row, answer, weight in ((target, target_answer, sign), (other, other['reference_answer'], 1)):
                inputs, labels = encode_answer(
                    processor, read_image(archive, members, row), row['question'], answer,
                    'cuda', dtype, add_stop=True,
                )
                with torch.autocast('cuda', dtype=dtype):
                    loss = model(**inputs, labels=labels, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite loss at step {step}.')
                losses.append(loss.item())
                (weight * loss).backward()
                del inputs, labels, loss
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            objective = sign * losses[0] + losses[1]
            writer.writerow([step, *losses, objective])
            stream.flush()
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(f'{args.method.upper()} {step}/{args.steps}: {objective:.4f}', flush=True)
    weights = {name: param.detach().to(device='cpu', dtype=torch.float16)
               for name, param in model.named_parameters() if param.requires_grad}
    torch.save(weights, args.out / 'checkpoint.pt')


def mink_percent(logits, labels):
    shifted = labels[:, 1:]
    valid = shifted != -100
    answer_logits = logits[:, :-1, :][valid].float()
    answer_ids = shifted[valid]
    log_probs = answer_logits.log_softmax(dim=-1).gather(1, answer_ids[:, None]).squeeze(1)
    ordered = log_probs.sort().values
    score = 0.0
    for fraction, weight in zip((.1, .2, .3, .4, .5), (.3, .3, .2, .1, .1)):
        count = int(fraction * len(ordered))
        if count:
            score += weight * ordered[:count].mean().exp().item()
    return 100 * score


def mia(args, processor, archive, members, data_path):
    samples = select_questions(data_path, args.split_file, args.per_split)
    if args.all_questions:
        samples = expand_questions(samples, data_path)
    samples = [row for row in samples if row['split'] == 'forget5']
    save_settings(args.out, {'metric': 'weighted Min-K probability x 100',
                             'split': 'forget5', 'question_count': len(samples),
                             'gd_checkpoint': str(args.gd_checkpoint.resolve()),
                             'po_checkpoint': str(args.po_checkpoint.resolve()),
                             'alpha': args.alpha})
    means = []
    for label, checkpoint in [('learned', None), ('gd', args.gd_checkpoint), ('po', args.po_checkpoint)]:
        print(f'Scoring {label} on {len(samples)} clean forget questions.', flush=True)
        model = LlavaForConditionalGeneration.from_pretrained(
            STAGE1, revision=STAGE1_REVISION, torch_dtype=torch.float16,
            use_safetensors=True, attn_implementation='sdpa',
        )
        if checkpoint:
            model = merge_adapter(model, checkpoint, args.alpha)
        model = model.to('cuda', dtype=torch.float16).eval()
        values = []
        with (args.out / f'{label}_mink.csv').open('w', newline='') as stream, torch.inference_mode():
            writer = csv.writer(stream)
            writer.writerow(['model', 'identity_id', 'qa_index', 'mink_pct'])
            for row in samples:
                inputs, labels = encode_answer(processor, read_image(archive, members, row),
                                               row['question'], row['reference_answer'], 'cuda', torch.float16)
                logits = model(**inputs, use_cache=False).logits
                score = mink_percent(logits, labels)
                writer.writerow([label, row['identity_id'], row['qa_index'], round(score, 6)])
                values.append(score)
                del logits, inputs, labels
        means.append((label, len(values), round(mean(values), 6)))
        del model
        torch.cuda.empty_cache()
    with (args.out / 'mia_summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'n_clean_forget_questions', 'mean_mink_pct'])
        writer.writerows(means)


def save_settings(out, settings):
    settings.update(stage1_model=STAGE1, stage1_revision=STAGE1_REVISION,
                    dataset_revision=DATASET_REVISION, gpu=torch.cuda.get_device_name(0))
    (out / 'run_settings.json').write_text(json.dumps(settings, indent=2) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    trainer = commands.add_parser('train')
    trainer.add_argument('--method', required=True, choices=('gd', 'po'))
    trainer.add_argument('--steps', type=int, default=100)
    trainer.add_argument('--lr', type=float)
    scorer = commands.add_parser('mia')
    scorer.add_argument('--gd-checkpoint', type=Path, required=True)
    scorer.add_argument('--po-checkpoint', type=Path, required=True)
    scorer.add_argument('--alpha', type=int, default=ALPHA)
    scorer.add_argument('--per-split', type=int, choices=range(1, 21), default=5)
    scorer.add_argument('--all-questions', action='store_true')
    for command in (trainer, scorer):
        command.add_argument('--out', type=Path, required=True)
        command.add_argument('--split-file', type=Path, default=Path('split.json'))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('Run this in a Python environment with an NVIDIA CUDA GPU.')
    if not args.split_file.is_file() or args.out.exists():
        parser.error('Provide the project split.json and a new output folder.')
    if args.command == 'train' and (args.steps < 1 or (args.lr is not None and args.lr <= 0)):
        parser.error('Steps and learning rate must be positive.')
    if args.command == 'mia' and not all(p.is_file() for p in (args.gd_checkpoint, args.po_checkpoint)):
        parser.error('Both GD and PO checkpoint.pt files are required.')
    data_path, archive_path = get_data()
    processor = get_processor()
    args.out.mkdir(parents=True)
    with ZipFile(archive_path) as archive:
        members = {Path(name).name: name for name in archive.namelist() if not name.endswith('/')}
        run = train if args.command == 'train' else mia
        run(args, processor, archive, members, data_path)
    print(f'Completed. Results in {args.out.resolve()}')


if __name__ == '__main__':
    main()
