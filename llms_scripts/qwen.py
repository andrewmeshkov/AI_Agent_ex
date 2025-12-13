import datasets
from unsloth import FastVisionModel
from datasets import load_dataset
import os
import numpy as np
import base64
from transformers import AutoProcessor
from PIL import Image
import torch
import requests, json
import os
import numpy as np
from PIL import Image
from glob import glob

print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")

model, tokenizer = FastVisionModel.from_pretrained(
    "unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit",
    load_in_4bit=True,
    use_gradient_checkpointing="unsloth"
)

print("Model loaded successfully!")
print(f"GPU memory used: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

from io import BytesIO

import torch
import requests, json
import os
import numpy as np
from PIL import Image

annot_file_name = "_annotations.train.jsonl"


def get_image(url):
    response = requests.get(url)
    img_data = response.content
    image = Image.open(BytesIO(img_data))
    return image


def file_url(file_ind):
    return f"https://transform.roboflow.com/drar102toRSt9I50rEwuo88vvzX2/{file_ind}/transformed.jpg"


# Format samples for training
def format_sample_for_training(sample):
    """Convert LVIS sample to Qwen training format"""

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",
         "content": [{"type": "image"},
                     {"type": "text", "text": "detect Test-separator"}]},
        {"role": "assistant", "content": sample['messages'][-1]['content']}
    ]

    # rint(sample)

    exp = {
        'messages': conversation,
        'image': get_image(sample['messages'][2]['content'][0]['image_url']['url'])
    }
    print(exp)
    return exp

def get_label(id):
    pt = "/hm/labels/*"
    print(glob(pt), id)
    for i in glob(pt):
        if id in i:
            return i
    return None

def get_xy(path):
    c = 640
    res = ""
    for line in [i[:-1] for i in open(path).readlines()]:
        res = res + " ".join([str(c*float(j)) for j in line.split()[1:]]) + " Test separator ; "
    return res


def get_image_by_id(id):
    path = ""
    pt = "/hm/images/*"
    print(glob(pt), id)
    for i in glob(pt):
        if id in i:
            path = i
    return Image.open(path)

def format_exp(sample):
    #image = get_image(sample['messages'][2]['content'][0]['image_url']['url']).convert("RGB")

    idx = sample['messages'][2]['content'][0]['image_url']['url'].split("/")[-2]
    image = get_image_by_id(idx)

    return {
        "messages": [
            {"role": "system", "content": "You are assistent that detect Test separator in <x_center> <y_center> <width> <height> xy coordinates format"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "detect Test-separator"},
                    {"type": "image", "image": image},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": get_xy(get_label(idx))}],
            },
        ]
    }


lines = [i[:-1] for i in open(annot_file_name).readlines()]

train_subset = lines[:43]
eval_subset = lines[43:49]

formatted_train_list = [format_exp(json.loads(i)) for i in train_subset if i is not None]
formatted_eval_list = [format_exp(json.loads(i)) for i in eval_subset if i is not None]

"""
formatted_train_list = [item for item in formatted_train_list if item is not None]
formatted_eval_list = [item for item in formatted_eval_list if item is not None]

train_data = {
    "messages": ["detect Test-separator" + " <completion> " + item["messages"][-1]["content"] for item in
               formatted_train_list],
    "image": [item["image"] for item in formatted_train_list]
}

eval_data = {
    "messages": ["detect Test-separator" + " <completion> " + item["messages"][-1]["content"] for item in
               formatted_eval_list],
    "image": [item["image"] for item in formatted_eval_list]
}

train_dataset = datasets.Dataset.from_dict(train_data)
eval_dataset = datasets.Dataset.from_dict(eval_data)

"""
# Enable training mode
FastVisionModel.for_training(model)

# Configure LoRA (Low-Rank Adaptation) for efficient training
model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=True,  # Train vision parts
    finetune_language_layers=True,  # Train language parts
    finetune_attention_modules=True,  # Train attention
    finetune_mlp_modules=True,  # Train decision making
    r=32,  # Higher rank for complex tasks
    lora_alpha=32,  # Scaling parameter
    lora_dropout=0.1,  # Prevent overfitting
    bias="none",
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)

print(f"Model ready for training!")
print(f"Trainable parameters: {model.num_parameters()}")

from transformers import TrainingArguments, AutoProcessor
from trl import SFTTrainer, SFTConfig
from unsloth.trainer import UnslothVisionDataCollator



# Set up training parameters
training_args = TrainingArguments(
    # Core settings
    per_device_train_batch_size=1,  # Small batches for memory
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,  # Effective batch size of 16
    warmup_steps=50,  # Gradual learning rate increase
    num_train_epochs=2,  # Train for 2 full passes
    max_steps=500,  # Or stop at 500 steps

    # Learning settings
    learning_rate=1e-4,  # Conservative learning rate
    optim="adamw_8bit",  # Memory-efficient optimizer
    weight_decay=0.01,  # Prevent overfitting
    lr_scheduler_type="cosine",  # Smooth learning rate decay

    # Evaluation and saving
    eval_strategy="steps",
    eval_steps=50,  # Evaluate every 50 steps
    save_steps=100,  # Save checkpoint every 100 steps
    logging_steps=10,  # Log every 10 steps

    # Memory optimization
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    dataloader_pin_memory=False,
    remove_unused_columns=False,

    # Output settings
    output_dir="./qwen-multitask-lvis",
    seed=3407,
    data_seed=3407,
)
args = SFTConfig(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    warmup_steps=5,
    max_steps=30,
    # num_train_epochs = 1, # Set this instead of max_steps for full training runs
    learning_rate=2e-4,
    logging_steps=1,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    output_dir="outputs",
    num_train_epochs=2,
    report_to="none",  # For Weights and Biases

    # You MUST put the below items for vision finetuning:
    remove_unused_columns=False,
    dataset_text_field="",
    max_length=2048,
    completion_only_loss=False
)

print("Training configuration ready!")


def no_op_formatting_func(example, tokenizer):
    return [example]

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=UnslothVisionDataCollator(model, tokenizer),
    train_dataset=formatted_train_list,
    args=args
)

# Check memory usage before training
print(f"GPU memory before training: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

# Start training
print("\nStarting training...")
print("This will take 30-60 minutes depending on your hardware.")
print("=" * 60)

trainer.train()

print("\nTraining completed!")
print(f"GPU memory after training: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")

print("\nTesting model after training...")


def test_model_performance(model, tokenizer, test_samples, prefix=""):
    """Test how well the model understands multi-task instructions"""

    print(f"\n{prefix}TESTING MODEL PERFORMANCE")
    print("=" * 60)

    for i, sample in enumerate(test_samples[:5]):
        messages = sample["messages"]
        print(messages)
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(messages[1]['content'][-1]['image'], input_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=1000, temperature=0.1)

        response = tokenizer.decode(outputs[0])
        predicted = response.split("assistant")[-1].strip()

        # Check what the model understood
        has_detection = "bbox" in predicted.lower() or "bounding" in predicted.lower()
        has_segmentation = "segment" in predicted.lower() or "mask" in predicted.lower()
        has_structure = "{" in predicted and "}" in predicted

        print(f"Test {i + 1}:")
        print(f"{predicted}...")
        print(f"Understands Detection: {has_detection}")
        print(f"Understands Segmentation: {has_segmentation}")
        print("-" * 50)



# pre_results = test_model_performance(model, tokenizer, formatted_eval_list, "BEFORE TRAINING - ")

post_results = test_model_performance(model, tokenizer, formatted_eval_list, "AFTER TRAINING - ")


# Compare before and after
def compare_results(pre_results, post_results):
    """Show the improvement in model performance"""

    metrics = ['understands_detection', 'understands_segmentation', 'gives_structured_output']

    print("\n" + "=" * 60)
    print("PERFORMANCE IMPROVEMENT SUMMARY")
    print("=" * 60)

    for metric in metrics:
        pre_score = np.mean(pre_results[metric]) * 100
        post_score = np.mean(post_results[metric]) * 100
        improvement = post_score - pre_score

        metric_name = metric.replace('_', ' ').title()
        print(f"{metric_name}:")
        print(f"  Before Training: {pre_score:.1f}%")
        print(f"  After Training:  {post_score:.1f}%")
        if improvement > 0:
            print(f"  Improvement:     +{improvement:.1f}% ?")
        else:
            print(f"  Change:          {improvement:.1f}% ??")
        print()



model.save_pretrained(save_directory = ".")
tokenizer.save_pretrained(save_directory = ".")

model.save_pretrained_merged(
    "qwen-multitask-lvis-merged",
    tokenizer,
    save_method="merged_16bit"
)
