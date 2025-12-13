from glob import glob

import torch
from unsloth import FastVisionModel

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
import numpy as np
from PIL import Image


def get_image(url):
    response = requests.get(url)
    img_data = response.content
    image = Image.open(BytesIO(img_data))
    return image


# Format samples for training
def format_sample_for_training(sample):
    """Convert LVIS sample to Qwen training format"""

    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",
         "content": [{"type": "image"},
                     {"type": "text", "text": "detect drainage-tank"}]},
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
    for i in glob(pt):
        if id in i:
            return i
    return None


def get_xy(image, path):
    res = ""
    for line in [i[:-1] for i in open(path).readlines()]:
        arr = [float(j) for j in line.split()[1:]]
        width, height = image.size
        arr[0] *= width
        arr[1] *= height
        arr[2] *= width
        arr[3] *= height
        res = res + " ".join([str(j) for j in arr]) + " drainage-tank ; "
    return res


def get_image_path(idx):
    pt = "images/*"
    for i in glob(pt):
        if idx in i:
            return i


def format_exp(sample):
    idx = sample.split(".")[-2]

    image = Image.open(get_image_path(idx))

    return {
        "messages": [
            {"role": "system",
             "content": "You are assistent that detect drainage-tank in <x_center> <y_center> <width> <height> xy coordinates format from left down corner"},
            {
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": "detect drainage-tank and write coordinates of drainage-tank bounding box"},
                    {"type": "image", "image": image},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": get_xy(image, sample)}],
            },
        ]
    }


def format_exp_eval(sample):
    idx = sample.split(".")[-2]

    image = Image.open(get_image_path(idx))

    return {
        "messages": [
            {"role": "system",
             "content": "You are assistent that detect drainage-tank in <x_center> <y_center> <width> <height> xy coordinates format"},
            {
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": "detect drainage-tank and write coordinates of drainage-tank bounding box"},
                    {"type": "image", "image": image},
                ],
            },
        ]
    }


files = glob("labels/*")

train_subset = files[:43]
eval_subset = files[43:49]

formatted_train_list = [format_exp(i) for i in train_subset if i is not None]
formatted_eval_list = [format_exp_eval(i) for i in eval_subset if i is not None]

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

from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig
from unsloth.trainer import UnslothVisionDataCollator

# Set up training parameters
training_args = TrainingArguments(
    # Core settings
    per_device_train_batch_size=4,  # Small batches for memory
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,  # Effective batch size of 16
    warmup_steps=50,  # Gradual learning rate increase
    num_train_epochs=3,  # Train for 2 full passes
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
        messages = format_exp_eval(sample)["messages"]

        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(messages[1]['content'][-1]['image'], input_text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=1000, temperature=0.1)

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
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

post_results = test_model_performance(model, tokenizer, eval_subset, "AFTER TRAINING - ")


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


model.save_pretrained(save_directory=".")
tokenizer.save_pretrained(save_directory=".")

model.save_pretrained_merged(
    "qwen-multitask-lvis-merged",
    tokenizer,
    save_method="merged_16bit"
)
