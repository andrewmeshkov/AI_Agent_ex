# -- coding: cp1251 --

import re

import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

with open('/src/file.txt', 'r', encoding='utf-8') as f:
    text = f.read()

text = re.sub(r'\n\s*\n+', '\n\n', text.strip())

blocks = text.split('\n\n')

data = []
id_counter = 1
i = 0

while i < len(blocks):
    block = blocks[i].strip()

    if block and not re.match(r'^(Объект|Требование|### Паттерны)', block):
        question = block

        answer_parts = []
        i += 1
        while i < len(blocks) and re.match(r'^(Объект|Требование|### Паттерны)', blocks[i].strip()):
            answer_parts.append(blocks[i].strip())
            i += 1

        answer = '\n\n'.join(answer_parts) if answer_parts else ''

        if answer:
            question = re.sub(r'\s+', ' ', question).strip()
            data.append({
                'id': id_counter,
                'question': question,
                'answer': answer
            })
            id_counter += 1
    else:
        i += 1

dataset = Dataset.from_list(data)


def create_conversation(sample, tokenizer):
    otp =  tokenizer(
    sample["question"], sample["answer"],  # строка или кортеж из двух строк (для диалогов)
    padding='max_length',
    truncation=True,
    max_length=512,
    return_tensors='pt',
    return_token_type_ids=True  # Важно!
    )

    inputs = tokenizer({{"role": "user", "content": sample["question"]},
            {"role": "assistant", "content": sample["answer"]}}, padding="max_length", truncation=True)
    # Не добавляем token_type_ids
    return {
        "input_ids": inputs["input_ids"],
        "attention_mask": inputs["attention_mask"],
         "token_type_ids": inputs.get("token_type_ids")  # убираем
    }

"""
    return {
        "messages": [
            # {"role": "system", "content": system_message},
            {"role": "user", "content": sample["question"]},
            {"role": "assistant", "content": sample["answer"]}
        ]
    }
    """

model_id = "unsloth/gemma-3-12b-it"  # "unsloth/gemma-3-1b-it"
tokenizer = AutoTokenizer.from_pretrained(model_id)

dataset = dataset.map(lambda x : create_conversation(x, tokenizer))

# AutoModelForImageTextToText // AutoModelForCausalLM

if torch.cuda.get_device_capability()[0] >= 8:
    torch_dtype = torch.bfloat16
else:
    torch_dtype = torch.float16

model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="eager", device_map="auto")


peft_config = LoraConfig(
    lora_alpha=8,
    lora_dropout=0,
    r=8,
    bias="none",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    task_type="CAUSAL_LM",
    modules_to_save=["lm_head", "embed_tokens"]
    # make sure to save the lm_head and embed_tokens as you train the special tokens
)

args = SFTConfig(
    output_dir="/src/gemma-text-to-entities",  # directory to save and repository id
    packing=True,  # Groups multiple samples in the dataset into a single sequence
    num_train_epochs=3,  # number of training epochs
    per_device_train_batch_size=1,  # batch size per device during training
    gradient_accumulation_steps=4,  # number of steps before performing a backward/update pass
    gradient_checkpointing=True,  # use gradient checkpointing to save memory
    optim="paged_adamw_32bit",  # use adamw optimizer
    logging_steps=10,  # log every 10 steps
    save_strategy="epoch",  # save checkpoint every epoch
    learning_rate=2e-4,  # learning rate, based on QLoRA paper
    fp16=True if torch_dtype == torch.float16 else False,  # use float16 precision
    bf16=True if torch_dtype == torch.bfloat16 else False,  # use bfloat16 precision
    max_grad_norm=1,  # max gradient norm
    warmup_ratio=0.03,  # warmup ratio
    lr_scheduler_type="linear",  # use linear learning rate scheduler
    # report_to="wandb",                      # report metrics to wandb
    dataset_kwargs={
        "add_special_tokens": False,  # We template with special tokens
        "append_concat_token": True,  # Add EOS token as separator token between examples
    }
)

trainer = SFTTrainer(
    model=model,
    args=args,
    train_dataset=dataset,
    peft_config=peft_config,
    processing_class=tokenizer
)

trainer.train()

model.save_pretrained_merged(
    "gemma_tuned",
    tokenizer,
    save_method="merged_16bit"
)