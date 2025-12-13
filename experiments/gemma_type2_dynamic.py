

SYSTEM_PROMT = """
Извлеки из данного текста нормативных требований структурированные паттерны в формате YAML согласно следующим правилам:

# Правила для построения паттернов

## Объекты
- Название: основное имя объекта или сущности
- Характеристика объекта: свойства, определяющие тип, назначение или состояние объекта
- Атрибут: конкретный параметр или свойство объекта
- Характеристика атрибута: дополнительные уточнения по атрибуту
- Часть объекта: составная часть или элемент объекта
- Отношение к другим объектам: связи и зависимости с другими объектами

## События
- Название: действие или процесс
- Характеристика объекта: свойства и особенности события
- Атрибут: параметры события
- Характеристика атрибута: уточнения параметров
- Часть объекта: элементы, вовлечённые в событие
- Отношение к другим объектам: связи события с объектами

## Требования
- Условия: конкретные условия применения требования, включающие описания характеристик объектов
- Вид требования: тип структурной связи требования (например, ОбъектN-ограничение-ОбъектM, СобытиеM-ОбъектN-ограничение)
- Множества: определение групп объектов и событий, участвующих в требовании (Например, ОбъектаN, ОбъектаM, СобытияN и т.д.)
- Тип требования: категория (расстояние, количество, ограничение и др.)
- Ключевые слова: слова-указатели на наличие требования
- Однозначное требование: Да/Нет (в зависимости от наличия диапазонов)
- Неявное требование: ссылки на прочие требования или вычисления
- Характеристики требования:
  - отношение: тип связи между объектами
  - ограничение: тип ограничения (не менее, не более и др.)
  - значение: числовое значение ограничения
  - ед.изм.: единицы измерения
  - диапазон: признак наличия диапазона значений
  - зависимость: зависимости от других параметров или условий

# Формат вывода (единственно верный, без добавлений):

СобытиеX:
Название: <значение>
Характеристика объекта: <значение>
Атрибут: <значение>
Характеристика атрибута: <значение>
Часть объекта: <значение>
Отношение к другим объектам: <значение>

ОбъектX:
Название: <значение>
Характеристика объекта: <значение>
Атрибут: <значение>
Характеристика атрибута: <значение>
Часть объекта: <значение>
Отношение к другим объектам: <значение>

ТребованиеX:
Условие1: <описание условия с характеристиками>
Условие2: <описание условия с характеристиками>
Вид требования: <вид>
Множество ОбъектаN: <перечень>
Множество ОбъектаM: <перечень>
Множество СобытияN: <перечень>
Тип требования: <тип>
Ключевые слова: <ключевые слова>
Однозначное требование: <Да/Нет>
Неявное требование: <Да/Нет/описание>
Характеристики требования:
отношение: <значение>
ограничение: <значение>
значение: <значение>
ед.изм: <значение>
диапазон: <значение>
зависимость: <значение>
"""



import os

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
import re
import logging

with open('file.txt', 'r', encoding='utf-8') as f:
    text = f.read()

text = re.sub(r'\n\s*\n+', '\n\n', text.strip())

blocks = text.split('\n\n')

data = []
id_counter = 1
i = 0

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"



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


test = [[{"role": "user", "content": SYSTEM_PROMT + sample['question']}] for sample in data[121:]]
test_small = [[{"role": "user", "content": "Сгенерируй паттерны для этого требования: " + sample['question']}] for sample in data[121:]]
data = data[:120]
dataset = Dataset.from_list(data)

MODEL_NAME = "unsloth/gemma-3-12b-it"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, attn_implementation="eager", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
generation_config = GenerationConfig.from_pretrained(MODEL_NAME)

print(dataset)

"""
def get_embedding(text):
    t = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    with torch.no_grad():
        model_output = model(**t)
    embeddings = model_output.last_hidden_state[:, 0, :]
    return embeddings[0].cpu().numpy()


def cosine_similarity(query_vector, document_vector):
    dot = np.dot(query_vector, document_vector)
    norm_query = np.linalg.norm(query_vector)
    norm_document = np.linalg.norm(document_vector)
    return dot / (norm_query * norm_document)


def remove_sim(arr, obj):
    return [i for i in arr if obj != i]


def make_promt(obj, objects: List[Any]):
    sorted_list = list(sorted(objects, key= lambda x: cosine_similarity(get_embedding(x), get_embedding(obj))))[0]
    sys_promt = SYSTEM_PROMT + "\n\n" + sorted_list[0]
    return sys_promt
"""


def create_conversation(sample):
    iden = randint(0, len(data) - 1)
    promt_sample = data[iden]
    return {
        "messages": [
            # {"role": "system", "content": system_message},
            {"role": "user", "content": SYSTEM_PROMT + sample["question"]},
            {"role": "assistant", "content": sample["answer"]}
        ]
    }

print(dataset)

dataset = dataset.map(create_conversation)

from trl import SFTTrainer, SFTConfig
#tokenized_dataset = dataset.map(lambda x: tokenizer(x['text'], truncation=True, padding='max_length'), batched=True)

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
)

args = SFTConfig(
    output_dir="gemma-text-to-entities",
    packing=True,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    optim="paged_adamw_32bit",
    logging_steps=10,
    save_strategy="epoch",
    learning_rate=2e-4,
    fp16=True,
    bf16=False,
    max_grad_norm=1,
    warmup_ratio=0.03,
    lr_scheduler_type="linear",
    dataset_kwargs={
        "add_special_tokens": False,
        "append_concat_token": True,
    }
)

peft_model = get_peft_model(model, peft_config)

trainer = SFTTrainer(
    model=peft_model,
    args=args,
    train_dataset=dataset,
    peft_config=peft_config,
    processing_class=tokenizer
)

from unsloth.chat_templates import train_on_responses_only

"""trainer = train_on_responses_only(
    trainer,
    instruction_part="<start_of_turn>user\n",
    response_part="<start_of_turn>model\n",
)"""

trainer_stats = trainer.train()


def tester(test_data):
    for promt in test_data:
        print("Входные данные: \n", promt)
        input_ids = tokenizer.apply_chat_template(
            promt, return_tensors="pt"
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=4096)

        print(output_ids)
        answer = tokenizer.decode(
            output_ids[0][input_ids.shape[-1]:],
            skip_special_tokens=True
        )
        print("Сгенерировано")
        print(answer)
tester(test_small)

peft_model.save_pretrained_merged("saiga_gemma_finetune_icl", tokenizer)