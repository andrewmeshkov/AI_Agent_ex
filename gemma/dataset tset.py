# -- coding: cp1251 --

import re

import os

import datasets

os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

with open('Сборный файл от 19.09.2025.txt', 'r', encoding='utf-8') as f:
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
            data.append({"user": question, "assistant": answer})

            id_counter += 1
    else:
        i += 1

dataset = datasets.Dataset.from_list(data)

import torch
def formatting_prompts_func(examples):
    convos = [{"content": examples["user"], "role": "user"},
              {"content": examples["assistant"], "role": "assistant"},
              ]

    texts = [convo for
             convo in convos]
    return {"text": texts, }


dataset = dataset.map(formatting_prompts_func, batched=True)
print(dataset)