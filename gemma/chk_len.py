import re
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

path = "D:\\Work\\skol_data\\file.txt"

with open(path, 'r', encoding='utf-8') as f:
    text = f.read()

text = re.sub(r'\n\s*\n+', '\n\n', text.strip())

blocks = text.split('\n\n')

bar_data = []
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
            bar_data.append([len(question), question])
            data.append({
                'id': id_counter,
                'question': question,
                'answer': answer
            })
            id_counter += 1
    else:
        i += 1



for i in bar_data:
    if i[0] > 512:
        print(i[0], i[1])