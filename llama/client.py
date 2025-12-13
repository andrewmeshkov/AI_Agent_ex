import os
import socketio
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

LLAMA_CONNECTOR_URL = "0.0.0.0"
MODEL_NAME = "IlyaGusev/saiga_gemma3_12b"
sio = socketio.Client()

DEFAULT_SYSTEM_PROMPT = "Ты — Сайга, русскоязычный автоматический ассистент. Тнеюе надо генерировать паттерны по заданым требованиям."

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    load_in_8bit=False,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
model.eval()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
generation_config = GenerationConfig.from_pretrained(MODEL_NAME)
print(generation_config)

def generate(prompt, max_new_tokens):
    generation_config.max_new_tokens = max_new_tokens
    prompt = tokenizer.apply_chat_template([{
        "role": "system",
        "content": DEFAULT_SYSTEM_PROMPT
    }, {
        "role": "user",
        "content": prompt
    }], tokenize=False, add_generation_prompt=True)
    data = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    data = {k: v.to(model.device) for k, v in data.items()}
    output_ids = model.generate(**data, generation_config=generation_config)[0]
    output_ids = output_ids[len(data["input_ids"][0]):]
    output = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    return output


@sio.event
def connect():
    print('connection established')

@sio.on('generate')
def response(data):
    output = generate(data["prompt"], data["max_new_tokens"])    
    return {'response': output}

@sio.event
def disconnect():
    print('disconnected from server')

sio.connect(f'{LLAMA_CONNECTOR_URL}:3333')
sio.wait()