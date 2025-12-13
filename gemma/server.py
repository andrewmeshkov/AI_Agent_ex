import logging
import os
import requests
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer, GenerationConfig
from zipfile import ZipFile
from prompts import *

logging.basicConfig(format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

url = "https://pineforest-ai.com/wp-content/uploads/auto_design/gemma_adapters.zip"

if not os.path.exists("/data/gemma_adapters"):
    os.makedirs("/data/gemma_adapters", exist_ok=True)
    logger.info("downloading adapters from server")
    r = requests.get(url)
    with open("/data/gemma_adapters/gemma_adapters.zip", 'wb') as out:
        out.write(r.content)
    with ZipFile("/data/gemma_adapters/gemma_adapters.zip", 'r') as zObject:
        zObject.extractall(path="/data/gemma_adapters")


def generate(model, generation_config, tokenizer, messages, max_new_tokens):
    generation_config.max_new_tokens = max_new_tokens
    if isinstance(messages, str):
        prompt = tokenizer.apply_chat_template([
            {
                "role": "system",
                "content": SYSTEM_PROMT
            },
            {
                "role": "user",
                "content": messages
            }
        ], tokenize=False, add_generation_prompt=True)
    else:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    data = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    data = {k: v.to(model.device) for k, v in data.items()}
    output_ids = model.generate(**data, generation_config=generation_config, temperature=1.0)[0]
    output_ids = output_ids[len(data["input_ids"][0]):]
    output = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    return output


model = None
#model = AutoModel.from_pretrained("IlyaGusev/saiga_gemma3_12b")
#peft_model = PeftModel.from_pretrained(model, "/data/gemma_adapters")
#tokenizer = AutoTokenizer.from_pretrained("IlyaGusev/saiga_gemma3_12b")
#generation_config = GenerationConfig.from_pretrained("IlyaGusev/saiga_gemma3_12b")

app = FastAPI()

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PromptData(BaseModel):
    messages: list | str = None


@app.post("/generate")
def process(data: PromptData):
    messages = data.messages
    #response = generate(peft_model, generation_config, tokenizer, messages, max_new_tokens=2000)
    response = "generated response"
    return {"response": response}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8052)
