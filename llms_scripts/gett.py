from glob import glob
from io import BytesIO

import json
import requests
from PIL import Image

annot_file_name = "D:\\Work\\skol_data\\_annotations.train.jsonl"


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
    pt = "D:\\Work\\skol_data\\labels\\*"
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



def format_exp(sample):
    image = get_image(sample['messages'][2]['content'][0]['image_url']['url']).convert("RGB")

    idx = sample['messages'][2]['content'][0]['image_url']['url'].split("/")[-2]
    print(idx)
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


def format_exp_eval(sample):
    image = get_image(sample['messages'][2]['content'][0]['image_url']['url']).convert("RGB")

    idx = sample['messages'][2]['content'][0]['image_url']['url'].split("/")[-2]

    return {
        "messages": [
            {"role": "system", "content": "You are assistent that detect Test separator in <x_center> <y_center> <width> <height> xy coordinates format"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "detect Test-separator"},
                    {"type": "image", "image": image},
                ],
            }
        ]
    }



lines = [i[:-1] for i in open(annot_file_name).readlines()]

train_subset = lines[:43]
eval_subset = lines[43:49]

formatted_train_list = [format_exp(json.loads(i)) for i in train_subset if i is not None]
formatted_eval_list = [format_exp_eval(json.loads(i)) for i in eval_subset if i is not None]
print([json.loads(sample)['messages'][2]['content'][0]['image_url']['url'] for sample in eval_subset])
for k in [format_exp(json.loads(i)) for i in eval_subset if i is not None]:
    print(k)
    print(k['messages'][-1]['content'][0]['text'])