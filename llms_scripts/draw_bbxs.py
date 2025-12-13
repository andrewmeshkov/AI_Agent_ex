from glob import glob
from io import BytesIO
import numpy as np
import json
import requests
import torchvision as torchvision
from PIL import Image
from sympy.printing.pytorch import torch
from torchvision.utils import draw_bounding_boxes
from torchvision.transforms import PILToTensor
from torchvision import transforms
file_name = "dd"


def get_image(url):
    response = requests.get(url)
    img_data = response.content
    image = Image.open(BytesIO(img_data))
    return image

def line_to_box(line, img):
    x_c, y_c, w, h = line[0], line[1], line[2], line[3]

    width, height = img.size

    x_c *= width
    y_c *= height
    w *= width
    h *= height
    print([x_c-w/2, y_c-h/2, x_c+w/2, y_c+h/2])
    return [x_c-w/2, y_c-h/2, x_c+w/2, y_c+h/2]

lines = [i[:-1] for i in open(file_name).readlines()]

def get_image_path(idx):
    pt = "images/*"
    for i in glob(pt):
        if idx in i:
            return i

files = glob("labels/*")

eval_subset = files

def get_img(sample):
    idx = sample.split(".")[-2]

    image = Image.open(get_image_path(idx))
    bbox = list(map(float, open(sample).readlines()[0][2:-1].split()))
    return image, bbox

arr= [get_img(i) for i in eval_subset]



for i, el in enumerate(arr):
    img = el[0]
    box = torch.tensor(line_to_box(el[1], img))
    print(box)
    box = box.unsqueeze(0)

    transform = transforms.Compose([
        transforms.PILToTensor()
    ])

    img = draw_bounding_boxes(transform(img), box, width=2,
                              colors="green",
                              fill=True)

    img = torchvision.transforms.ToPILImage()(img)
    img.save(f"bb{i}.jpg")