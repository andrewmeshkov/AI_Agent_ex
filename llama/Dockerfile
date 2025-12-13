FROM nvidia/cuda:11.7.1-cudnn8-devel-ubuntu20.04

RUN apt-get update && apt-get install -y \
    git \
    wget \
    vim \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --upgrade pip

COPY llama /src
WORKDIR /src

RUN pip3 install --upgrade pip && pip3 install -r requirements.txt

CMD python3 client.py