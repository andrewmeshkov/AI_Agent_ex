FROM registry.red-soft.ru/ubi8/ubi

RUN dnf -y update && dnf -y install \
    git \
    wget \
    vim \
    python3 \
    python3-pip \
    && dnf clean all

RUN pip3 install --upgrade pip && pip3 install uv

COPY gemma /src
WORKDIR /src

RUN uv sync

CMD uv run python server.py