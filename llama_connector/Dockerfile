FROM python:3.10

RUN apt-get update

COPY llama_connector /src
WORKDIR /src

RUN pip install --upgrade pip && pip install -r requirements.txt

CMD python server.py