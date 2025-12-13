# GPNAutoDesign

## Развертывание системы

### Если используем LLaMa:

1. В **src/.env** должны быть следующие значения переменных окружения:

**MODEL=llama**

В **llama/.env**:

**LLAMA_CONNECTOR_URL** - URL сервера, на котором запускаете систему. Если все контейнеры (auto-design, llama-connector, llama) на одном сервере, то LLAMA_CONNECTOR_URL=http://0.0.0.0

**CUDA_VISIBLE_DEVICES** - номер видеокарты на сервере, на котором запускается LLaMa. Посмотреть список видеокарт можно в терминале командой nvidia-smi.

2. Запускаем контейнеры:
```console
docker-compose up --build auto-design llama-connector llama
```

### Если используем GigaChat:

1. В **src/.env** должны быть следующие значения переменных окружения:

**MODEL=GigaChat-Max-preview** (можно использовать другие версии GigaChat, но у GigaChat-Max-preview среди всех версий лучше качество).

**GIGACHAT_KEY** - ключ от API GigaChat.

2. Запускаем контейнер (в данном случае только auto-design, так как LLaMa нам не нужна):
```console
docker-compose up --build auto-design
```