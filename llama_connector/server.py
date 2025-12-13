import asyncio
import io
import json
import logging
import os
import aiohttp_cors
import requests
import socketio
from aiohttp import web

logging.basicConfig(format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)

sio = socketio.AsyncServer(async_mode='aiohttp', cors_allowed_origins='*')
app = web.Application()

cors = aiohttp_cors.setup(app, defaults={
   "*": aiohttp_cors.ResourceOptions(
        allow_credentials=True,
        expose_headers="*",
        allow_headers="*"
    )
  })

sio.attach(app)

async def init_app():
    gemma_sid = {}

    @sio.on('connect')
    def connect(sid, environ):
        logger.info(f"connected: {sid}")
        gemma_sid[sid] = True

    @sio.on('disconnect')
    def disconnect(sid):
        logger.info(f"disconnect: {sid}")

    async def generate(request):
        data = await request.json()
        prompt = data["prompt"]
        max_new_tokens = data["max_new_tokens"]
        logger.info(f"gemma generating: {max_new_tokens}")
        sid = list(gemma_sid.keys())[0]
        response = await sio.call('generate', {'prompt': prompt, "max_new_tokens": max_new_tokens}, to=sid)
        return web.json_response(response)

    app.router.add_post('/generate', generate)
    logger.info("defined functions")
    return app

if __name__ == '__main__':
    web.run_app(init_app(), host='0.0.1.1', port=8052)