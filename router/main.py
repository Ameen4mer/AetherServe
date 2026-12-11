import asyncio
import hashlib
import json
import time
import uuid
import logging
from typing import List, Dict, Optional
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import redis.asyncio as redis
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("aether-router")

app = FastAPI(title="AetherServe Router")
r = redis.from_url("redis://redis:6379", decode_responses=True)

# Configuration
MAX_BATCH_SIZE = 8
MAX_WAIT_MS = 25  # ms
WORKERS = ["http://worker-1:8000", "http://worker-2:8000", "http://worker-3:8000"]
CACHE_TTL = 3600

class InferenceRequest(BaseModel):
    prompt: str
    max_tokens: int = 50

class WorkerState:
    def __init__(self, url: str):
        self.url = url
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
        self.failures = 0
        self.last_failure_time = 0

worker_registry = {url: WorkerState(url) for url in WORKERS}
request_queue = asyncio.Queue()
pending_responses = {}

async def get_least_loaded_worker() -> str:
    """Atomic load-aware routing using Redis counters."""
    loads = {}
    for url in WORKERS:
        # Check circuit breaker
        ws = worker_registry[url]
        if ws.state == "OPEN":
            if time.time() - ws.last_failure_time > 5:
                ws.state = "HALF_OPEN"
                logger.info(f"Worker {url} transitioned to HALF_OPEN")
            else:
                continue
        
        load = await r.get(f"load:{url}")
        loads[url] = int(load) if load else 0
    
    if not loads:
        raise HTTPException(status_code=503, detail="All workers isolated by circuit breaker")
    
    return min(loads, key=loads.get)

async def batch_scheduler_loop():
    """Dynamic micro-batching logic."""
    while True:
        batch = []
        start_time = time.time()
        
        # Aggregate requests
        while len(batch) < MAX_BATCH_SIZE:
            timeout = (MAX_WAIT_MS / 1000.0) - (time.time() - start_time)
            if timeout <= 0 and len(batch) > 0:
                break
            
            try:
                req_id, payload = await asyncio.wait_for(request_queue.get(), timeout=max(0, timeout))
                batch.append((req_id, payload))
            except asyncio.TimeoutError:
                break
        
        if batch:
            asyncio.create_task(dispatch_batch(batch))

async def dispatch_batch(batch):
    req_ids = [b[0] for b in batch]
    payloads = [b[1] for b in batch]
    
    try:
        worker_url = await get_least_loaded_worker()
        # Increment atomic load counter
        await r.incrby(f"load:{worker_url}", len(batch))
        
        async with httpx.AsyncClient() as client:
            resp = await client.post(f"{worker_url}/infer", json={"items": payloads}, timeout=10.0)
            
            if resp.status_code == 200:
                results = resp.json()["results"]
                # Record cache
                for i, res in enumerate(results):
                    cache_key = hashlib.md5(payloads[i]["prompt"].encode()).hexdigest()
                    await r.setex(f"cache:{cache_key}", CACHE_TTL, json.dumps(res))
                    
                for req_id, res in zip(req_ids, results):
                    if req_id in pending_responses:
                        pending_responses[req_id].set_result(res)
                
                # Reset breaker on success
                ws = worker_registry[worker_url]
                if ws.state == "HALF_OPEN":
                    ws.state = "CLOSED"
                    ws.failures = 0
            else:
                raise Exception("Worker error")
                
    except Exception as e:
        logger.error(f"Batch dispatch failed: {e}")
        # Trigger circuit breaker
        if 'worker_url' in locals():
            ws = worker_registry[worker_url]
            ws.failures += 1
            if ws.failures >= 3:
                ws.state = "OPEN"
                ws.last_failure_time = time.time()
        
        for req_id in req_ids:
            if req_id in pending_responses:
                pending_responses[req_id].set_exception(HTTPException(status_code=502, detail="Inference cluster error"))
    finally:
        if 'worker_url' in locals():
            await r.decrby(f"load:{worker_url}", len(batch))

@app.on_event("startup")
async def startup():
    asyncio.create_task(batch_scheduler_loop())
    for url in WORKERS:
        await r.set(f"load:{url}", 0)

@app.post("/v1/chat/completions")
async def handle_request(req: InferenceRequest):
    # 1. Prefix Cache Check
    cache_key = hashlib.md5(req.prompt.encode()).hexdigest()
    cached = await r.get(f"cache:{cache_key}")
    if cached:
        return {"result": json.loads(cached), "cached": True}

    # 2. Queue for Batching
    req_id = str(uuid.uuid4())
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    pending_responses[req_id] = future
    
    await request_queue.put((req_id, req.dict()))
    
    try:
        result = await asyncio.wait_for(future, timeout=15.0)
        return {"result": result, "cached": False}
    finally:
        del pending_responses[req_id]
