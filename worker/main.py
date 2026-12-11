import asyncio
import random
import time
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI()

class BatchPayload(BaseModel):
    items: List[dict]

@app.post("/infer")
async def infer(payload: BatchPayload):
    batch_size = len(payload.items)
    
    # Simulate tensor compute latency: base + proportional to batch size
    # Hardware efficiency: Batching 8 takes less time than 8 x Single
    compute_time = 0.05 + (batch_size * 0.01) 
    
    # Random jitter
    compute_time += random.uniform(0, 0.02)
    
    await asyncio.sleep(compute_time)
    
    results = []
    for item in payload.items:
        results.append({
            "text": f"Generated tokens for: {item['prompt'][:20]}...",
            "tokens_used": item.get("max_tokens", 50),
            "latency_ms": int(compute_time * 1000)
        })
        
    return {"results": results}
