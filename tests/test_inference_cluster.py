import pytest
import httpx
import asyncio

@pytest.mark.asyncio
async def test_concurrent_batching():
    url = "http://localhost:8080/v1/chat/completions"
    prompts = [f"Prompt number {i}" for i in range(16)]
    
    async with httpx.AsyncClient() as client:
        tasks = [client.post(url, json={"prompt": p}, timeout=20.0) for p in prompts]
        responses = await asyncio.gather(*tasks)
        
    for resp in responses:
        assert resp.status_code == 200
        assert "result" in resp.json()

@pytest.mark.asyncio
async def test_cache_hit():
    url = "http://localhost:8080/v1/chat/completions"
    payload = {"prompt": "Static cache test"}
    
    async with httpx.AsyncClient() as client:
        # First call (miss)
        resp1 = await client.post(url, json=payload)
        assert resp1.json()["cached"] is False
        
        # Second call (hit)
        resp2 = await client.post(url, json=payload)
        assert resp2.json()["cached"] is True
