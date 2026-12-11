# AetherServe
Distributed AI/ML Inference Router & Dynamic Batching Engine.

## Architectural Differentiators
1. **Dynamic Micro-Batching:** Groups asynchronous requests into tensor-efficient batches using a 25ms sliding window.
2. **Compute-Aware Routing:** Uses atomic Redis load tracking to route workloads to the least-occupied compute replica.
3. **Prefix Caching:** High-performance Redis layer reducing redundant LLM compute.
4. **Resilient Circuit Breaker:** Automated worker isolation and failover state machine.

## Getting Started
1. `docker-compose up --build`
2. Run benchmarks: `pytest tests/test_inference_cluster.py`
