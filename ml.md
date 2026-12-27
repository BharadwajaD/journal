---
layout: default
title: ML Notes
---

# ML Notes

## Low level 

- kernals
- gpu SMs
- vortex - gpu simx , simulation of risc-v isa gpgpu to compare different versions of kernels

## LLM Ops

- Scaling llm model for production
- VLLM - KV cache, paged attention
- Quantization
- Model Parallelism
- Inference Parallelism
    - TP - Tensor Parallelism
    - EP - Mixture of Experts Parallelism


## Practical

1. [Build a small llm inference engine and load small llm model - kv, quantization](./llm_inference.md)
2. Build different versions of matmul  
