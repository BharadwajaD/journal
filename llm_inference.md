# LLM Inference Engine

**Goal**: The goal is to build a naive C++ inference engine that loads the `model.safetensors` of the **Qwen2.5 0.5B** model into memory and performs inference.
**Note**: This is a learning project to understand the internals of inference and is not optimized. Optimization and GPU acceleration are planned for later.

## Learnings

- **Transformer Layer Structure**: Each layer consists of two primary components: Self-Attention and a Multi-Layer Perceptron (MLP).
- **Self-Attention**: Embeddings are updated to encode relative meanings and context based on other tokens. 
  *Example*: In *"Eastern state, Arunachal Pradesh sees sunrise first"*, the word "state" is interpreted as a political entity because it attends to "Arunachal Pradesh".
- **Multi-Layer Perceptron (MLP)**: Embeddings are processed to incorporate universal knowledge or factual information learned during training.
  *Example*: In the same sentence, the general fact that the *"sun rises in the east"* is encoded into the embeddings via the MLP.
- How information gets encoded into embeddings ??
**Answer**: Matrix multiplications !!

### Self-Attention
- Let's see what all different type of matrices (weights) are present in Qwen2.5 0.5B, understand those meanings and their role in getting output.

- Qwen 2.5 0.5B has 24 hidden layers and 14 attention heads and these are list of weights per layer and there corresponding weights dimensions: 

```json
[
  {
    "layerName": "model.layers.0.input_layernorm.weight",
    "layerShape": [
      896
    ]
  },
  {
    "layerName": "model.layers.0.mlp.down_proj.weight",
    "layerShape": [
      896,
      4864
    ]
  },
  {
    "layerName": "model.layers.0.mlp.gate_proj.weight",
    "layerShape": [
      4864,
      896
    ]
  },
  {
    "layerName": "model.layers.0.mlp.up_proj.weight",
    "layerShape": [
      4864,
      896
    ]
  },
  {
    "layerName": "model.layers.0.post_attention_layernorm.weight",
    "layerShape": [
      896
    ]
  },
  {
    "layerName": "model.layers.0.self_attn.k_proj.bias",
    "layerShape": [
      128
    ]
  },
  {
    "layerName": "model.layers.0.self_attn.k_proj.weight",
    "layerShape": [
      128,
      896
    ]
  },
  {
    "layerName": "model.layers.0.self_attn.o_proj.weight",
    "layerShape": [
      896,
      896
    ]
  },
  {
    "layerName": "model.layers.0.self_attn.q_proj.bias",
    "layerShape": [
      896
    ]
  },
  {
    "layerName": "model.layers.0.self_attn.q_proj.weight",
    "layerShape": [
      896,
      896
    ]
  },
  {
    "layerName": "model.layers.0.self_attn.v_proj.bias",
    "layerShape": [
      128
    ]
  },
  {
    "layerName": "model.layers.0.self_attn.v_proj.weight",
    "layerShape": [
      128,
      896
    ]
  }
]
```
- Input for the layer will be list of embeddings outputed by the previous layer. 
- We perform `RmsNorm` on input embeddings and then multiply wtih transpose of input_layernorm.weight matrix to normalize - **TODO**: Need to understand why we do this ??

$$ X_{\text{norm}} = X \cdot W_{\text{norm}}^T \\ X_{\text{norm}} -> [151936, 896] $$


---
1. **Projection to Q, K, V**:
   $$ Q = X \cdot W_Q^T + b_Q $$
   $$ K = X \cdot W_K^T + b_K $$
   $$ V = X \cdot W_V^T + b_V $$
   *(Where $X$ is the input embedding, $W$ are weights, and $b$ are biases)*

2. **Attention Score (per head)**:
   $$ \text{Attention}(Q, K) = \text{softmax}\left(\frac{Q \cdot K^T}{\sqrt{d_k}}\right) $$

3. **Weighted Sum of Values**:
   $$ \text{Output}_{\text{head}} = \text{Attention}(Q, K) \cdot V $$

4. **Final Output Projection**:
   $$ \text{Output} = \text{Concat}(\text{Output}_{\text{heads}}) \cdot W_O^T $$



