# LLM Inference Engine

*I am not fascinated by what LLMs can do, rather by how LLMs do it.*

**Goal**: Build a naive C++ inference engine that loads `model.safetensors` of **Qwen2.5 0.5B** into memory and runs inference.

**Note**: Learning project to understand inference internals; not optimized. Optimization and GPU acceleration are planned for later.

## Learnings

### Transformer Layer

**Definition**: Each layer has two blocks — Self-Attention and a Multi-Layer Perceptron.

- **Self-Attention**: Updates each token's embedding with context from other tokens' embeddings.\
  *Example*: In *"Eastern state, Arunachal Pradesh sees sunrise first"*, "state" is read as a political entity because it attends to "Arunachal Pradesh".
- **MLP**: Adds general knowledge (facts) learned during training.\
  *Example*: In the same sentence, the fact that the *"sun rises in the east"* is added via the MLP.

Qwen2.5 0.5B has 24 layers, and each layer has 14 query heads, 2 key/value heads. Below is the list of weight matrices along with there shape (dimensions)  present in each layer:

| Weight | Shape |
|---|---|
| `input_layernorm.weight` | [896] |
| `self_attn.q_proj.weight` | [896, 896] |
| `self_attn.q_proj.bias` | [896] |
| `self_attn.k_proj.weight` | [128, 896] |
| `self_attn.k_proj.bias` | [128] |
| `self_attn.v_proj.weight` | [128, 896] |
| `self_attn.v_proj.bias` | [128] |
| `self_attn.o_proj.weight` | [896, 896] |
| `post_attention_layernorm.weight` | [896] |
| `mlp.gate_proj.weight` | [4864, 896] |
| `mlp.up_proj.weight` | [4864, 896] |
| `mlp.down_proj.weight` | [896, 4864] |

**Input**: $X$ — embeddings outputed by the previous layer.\
**Output**: $X$ — embeddings updated with self attention and learned knowledge facts.\

`Input -> RMSNorm -> Building Query, Key and Value matrices -> RoPE -> Attention -> MultiLayer Perceptron`

#### 1. RMSNorm

- Normalization brings all features to the same scale. 
- RMSNorm divides each token's embedding by its root mean square, then scales each feature by a learned weight `input_layernorm_weight`.

Per token (row $i$), as in `rmsNorm`:

```
$$\text{inv_rms}_i = \frac{1}{\sqrt{\frac{1}{896}\sum_{j=1}^{896} X_{ij}^2 + \epsilon}}, \qquad \hat{X}_{ij} = X_{ij} \cdot \text{inv_rms}_i \cdot \text{input_layernorm_weight}_j$$
```

- Lineage: BatchNorm → LayerNorm → RMSNorm (LayerNorm without mean-centering).
- Ref: https://sebastianraschka.com/faq/docs/rmsnorm-vs-layernorm.html

#### 2. Query, Key, Value

```
$$Q = \hat{X} W_Q^T + b_Q \in \mathbb{R}^{n_t \times 896}$$ \
$$K = \hat{X} W_K^T + b_K \in \mathbb{R}^{n_t \times 128}$$ \
$$V = \hat{X} W_V^T + b_V \in \mathbb{R}^{n_t \times 128}$$ \

The bias ($1 \times n$) is added to every row.
```

- **Attention**: For a given query, how close each token's key is to that token; closer keys contribute more of their values.\
- *Example*: In *"a big red puppy"*, if the query from "puppy" asks about color, the key of "red" should be closer than the keys of "big" and "a".\
- $W_Q$ and $W_K$ learn to encode this.

```
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right) V$$ \
$$\qquad M_{xy} = \begin{cases} 0 & y \le x \\ -\infty & y > x \end{cases}$$
$M$ is the causal mask: token $x$ attends only to itself and previous tokens; attention of further tokens for this token should be $-\infty$ ; puppy doesn't attend to red.
```

- **Multi-Head Attention**: Multiple heads, each with its own query/key/value, capture different relations in parallel.\
*Example*: Color is one head; size is another, where the key of "big" is closer than "red" or "a".\

- Heads are column slices of one matrix: $$Q = [Q_0, Q_1, \dots, Q_{13}]$$, $$Q_i = Q[:, \ i d_k : (i+1) d_k] \in \mathbb{R}^{n_t \times 64}$$.

- **Grouped Query Attention**: Instead of having each Key and Value for each query head, query heads share a smaller set of key/value heads.
- *Example*: $Q = [Q_0, Q_1, Q_2, Q_3]$, $K = [K_0, K_1]$ → $Q_0, Q_1$ use $K_0$; $Q_2, Q_3$ use $K_1$.
- Qwen2.5 0.5B: 14 query heads, 2 KV heads → 7 query heads per KV head. Query head $i$ uses KV head (`k_idx`):

#### 3. RoPE

- **Rotary Position Embeddings** encode position of embedding by rotating query and key vectors inside self-attention. 
- Instead of adding position as an offset, RoPE rotates each vector by a position-dependent angle and since both the query and key are rotated by the same amount, their dot product ends up reflecting the *relative* distance between tokens and the model learns to attend based on how far apart tokens are, not where they absolutely sit.
- Each head vector is split into pairs, and every pair is rotated in its own 2-D plane by an angle that grows with position. Qwen2.5 0.5B uses `head_dim = 64` and `ROPE_THETA = 1,000,000`.

#### 4. Attention

**Definition**: For a given query, attention measures how close each token's key is to it; closer keys contribute more of their values.

Treat the full $Q, K, V$ as column blocks of heads:

$$Q = [Q_0, Q_1, \dots, Q_{13}], \quad Q_h = Q[:,\; h\,d_k : (h+1)\,d_k]$$

For each query head $Q_h$ (paired to its KV head $K_h, V_h$ via grouped-query attention):

$$\text{Attention}(Q_h, K_h, V_h) =
\text{softmax}\left(\frac{Q_h K_h^T}{\sqrt{d_k}} + M\right) V_h$$

$M$ is the causal mask — token $x$ attends only to itself and earlier tokens, so future keys get $-\infty$ (softmax turns them to zero). Scores are scaled by $\sqrt{d_k} = 8$.

The head outputs are concatenated back into one matrix, projected through $W_O$, and added to the input as a residual connection.


#### 5. MLP - Multi Layer Perceptron

**Definition**: After self-attention mixes information across tokens, the MLP adds general knowledge ( facts ) to each token independently — no token-to-token mixing here.

Qwen2.5 0.5B uses a gated MLP: the normalized embedding is projected in parallel to a gate and an up vector, the gate is passed through SiLU, the two are multiplied element-wise, then projected back down:

$$G = \hat{X} W_{\text{gate}}^T, \qquad U = \hat{X} W_{\text{up}}^T$$

$$\text{MLP}(X) = \big(\text{SiLU}(G) \odot U\big) W_{\text{down}}^T$$

**SiLU** (Sigmoid Linear Unit) is a smooth activation: $\text{SiLU}(x) = x \cdot \sigma(x)$, where $\sigma$ is the sigmoid. Unlike ReLU it is differentiable everywhere and never fully kills negative inputs, which helps gradients flow during training. In the gated MLP it controls how much of the "up" projection passes through — acting like a soft, learnable gate.

The result is added back to the input as a residual connection. The intermediate dimension (4864) is wider than the hidden dimension (896), giving the network room to store and retrieve factual knowledge — which is why the MLP handles things like *"the sun rises in the east"* while attention handles context like *"state" referring to Arunachal Pradesh*.


### 6. Next Token Generation

After passing through all the transformer layers, the embedding of the last token carries the distilled information of the entire input — the contextual relationships captured by self-attention and the factual knowledge added by the MLPs across every layer. This is why the last token's embedding is used to predict what comes next.

To generate the next token, a final RMSNorm is applied, then the last embedding is compared against every entry in the vocabulary (the embedding matrix is reused as the language-model head). For the last embedding $x \in \mathbb{R}^{896}$ and each vocabulary row $w_v \in \mathbb{R}^{896}$, the logit is

$$\text{logit}_v = x \cdot w_v = \sum_{d=1}^{896} x_d \, w_{v,d}$$

The next token is chosen by argmax:

$$\text{next\_token} = \arg\max_{v \in \text{vocab}} \; \text{logit}_v$$

The chosen token is appended to the input, and the process repeats to generate one token at a time.
