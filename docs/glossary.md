# Glossary

**Autograd:** Automatic differentiation of a computational graph to calculate derivatives.

**Backpropagation:** Application of the chain rule from outputs toward inputs and parameters to compute gradients.

**Causal mask:** A constraint that prevents a sequence position from attending to future positions.

**Decoder-only language model:** A language model that predicts the next token using causal attention over preceding context.

**Hidden state:** A vector or tensor carrying the current representation of information through a recurrent computation.

**Logits:** Unnormalized scores over the vocabulary produced before a probability transformation such as softmax.

**Next-token prediction:** Training objective in which the model predicts token t+1 from tokens up to t.

**Recurrent depth (K):** Number of repeated applications of a recurrent transformation for one model input.

**Shared weights:** Parameters reused across multiple recurrent iterations rather than independently learned at each depth.

**Tensor shape:** The dimensions of a tensor, conventionally written here using B, T, C, H, D_head, K, and V.

**Throughput:** Amount of work completed per unit time, such as tokens per second.

**Validation loss:** Loss measured on held-out data not used to update model parameters.
