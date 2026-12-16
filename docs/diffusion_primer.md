# What one step means
An autoregressive decoder extends a prefix. An absorbing-mask decoder starts with an array of unknown positions. Each pass proposes token probabilities using the current visible evidence. Only selected positions become permanent. A plausible pair of words can still be inconsistent because both were predicted before either was visible.

With a linear schedule and t remaining updates, the expected transfer count is approximately unresolved / t. dLLM rounds each step and removes zero counts. The last step resolves the remainder when predictions are valid. A generated mask can leave work incomplete. This implementation never calls a provisional prediction a streamed answer. See [the mathematical review](../research/literature_review.md).
