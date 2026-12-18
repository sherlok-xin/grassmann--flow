# What the intervention can and cannot establish

Gold-prefix summarization, not on-policy reasoning. Our reference marker is one
particular output ID. The decoder also accepts the native end-of-text ID; we
make no impossibility claim about that second ID. Header tokens are fixed.
The tied rows, their hashes and their multiplicities are measurements on the
pinned model assets, not statements inferred from a model name.

- [Qwen issue 1064](https://github.com/QwenLM/Qwen3/issues/1064): a 2024 user
  report about Qwen2.5 base LoRA and a non-native end ID precedes our study.
  It is evidence of an earlier report, not peer-reviewed validation or proof
  about our two checkpoints.
- [Yang et al.](https://arxiv.org/abs/2609.20511) study divergent stop actions
  and length in on-policy KD, including merging equivalent termination symbols.
  Here we test a constraint on a teacher output row before distillation;
  exchanging stop logits is not pooling or a native-marker retraining control.
- [He et al.](https://arxiv.org/abs/2611.19925) use explicit stop/continue
  supervision and repetition penalties in on-policy self-distillation.
  Our binary offset is trained on gold prefixes before student updates. It
  does not define a new student objective or penalize repetition.
- [PEFT trainable tokens](https://huggingface.co/docs/peft/en/package_reference/trainable_tokens)
  supports selective token adaptation. Our output-only change does not update
  an input embedding. Neither sparse correction nor binary factorization is
  claimed as new.
- [Base model metadata](https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/ea980cb0a6c2ae4b936e82123acc929f1cec04c1/config.json)
  and the local loaded modules must agree. See ../head_audit.json and
  ../scripts/channel.py for the independent full-vocabulary check.

The contribution to evaluate is how a single constrained output changes
teacher ranking, generated stopping and paired downstream student comparisons,
while the relative logits among other outputs are fixed. This is not a
general failure of LoRA, Qwen, or knowledge distillation.

Metadata: arXiv v1 records and DataCite DOI content negotiation
(application/x-bibtex) checked on 18 December 2026. No reproducibility claim
for the two on-policy methods.
