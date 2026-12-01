# Primary-source citation audit

Checked 1 December 2026. Twelve cited entries, no unresolved bibliography keys. ACL metadata was retrieved from its official BibTeX endpoints; arXiv metadata from its BibTeX endpoints. Raw metadata is preserved separately from the formatted bibliography. Titles/authors/year/identifier were checked before use; no secondary blog is used as scientific authority.

| Key | Primary source | Scope supported |
|---|---|---|
| hinton | https://arxiv.org/abs/1503.02531 | Soft-target distillation background. |
| atkd | https://aclanthology.org/2024.acl-long.587/ | Autoregressive KD and token-dependent target/non-target treatment; paper and official metadata inspected. |
| todi | https://aclanthology.org/2025.emnlp-main.409/ | Token-wise divergence weighting; paper and official metadata inspected. |
| aekt | https://arxiv.org/abs/2409.01679 | Adaptive teacher/student confidence and logit transformation; method text checked. Related work only. |
| nkd | https://arxiv.org/abs/2303.13005 | Normalized non-target loss and customized student soft labels. Related work only. |
| qwen | https://arxiv.org/abs/2505.09388 | Qwen3 model family; exact artifacts are pinned by repository provenance, not inferred from the report. |
| adamw | https://arxiv.org/abs/1711.05101 | Decoupled weight decay. |
| lora | https://arxiv.org/abs/2106.09685 | Low-rank adaptation. |
| rouge | https://aclanthology.org/W04-1013/ | ROUGE evaluation family; implementation settings additionally checked in project evaluator. |
| wikitext | https://arxiv.org/abs/1609.07843 | WikiText dataset context for separate exploratory boundary. |
| tinystories | https://arxiv.org/abs/2305.07759 | TinyStories dataset context for separate exploratory boundary. |
| smoltalk | https://huggingface.co/datasets/HuggingFaceTB/smoltalk2/blob/fc6cc2103c066455aade5d7fbb346039ae36ca5e/README.md | Official pinned dataset card; confirms summarize/no-think subset and synthetic-data context. |

The implementation-specific ATKD/ToDi claims are checked against the project's frozen code and METHOD_AND_PRIOR_ART.md; neither citation is treated as proof that the local implementation reproduces a published benchmark. Author-code pointers recorded there are pinned commits 71802dc4ca7b6d911af6922df65dfe586db81b00 (ATKD) and 1d1dd9efbdbeeae281130b184f29fde2aaf79cff (ToDi).

Bibliography edits preserve factual metadata while removing optional editors/address for compact formatting; Qwen's long author list is represented by its first three authors plus et al. ArXiv identifiers are printed explicitly. The dataset card is cited as an artifact rather than given an invented paper title/year. During verification, arXiv:2208.10139 was found to be a different cross-entropy reformulation paper, so it is **not** the NKD citation and is excluded from references.bib. The correct NKD record is arXiv:2303.13005 (`metadata/nkd2023.bib`). Initial Hugging Face retrieval timeouts in `citation_retrieval.json` were followed by a successful fetch of the pinned dataset card; the earlier timeout record is retained as retrieval history.
