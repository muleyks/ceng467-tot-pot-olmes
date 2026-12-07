# CENG467 HW1 - Student: Refia Müleyke Kılıç
"""Compatibility shim: lm_eval==0.4.3 calls `LLM.generate(prompt_token_ids=...)`, a keyword that
vLLM 0.11 no longer accepts. We re-implement `_model_generate` for generation calls by wrapping
token ids into TokensPrompt dicts (accepted by every recent vLLM). Loglikelihood path unchanged."""
import logging

logger = logging.getLogger(__name__)
_PATCHED = False


def apply():
    global _PATCHED
    if _PATCHED:
        return
    try:
        from oe_eval.models.eleuther_vllm_causallms import VLLM_Verbose
    except Exception as e:  # vllm / lm_eval not installed (e.g. CPU-only tests)
        logger.debug(f"vllm_compat not applied: {e}")
        return
    orig = VLLM_Verbose._model_generate

    def _model_generate(self, requests=None, generate=False, max_tokens=None, stop=None, **kwargs):
        from vllm import SamplingParams

        if not generate:
            sampling_params = SamplingParams(temperature=0, prompt_logprobs=1, max_tokens=1, detokenize=False)
        else:
            kwargs = self.modify_gen_kwargs(kwargs)
            sampling_params = SamplingParams(max_tokens=max_tokens, stop=stop, **kwargs)
        prompts = [{"prompt_token_ids": list(r)} for r in requests]
        lora = getattr(self, "lora_request", None)
        try:
            if lora is not None:
                return self.model.generate(prompts, sampling_params=sampling_params,
                                           use_tqdm=self.batch_size == "auto", lora_request=lora)
            return self.model.generate(prompts, sampling_params=sampling_params, use_tqdm=self.batch_size == "auto")
        except TypeError:
            return orig(self, requests=requests, generate=generate, max_tokens=max_tokens, stop=stop, **kwargs)

    VLLM_Verbose._model_generate = _model_generate

    orig_init = VLLM_Verbose.__init__

    def __init__(self, *args, **kwargs):
        # vLLM 0.11 requires a bool here; OLMES passes None by default
        if kwargs.get("trust_remote_code") is None:
            kwargs["trust_remote_code"] = False
        orig_init(self, *args, **kwargs)

    VLLM_Verbose.__init__ = __init__
    _PATCHED = True
    logger.info("CENG467: applied vLLM>=0.10 generate() compatibility patch")
