// C ABI over llama.cpp's own speculative decoding (common/speculative.h): MTP (the model's own
// NextN layers) and DFlash (a separate block-diffusion draft model). The context and the drafter
// are made the way llama-server makes them (`common_speculative_init_result`,
// `common_speculative_init`); the target decode and the verification stay in Rust.
#include "common.h"
#include "llama.h"
#include "speculative.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

struct cluaiz_mtp {
    llama_context      * ctx_dft = nullptr;
    common_speculative * spec    = nullptr;
    common_params        params;
    llama_tokens         draft;
};

static void cluaiz_mtp_error(char * err, size_t err_len, const char * text) {
    if (err != nullptr && err_len > 0) {
        snprintf(err, err_len, "%s", text);
    }
}

// The draft context and llama.cpp's drafter on it. `model_dft` may be an MTP head (NextN layers,
// loaded with `load_mtp` as its own GGUF) or a DFlash-family draft model; when it is null the
// NextN layers come from the target model itself. `n_max`: the most tokens drafted per step
// (llama-server: 3; DFlash clamps it to block_size - 1); `p_min`: the drafter's least probability
// for a guess to be drafted. Returns null with a reason in `err` when the draft has no usable
// layers or a context cannot be made.
extern "C" cluaiz_mtp * cluaiz_mtp_init(
        llama_model   * model_tgt,
        llama_model   * model_dft,
        llama_context * ctx_tgt,
        int32_t         n_max,
        float           p_min,
        char          * err,
        size_t          err_len) {
    llama_model * model = model_dft != nullptr ? model_dft : model_tgt;
    const bool is_dflash = llama_model_dflash_variant(model) != LLAMA_DFLASH_VARIANT_NONE;
    if (is_dflash) {
        if (model_dft == nullptr || llama_model_target_layer_ids_n(model_dft) == 0) {
            cluaiz_mtp_error(err, err_len, "the DFlash draft model has no target layers");
            return nullptr;
        }
    } else if (llama_model_n_layer_nextn(model) <= 0) {
        cluaiz_mtp_error(err, err_len, model_dft != nullptr
                ? "the draft model has no multi-token-prediction layers"
                : "the model has no multi-token-prediction layers");
        return nullptr;
    }
    auto * mtp = new cluaiz_mtp();
    try {
        mtp->params.speculative.types = { is_dflash
                ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH
                : COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        mtp->params.speculative.draft.n_max = n_max;
        // a draft stops at the first guess the drafter gives less than p_min (llama-server
        // --spec-draft-p-min; 0 = always draft n_max)
        mtp->params.speculative.draft.p_min = p_min;

        // common_speculative_init_result + common_base_params_to_speculative: the target's context
        // size, no recurrent snapshots of its own, one sequence
        llama_context_params cparams = llama_context_default_params();
        cparams.ctx_type        = is_dflash ? LLAMA_CONTEXT_TYPE_DEFAULT : LLAMA_CONTEXT_TYPE_MTP;
        cparams.n_ctx           = llama_n_ctx(ctx_tgt);
        cparams.n_batch         = llama_n_batch(ctx_tgt);
        cparams.n_ubatch        = llama_n_ubatch(ctx_tgt);
        cparams.n_seq_max       = 1;
        cparams.n_rs_seq        = 0;
        // MTP reads one drafted token per step; without this the context keeps logits for a whole
        // batch (512 x the vocabulary, 0.5 GB for Qwen3.5's 248k). DFlash decodes a whole noise
        // block and needs its logits, so keep the default for DFlash.
        if (!is_dflash) {
            cparams.n_outputs_max         = 1;
            cparams.n_outputs_max_per_seq = 1;
        }
        cparams.n_threads       = llama_n_threads(ctx_tgt);
        cparams.n_threads_batch = llama_n_threads_batch(ctx_tgt);
        cparams.ctx_other       = ctx_tgt;

        mtp->ctx_dft = llama_init_from_model(model, cparams);
        if (mtp->ctx_dft == nullptr) {
            cluaiz_mtp_error(err, err_len, "llama.cpp could not create the MTP draft context");
            delete mtp;
            return nullptr;
        }

        mtp->params.speculative.draft.ctx_tgt = ctx_tgt;
        mtp->params.speculative.draft.ctx_dft = mtp->ctx_dft;
        mtp->spec = common_speculative_init(mtp->params.speculative, 1);
        if (mtp->spec == nullptr) {
            cluaiz_mtp_error(err, err_len, "llama.cpp could not start the MTP drafter");
            llama_free(mtp->ctx_dft);
            delete mtp;
            return nullptr;
        }
        return mtp;
    } catch (const std::exception & e) {
        cluaiz_mtp_error(err, err_len, e.what());
        if (mtp->spec != nullptr) {
            common_speculative_free(mtp->spec);
        }
        if (mtp->ctx_dft != nullptr) {
            llama_free(mtp->ctx_dft);
        }
        delete mtp;
        return nullptr;
    }
}

extern "C" void cluaiz_mtp_free(cluaiz_mtp * mtp) {
    if (mtp == nullptr) {
        return;
    }
    if (mtp->spec != nullptr) {
        common_speculative_free(mtp->spec);
    }
    if (mtp->ctx_dft != nullptr) {
        llama_free(mtp->ctx_dft);
    }
    delete mtp;
}

// The most tokens one draft can hold (after llama.cpp's own limits for the model)
extern "C" int32_t cluaiz_mtp_n_max(const cluaiz_mtp * mtp) {
    return mtp == nullptr ? 0 : common_speculative_n_max(mtp->spec);
}

// Tells the drafter about tokens the target just decoded (sequence 0): every target decode,
// prompt chunks included, as llama-server does after each `llama_decode`. `output[i]` is the
// batch's logits flag of token i.
extern "C" bool cluaiz_mtp_process(
        cluaiz_mtp        * mtp,
        const llama_token * tokens,
        const llama_pos   * pos,
        const int8_t      * output,
        int32_t             n_tokens) {
    if (mtp == nullptr || n_tokens <= 0) {
        return true;
    }
    try {
        common_batch batch(mtp->ctx_dft);
        for (int32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos[i], 0, output[i] != 0);
        }
        return common_speculative_process(mtp->spec, batch);
    } catch (const std::exception &) {
        return false;
    }
}

// A new generation over `prompt` (the tokens in the target context)
extern "C" void cluaiz_mtp_begin(cluaiz_mtp * mtp, const llama_token * prompt, int32_t n_prompt) {
    if (mtp == nullptr) {
        return;
    }
    llama_tokens tokens(prompt, prompt + (n_prompt > 0 ? n_prompt : 0));
    common_speculative_begin(mtp->spec, 0, tokens);
}

// Drafts up to `n_max` tokens after `id_last`, which goes into the target at `pos0`; `prompt` holds
// the tokens before it. Writes them to `out` (room for `cap`) and returns how many.
extern "C" int32_t cluaiz_mtp_draft(
        cluaiz_mtp        * mtp,
        llama_pos           pos0,
        llama_token         id_last,
        const llama_token * prompt,
        int32_t             n_prompt,
        int32_t             n_max,
        llama_token       * out,
        int32_t             cap) {
    if (mtp == nullptr || n_max <= 0 || cap <= 0) {
        return 0;
    }
    try {
        llama_tokens before(prompt, prompt + (n_prompt > 0 ? n_prompt : 0));
        mtp->draft.clear();
        auto & dp = common_speculative_get_draft_params(mtp->spec, 0);
        dp.drafting = true;
        dp.n_max    = n_max;
        dp.pos0     = pos0;
        dp.id_last  = id_last;
        dp.prompt   = &before;
        dp.result   = &mtp->draft;
        dp.result_q = nullptr;
        common_speculative_draft(mtp->spec);
        const int32_t n = (int32_t) std::min<size_t>(mtp->draft.size(), (size_t) cap);
        for (int32_t i = 0; i < n; i++) {
            out[i] = mtp->draft[i];
        }
        return n;
    } catch (const std::exception &) {
        return 0;
    }
}

// How many tokens of the last draft the target accepted
extern "C" void cluaiz_mtp_accept(cluaiz_mtp * mtp, uint16_t n_accepted) {
    if (mtp != nullptr) {
        common_speculative_accept(mtp->spec, 0, n_accepted);
    }
}

// Removes the draft context's tokens from `p0` on, as the target's are removed
extern "C" void cluaiz_mtp_seq_rm(cluaiz_mtp * mtp, llama_pos p0) {
    if (mtp != nullptr) {
        llama_memory_seq_rm(llama_get_memory(mtp->ctx_dft), 0, p0, -1);
    }
}
