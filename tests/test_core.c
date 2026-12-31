#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include "subframe_core.h"

typedef const SfCoreVtableV1 *(*export_fn)(void);

static SfCore *core = NULL;
static const SfCoreVtableV1 *vt = NULL;

static void die(const char *msg) {
    fprintf(stderr, "FAIL: %s\n", msg);
    if (core && vt) fprintf(stderr, "last_error: %s\n", vt->core_last_error(core));
    exit(1);
}

static uint32_t prefill(uint32_t slot, uint32_t pos, const uint32_t *toks, uint32_t n) {
    uint32_t out = 0;
    SfStepInput in = {0};
    in.struct_size = sizeof(in);
    in.abi_version = SF_ABI_VERSION;
    in.mode = SF_STEP_PREFILL;
    in.flags = SF_STEP_FLAG_DETERMINISTIC;
    in.num_slots = 1;
    in.total_tokens = n;
    in.slot_ids = &slot;
    in.pos_offsets = &pos;
    in.row_counts = &n;
    in.token_ids = toks;
    SfStepOutput out_s = {0};
    out_s.struct_size = sizeof(out_s);
    out_s.abi_version = SF_ABI_VERSION;
    out_s.out_tokens_cap = 1;
    out_s.out_tokens = &out;
    SfStatus st = vt->step(core, &in, &out_s, NULL);
    if (st != SF_OK) die("prefill step");
    return out;
}

static uint32_t decode(uint32_t slot, uint32_t pos, uint32_t tok) {
    uint32_t out = 0;
    SfStepInput in = {0};
    in.struct_size = sizeof(in);
    in.abi_version = SF_ABI_VERSION;
    in.mode = SF_STEP_DECODE;
    in.flags = SF_STEP_FLAG_DETERMINISTIC;
    in.num_slots = 1;
    in.total_tokens = 1;
    in.slot_ids = &slot;
    in.pos_offsets = &pos;
    uint32_t rc = 1;
    in.row_counts = &rc;
    in.token_ids = &tok;
    SfStepOutput out_s = {0};
    out_s.struct_size = sizeof(out_s);
    out_s.abi_version = SF_ABI_VERSION;
    out_s.out_tokens_cap = 1;
    out_s.out_tokens = &out;
    SfStatus st = vt->step(core, &in, &out_s, NULL);
    if (st != SF_OK) die("decode step");
    return out;
}

static void verify(uint32_t slot, uint32_t pos, const uint32_t *toks, uint32_t n, uint32_t *out) {
    SfStepInput in = {0};
    in.struct_size = sizeof(in);
    in.abi_version = SF_ABI_VERSION;
    in.mode = SF_STEP_VERIFY_REPLAY;
    in.flags = SF_STEP_FLAG_DETERMINISTIC;
    in.num_slots = 1;
    in.total_tokens = n;
    in.slot_ids = &slot;
    in.pos_offsets = &pos;
    in.row_counts = &n;
    in.token_ids = toks;
    SfStepOutput out_s = {0};
    out_s.struct_size = sizeof(out_s);
    out_s.abi_version = SF_ABI_VERSION;
    out_s.out_tokens_cap = n;
    out_s.out_tokens = out;
    SfStatus st = vt->step(core, &in, &out_s, NULL);
    if (st != SF_OK) die("verify step");
}

int main(int argc, char **argv) {
    const char *lib = argc > 1 ? argv[1] : "./libnemochonk_nano_subframe.so";
    const char *model = argc > 2 ? argv[2] : "../models/NemoChonk-Nano-95B-A7B-Preview";
    void *h = dlopen(lib, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    export_fn exp = (export_fn)dlsym(h, "sf_core_export_v1");
    if (!exp) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    vt = exp();
    SfIsaCaps isa = {0}; isa.struct_size = sizeof(isa); isa.abi_version = SF_ABI_VERSION;
    SfDeviceCaps dev = {0}; dev.struct_size = sizeof(dev); dev.abi_version = SF_ABI_VERSION;
    if (vt->probe_caps(0, &isa, &dev) != SF_OK) die("probe_caps");
    SfCoreCreateParams cp = {0};
    cp.struct_size = sizeof(cp);
    cp.abi_version = SF_ABI_VERSION;
    cp.device_index = 0;
    cp.max_batch_slots = 4;
    cp.max_seq_len = 256;
    if (vt->core_create(&cp, &core) != SF_OK) die("core_create");
    SfWeightLoadParams wp = {0};
    wp.struct_size = sizeof(wp);
    wp.abi_version = SF_ABI_VERSION;
    wp.model_dir = model;
    if (vt->core_load_weights(core, &wp) != SF_OK) die("core_load_weights");
    uint32_t slot = 0;
    if (vt->slot_alloc(core, &slot) != SF_OK) die("slot_alloc");
    uint32_t prompt[4] = {1, 2, 3, 4};
    for (int run = 0; run < 10; ++run) {
        if (vt->slot_reset(core, slot) != SF_OK) die("slot_reset");
        uint32_t a = prefill(slot, 0, prompt, 4);
        uint32_t b = decode(slot, 4, a);
        uint32_t c = decode(slot, 5, b);
        printf("run %d: prefill=%u decode1=%u decode2=%u\n", run, a, b, c);
    }
    // verify replay + commit parity
    if (vt->slot_reset(core, slot) != SF_OK) die("slot_reset");
    uint32_t pf = prefill(slot, 0, prompt, 4);
    uint32_t ref1 = decode(slot, 4, pf);
    uint32_t ref2 = decode(slot, 5, ref1);
    printf("ref: pf=%u ref1=%u ref2=%u\n", pf, ref1, ref2);
    if (vt->slot_reset(core, slot) != SF_OK) die("slot_reset");
    uint32_t pf2 = prefill(slot, 0, prompt, 4);
    uint32_t vtoks[2] = {pf2, (pf2 + 1) % 262144};
    uint32_t vout[2] = {0, 0};
    verify(slot, 4, vtoks, 2, vout);
    printf("verify: pf2=%u vout0=%u vout1=%u\n", pf2, vout[0], vout[1]);
    uint32_t acc = 1;
    if (vt->slot_commit_batch(core, &slot, &acc, 1) != SF_OK) die("commit");
    uint32_t d1 = decode(slot, 5, vout[0]);
    printf("post-commit decode: %u (expected %u)\n", d1, ref2);
    vt->slot_free(core, slot);
    vt->core_destroy(core);
    return 0;
}
