import ctypes, json, os, sys, time

SF_ABI_VERSION = (1 << 16) | 0
SF_OK = 0
SF_STEP_PREFILL = 0
SF_STEP_DECODE = 1
SF_STEP_FLAG_DETERMINISTIC = 1
SF_STEP_FLAG_USE_MTP = 2
MAX_DRAFT_WIDTH = 3
MAX_EMIT = MAX_DRAFT_WIDTH + 1

class SfIsaCaps(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("backend_kind", ctypes.c_uint32), ("arch_id", ctypes.c_uint32),
                ("arch_variant", ctypes.c_uint32), ("wave_size", ctypes.c_uint32),
                ("feature_flags", ctypes.c_uint64)]
class SfDeviceCaps(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("device_index", ctypes.c_uint32), ("sm_or_cu_count", ctypes.c_uint32),
                ("os_major", ctypes.c_uint32), ("os_minor", ctypes.c_uint32),
                ("vram_bytes", ctypes.c_uint64), ("uma_carveout_bytes", ctypes.c_uint64),
                ("l2_bytes", ctypes.c_uint64), ("mem_bw_gbps_x10", ctypes.c_uint64),
                ("runtime_flags", ctypes.c_uint64), ("device_name", ctypes.c_char * 64)]
class SfCoreCreateParams(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("device_index", ctypes.c_uint32), ("max_batch_slots", ctypes.c_uint32),
                ("max_seq_len", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("topology", ctypes.c_void_p), ("core_options_json", ctypes.c_char_p)]
class SfWeightLoadParams(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("flags", ctypes.c_uint32), ("_pad0", ctypes.c_uint32),
                ("model_dir", ctypes.c_char_p), ("aux_dir", ctypes.c_char_p), ("spill_dir", ctypes.c_char_p)]
class SfStepInput(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("mode", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("num_slots", ctypes.c_uint32), ("total_tokens", ctypes.c_uint32),
                ("top_k", ctypes.c_uint32), ("_pad0", ctypes.c_uint32),
                ("slot_ids", ctypes.POINTER(ctypes.c_uint32)), ("pos_offsets", ctypes.POINTER(ctypes.c_uint32)),
                ("row_counts", ctypes.POINTER(ctypes.c_uint32)), ("token_ids", ctypes.POINTER(ctypes.c_uint32)),
                ("vision_span_counts", ctypes.POINTER(ctypes.c_uint32)), ("vision_spans", ctypes.POINTER(ctypes.c_void_p))]
class SfStepOutput(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("out_tokens_cap", ctypes.c_uint32), ("out_topk_rows_cap", ctypes.c_uint32),
                ("out_tokens", ctypes.POINTER(ctypes.c_uint32)), ("out_accepted_counts", ctypes.POINTER(ctypes.c_uint32)),
                ("out_top_ids", ctypes.POINTER(ctypes.c_uint32)), ("out_top_logits", ctypes.POINTER(ctypes.c_float)),
                ("out_row_lse", ctypes.POINTER(ctypes.c_float))]

PROBE_CAPS = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint32, ctypes.POINTER(SfIsaCaps), ctypes.POINTER(SfDeviceCaps))
CORE_CREATE = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(SfCoreCreateParams), ctypes.POINTER(ctypes.c_void_p))
CORE_LOAD = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(SfWeightLoadParams))
CORE_DESTROY = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
CORE_LAST_ERR = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p)
SLOT_ALLOC = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
SLOT_FREE = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32)
SLOT_RESET = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32)
STEP = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(SfStepInput), ctypes.POINTER(SfStepOutput), ctypes.c_void_p)

class SfCoreVtableV1(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("abi_version", ctypes.c_uint32),
                ("probe_caps", PROBE_CAPS), ("core_create", CORE_CREATE), ("core_load_weights", CORE_LOAD),
                ("core_describe", ctypes.c_void_p), ("core_capabilities_json", ctypes.c_void_p),
                ("core_destroy", CORE_DESTROY), ("core_last_error", CORE_LAST_ERR),
                ("slot_alloc", SLOT_ALLOC), ("slot_free", SLOT_FREE), ("slot_reset", SLOT_RESET),
                ("slot_clone_cow", ctypes.c_void_p), ("slot_snapshot", ctypes.c_void_p),
                ("slot_commit_batch", ctypes.c_void_p), ("slot_rollback", ctypes.c_void_p),
                ("slot_spill", ctypes.c_void_p), ("slot_restore", ctypes.c_void_p),
                ("slot_stats", ctypes.c_void_p), ("step", STEP),
                ("draft_load", ctypes.c_void_p), ("draft_destroy", ctypes.c_void_p),
                ("draft_reset_slot", ctypes.c_void_p), ("draft_clone_slot", ctypes.c_void_p),
                ("draft_absorb", ctypes.c_void_p), ("draft_propose", ctypes.c_void_p),
                ("draft_spill", ctypes.c_void_p), ("draft_restore", ctypes.c_void_p),
                ("vision_encode", ctypes.c_void_p), ("vision_span_free", ctypes.c_void_p)]

def main():
    lib_path = sys.argv[1]
    model_dir = sys.argv[2]
    parity_dir = sys.argv[3]
    prompts = json.load(open(os.path.join(parity_dir, "parity-prompts.json")))["prompts"]
    refs = {r["id"]: r for r in json.load(open(os.path.join(parity_dir, "parity-ref-outputs.json")))["results"]}
    lib = ctypes.CDLL(lib_path)
    lib.sf_core_export_v1.restype = ctypes.POINTER(SfCoreVtableV1)
    vt = lib.sf_core_export_v1().contents
    isa = SfIsaCaps(); isa.struct_size = ctypes.sizeof(isa); isa.abi_version = SF_ABI_VERSION
    dev = SfDeviceCaps(); dev.struct_size = ctypes.sizeof(dev); dev.abi_version = SF_ABI_VERSION
    st = vt.probe_caps(0, ctypes.byref(isa), ctypes.byref(dev))
    if st != SF_OK: raise SystemExit(f"probe_caps failed {st}")
    cp = SfCoreCreateParams(); cp.struct_size = ctypes.sizeof(cp); cp.abi_version = SF_ABI_VERSION
    cp.device_index = 0; cp.max_batch_slots = 1; cp.max_seq_len = 1024
    core = ctypes.c_void_p()
    st = vt.core_create(ctypes.byref(cp), ctypes.byref(core))
    if st != SF_OK: raise SystemExit(f"core_create failed {st}")
    wp = SfWeightLoadParams(); wp.struct_size = ctypes.sizeof(wp); wp.abi_version = SF_ABI_VERSION
    wp.model_dir = model_dir.encode()
    t0 = time.time()
    st = vt.core_load_weights(core, ctypes.byref(wp))
    if st != SF_OK:
        err = vt.core_last_error(core)
        raise SystemExit(f"core_load_weights failed {st}: {err}")
    print(f"loaded weights in {time.time()-t0:.2f}s")
    slot = ctypes.c_uint32(0)
    st = vt.slot_alloc(core, ctypes.byref(slot))
    if st != SF_OK: raise SystemExit(f"slot_alloc failed {st}")
    all_ok = True
    matched = 0
    for p in prompts:
        pid = p["id"]
        prompt_ids = p["prompt_ids"]
        max_tokens = p["max_tokens"]
        vt.slot_reset(core, slot.value)
        n = len(prompt_ids)
        arr = (ctypes.c_uint32 * n)(*prompt_ids)
        slot_ids = (ctypes.c_uint32 * 1)(slot.value)
        pos = (ctypes.c_uint32 * 1)(0)
        rc = (ctypes.c_uint32 * 1)(n)
        out_tok = ctypes.c_uint32(0)
        inp = SfStepInput(); inp.struct_size = ctypes.sizeof(inp); inp.abi_version = SF_ABI_VERSION
        inp.mode = SF_STEP_PREFILL; inp.flags = SF_STEP_FLAG_DETERMINISTIC
        inp.num_slots = 1; inp.total_tokens = n; inp.top_k = 0
        inp.slot_ids = slot_ids; inp.pos_offsets = pos; inp.row_counts = rc; inp.token_ids = arr
        out = SfStepOutput(); out.struct_size = ctypes.sizeof(out); out.abi_version = SF_ABI_VERSION
        out.out_tokens_cap = 1; out.out_tokens = ctypes.pointer(out_tok)
        st = vt.step(core, ctypes.byref(inp), ctypes.byref(out), None)
        if st != SF_OK: raise SystemExit(f"{pid} prefill failed {st}: {vt.core_last_error(core)}")
        gen = [int(out_tok.value)]
        cur_pos = n
        steps = 0
        emitted_total = 0
        while gen[-1] != 2 and len(gen) < max_tokens:
            tok = (ctypes.c_uint32 * 1)(gen[-1])
            pos = (ctypes.c_uint32 * 1)(cur_pos)
            rc = (ctypes.c_uint32 * 1)(1)
            mtp_tokens = (ctypes.c_uint32 * MAX_EMIT)()
            acc = ctypes.c_uint32(0)
            inp.mode = SF_STEP_DECODE
            inp.flags = SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_USE_MTP
            inp.num_slots = 1; inp.total_tokens = 1; inp.top_k = 0
            inp.slot_ids = slot_ids; inp.pos_offsets = pos; inp.row_counts = rc; inp.token_ids = tok
            out.out_tokens_cap = MAX_EMIT
            out.out_tokens = mtp_tokens
            out.out_accepted_counts = ctypes.pointer(acc)
            st = vt.step(core, ctypes.byref(inp), ctypes.byref(out), None)
            if st != SF_OK: raise SystemExit(f"{pid} mtp decode failed {st}: {vt.core_last_error(core)}")
            emitted = int(acc.value)
            if emitted == 0 or emitted > MAX_EMIT:
                raise SystemExit(f"{pid} invalid MTP emitted count {emitted}")
            steps += 1
            emitted_total += emitted
            cur_pos += emitted
            for j in range(emitted):
                gen.append(int(mtp_tokens[j]))
                if gen[-1] == 2 or len(gen) >= max_tokens:
                    break
            if gen[-1] == 2 or len(gen) >= max_tokens:
                break
        ref = refs[pid]["engine_socket"]["generated_token_ids"]
        ok = (gen == ref)
        if ok: matched += 1
        else: all_ok = False
        print(f"{pid}: match={ok} steps={steps} emitted={emitted_total} got_len={len(gen)} ref_len={len(ref)} got={gen[:12]} ref={ref[:12]}")
    vt.slot_free(core, slot.value)
    vt.core_destroy(core)
    print(f"ALL_MTP_PARITY_OK {all_ok} ({matched}/{len(prompts)})")
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
