import sqlite3, re, pandas as pd, matplotlib.pyplot as plt
con = sqlite3.connect("qwen-profiles/decode.sqlite")
df = pd.read_sql("""select s.value name, k.end-k.start dur from CUPTI_ACTIVITY_KIND_KERNEL k
 join StringIds s on s.id=k.shortName""", con)
fq = {2:"Q4_0",3:"Q4_1",13:"Q5_K",14:"Q6_K"}
def cat(n):
    full=n
    if n.startswith("mul_mat_vec_q"): return None
    m={"mul_mat_vec_f":"matvec f32 (DeltaNet small proj)","quantize_q8_1":"quantize act→Q8_1",
       "flash_attn":"FlashAttention","gated_delta_net":"Gated DeltaNet recurrence","ssm_conv":"conv1d (DeltaNet)",
       "rms_norm":"RMSNorm","rope":"RoPE","concat":"concat/copy (conv state)","cpy":"concat/copy (conv state)",
       "get_rows":"get_rows","k_set_rows":"KV-cache write","k_bin_bcast":"residual add"}
    for k,v in m.items():
        if n.startswith(k): return v
    if "unary" in n: return "activations (silu/sigmoid/softplus)"
    return "other"
# need template args -> use demangled name
df2 = pd.read_sql("""select s.value name, k.end-k.start dur from CUPTI_ACTIVITY_KIND_KERNEL k
 join StringIds s on s.id=k.demangledName""", con)
def cat2(n):
    m=re.match(r"void mul_mat_vec_q<\(ggml_type\)(\d+), \(int\)1, \(bool\)(\d)",n)
    if m:
        t=int(m.group(1)); return "LM head matvec (Q6_K)" if t==14 else f"matvec {fq[t]}"+(" (fused)" if m.group(2)=="1" else "")
    return cat(re.sub(r"^void ","",n))
df2["cat"]=df2.name.map(cat2)
ntok=(df2.cat=="LM head matvec (Q6_K)").sum()
g=(df2.groupby("cat").dur.sum()/ntok/1e3).sort_values()
tot=g.sum()
fig,ax=plt.subplots(1,2,figsize=(15,7),gridspec_kw={"width_ratios":[3,2]})
c=["#d62728" if "matvec" in i or "LM head" in i else "#1f77b4" for i in g.index]
ax[0].barh(g.index,g.values,color=c)
for i,v in enumerate(g.values): ax[0].text(v,i,f" {v:.0f} µs ({100*v/tot:.1f}%)",va="center",fontsize=8)
ax[0].set_xlabel("GPU time per token (µs)"); ax[0].set_title(f"Decode: kernel time per token by operation\n({ntok} tokens, {tot/1e3:.2f} ms/token GPU)")
ax[0].set_xlim(0,g.max()*1.3)
# per-layer pipeline diagram
ax[1].axis("off")
txt="""Per-token decode graph (64 layers)

embed (get_rows)
   │
   ├── x48  Gated-DeltaNet layer ───────────
   │   RMSNorm → Q8_1 quant → QKV/z/a/b proj (matvec)
   │   → conv1d (ssm_conv) + concat state
   │   → softplus/sigmoid gates
   │   → gated_delta_net recurrence
   │   → gated RMSNorm → out proj → +residual
   │   RMSNorm → SwiGLU MLP (gate/up, silu, down) → +residual
   │
   ├── x16  Full-attention layer (every 4th) ─
   │   RMSNorm → QKV proj → Q/K RMSNorm → RoPE
   │   → KV-cache write (fp16) → FlashAttention (d=256)
   │   → sigmoid output gate → out proj → +residual
   │   RMSNorm → SwiGLU MLP → +residual
   │
final RMSNorm → LM head (Q6_K) → logits D2H"""
ax[1].text(0,1,txt,va="top",family="monospace",fontsize=9)
plt.tight_layout(); plt.savefig("decode_ops.png",dpi=150)
print(g[::-1].round(1).to_string(), ntok)
