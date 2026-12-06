"""Four-head decode ablations on the fixed nano-vLLM and Triton paths.

All measured rows are active, all physical write slots are private, and
slot_mapping[row] matches the paged address for post_lens[row] - 1.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from flash_attn import flash_attn_with_kvcache as native_paged
from nanovllm.layers import attention
from nanovllm.models.qwen3 import Qwen3Model
from nanovllm.utils.context import get_context

import run_study as previous
from paged_decode import _merge


SPANS=(64,128,256)
NAMES=("flash","flashappend",*(f"span{s}" for s in SPANS),*(f"fused{s}" for s in SPANS))


@triton.jit
def _dot4_append(Q, KNEW, VNEW, K, V, TABLE, LENS, SLOTS, PART, MAXIMA, SUMS,
                 KROW:tl.constexpr, KHEAD:tl.constexpr, KCHAN:tl.constexpr,
                 VROW:tl.constexpr, VHEAD:tl.constexpr, VCHAN:tl.constexpr,
                 HEADS:tl.constexpr, KV_HEADS:tl.constexpr, D:tl.constexpr,
                 PAGE:tl.constexpr, WIDTH:tl.constexpr, SCALE:tl.constexpr,
                 SPLITS:tl.constexpr, SPAN:tl.constexpr, TILE:tl.constexpr):
    row,kv,split=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    rid=tl.arange(0,16)
    d=tl.arange(0,D)
    head=kv*4+rid
    q=tl.load(Q+(row*HEADS+head[:,None])*D+d[None,:], mask=rid[:,None]<4, other=0.)
    length=tl.load(LENS+row)
    latest=length-1
    dest=tl.load(SLOTS+row).to(tl.int64)
    first=split*SPAN
    stop=tl.minimum(length,first+SPAN)
    m=tl.full((16,),-float("inf"),tl.float32)
    norm=tl.full((16,),0.,tl.float32)
    acc=tl.full((16,D),0.,tl.float32)
    for start in range(first,stop,TILE):
        token=start+tl.arange(0,TILE)
        page=tl.load(TABLE+row*WIDTH+start//PAGE).to(tl.int64)
        slot=page*PAGE+token%PAGE
        off=(slot[:,None]*KV_HEADS+kv)*D+d[None,:]
        valid=token<stop
        current=(token==latest)&(dest>=0)
        read_cached=valid&~current
        keys=tl.load(K+off,mask=read_cached[:,None],other=0.)
        values=tl.load(V+off,mask=read_cached[:,None],other=0.)
        # Exactly one tile of one split per (row, KV head) owns this append.
        # No CTA fetches its newly written value back from the cache.
        if (latest>=start)&(latest<start+TILE)&(dest>=0):
            nk=tl.load(KNEW+row*KROW+kv*KHEAD+d*KCHAN)
            nv=tl.load(VNEW+row*VROW+kv*VHEAD+d*VCHAN)
            write_offset=(dest*KV_HEADS+kv)*D+d
            tl.store(K+write_offset,nk)
            tl.store(V+write_offset,nv)
            keys=tl.where(current[:,None],nk[None,:],keys)
            values=tl.where(current[:,None],nv[None,:],values)
        scores=tl.dot(q,tl.trans(keys))*SCALE
        scores=tl.where(valid[None,:],scores,-float("inf"))
        new_m=tl.maximum(m,tl.max(scores,axis=1))
        p=tl.exp(scores-new_m[:,None])
        rescale=tl.exp(m-new_m)
        acc=acc*rescale[:,None]+tl.dot(p.to(values.dtype),values)
        norm=norm*rescale+tl.sum(p,axis=1)
        m=new_m
    base=(row*HEADS+head)*SPLITS+split
    tl.store(PART+base[:,None]*D+d[None,:],acc,mask=rid[:,None]<4)
    tl.store(MAXIMA+base,m,mask=rid<4)
    tl.store(SUMS+base,norm,mask=rid<4)


class AppendScratch(previous.Scratch):
    def buffers_for(self,q,splits):
        batch,heads,dim=q.shape
        key=q.device,q.dtype,batch,heads,dim,splits
        buffers=self.buffers.get(key)
        if buffers is None:
            maxima=torch.empty((batch,heads,splits),device=q.device,dtype=torch.float32)
            sums=torch.empty_like(maxima)
            part=torch.empty((*maxima.shape,dim),device=q.device,dtype=torch.float32)
            out=torch.empty_like(q)
            buffers=self.buffers[key]=maxima,sums,part,out
        return buffers


class BenchBackend:
    """Instance-private resident tensors. Use serially on a stream, like the pinned runner."""
    def __init__(self,name):
        if name not in NAMES:
            raise ValueError(f"unknown backend {name}")
        self.name=name
        self.span=next((s for s in SPANS if name.endswith(str(s))),None)
        self.scratch=AppendScratch()

    def snapshot(self):
        return self.scratch.snapshot()

    def prepare_existing(self,q,k_cache,v_cache,table,post_lens,scale):
        if self.name=="flash":
            def run():
                return native_paged(q[:,None],k_cache,v_cache,cache_seqlens=post_lens,
                                    block_table=table,softmax_scale=scale,causal=True)[:,0]
            return run
        if not self.name.startswith("span"):
            raise ValueError("select flash or a span backend for an already written cache")
        assert scale==q.size(-1)**-.5
        return self.scratch.path((q.contiguous(),k_cache,v_cache,table,post_lens),self.span,32)

    def append(self,q,k_new,v_new,k_cache,v_cache,table,post_lens,slot_mapping,scale,pre_lens=None):
        if self.name=="flashappend":
            lengths=post_lens-1 if pre_lens is None else pre_lens
            return native_paged(q[:,None],k_cache,v_cache,k=k_new[:,None],v=v_new[:,None],
                                cache_seqlens=lengths,block_table=table,softmax_scale=scale,causal=True)[:,0]
        if not self.name.startswith("fused"):
            raise ValueError("select an append backend")
        q=q.contiguous()
        batch,heads,dim=q.shape
        _,page,kv_heads,_=k_cache.shape
        width=table.shape[1]
        splits=triton.cdiv(width*page,self.span)
        assert heads==4*kv_heads and self.span%32==0 and page%32==0 and scale==dim**-.5
        maxima,sums,part,out=self.scratch.buffers_for(q,splits)
        _dot4_append[(batch,kv_heads,splits)](
            q,k_new,v_new,k_cache,v_cache,table,post_lens,slot_mapping,part,maxima,sums,
            *k_new.stride(),*v_new.stride(),heads,kv_heads,dim,page,width,scale,
            splits,self.span,32,num_warps=4)
        _merge[(batch*heads,)](part,maxima,sums,out,splits,triton.next_power_of_2(splits),dim)
        return out

    @contextmanager
    def backend(self,name=None):
        if name is not None and name!=self.name:
            raise ValueError((self.name,name))
        if self.name=="flash":
            with previous.FROZEN_ADAPTER("flash") as count:
                yield count
            return
        if self.name.startswith("span"):
            path=self.scratch.path
            if self.span!=128:
                def path(case,original_span,tile):
                    return self.scratch.path(case,self.span,tile)
            # The frozen adapter derives span128 for every actual B4/5-col call.
            with patch.object(previous.old,"dot_path",path),previous.FROZEN_ADAPTER("dot") as count:
                yield count
            return
        count=[0]
        old_forward=attention.Attention.forward
        pre_lens=None
        def forward(layer,q,k,v):
            ctx=get_context()
            if ctx.is_prefill:
                return old_forward(layer,q,k,v)
            count[0]+=1
            y=self.append(q,k,v,layer.k_cache,layer.v_cache,ctx.block_tables,ctx.context_lens,
                          ctx.slot_mapping,layer.scale,pre_lens)
            return y[:,None]
        with patch.object(attention.Attention,"forward",forward):
            if self.name=="flashappend":
                original_model=Qwen3Model.forward
                def shared_lengths(model,*args,**kwargs):
                    nonlocal pre_lens
                    ctx=get_context()
                    if not ctx.is_prefill:
                        pre_lens=ctx.context_lens-1
                    try:
                        return original_model(model,*args,**kwargs)
                    finally:
                        pre_lens=None
                # The subtraction runs once each decode step, also when captured.
                with patch.object(Qwen3Model,"forward",shared_lengths):
                    yield count
            else:
                yield count

    def __enter__(self):
        self._active=self.backend()
        return self._active.__enter__()

    def __exit__(self,*exc):
        return self._active.__exit__(*exc)
