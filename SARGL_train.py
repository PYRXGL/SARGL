# -*- coding: utf-8 -*-
"""Audited SARGL mini-batch trainer.

Uses true layer-wise sampled blocks, typed/weighted relations, deduplicated
undirected positive pairs, symmetric two-view BYOL, graph-before-description
alignment, and tweet validity masking.
"""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, average_precision_score, roc_auc_score, confusion_matrix)
from SARGL_model import SARGLFinalMiniBatch

PROJECT_DIR = Path(r"E:\project\SARGL_Revision")
DATA_ROOT = PROJECT_DIR / "data" / "processed"
OUT_ROOT = PROJECT_DIR / "experiments" / "sargl_final_minibatch_v2_fixed"
DATASETS = ("cresci-2015", "twibot-20")
SEEDS = (21, 42, 43, 2023, 2024)
PROFILE_NAMES = ["statuses_count","followers_count","friends_count","favourites_count",
 "listed_count","lang_None","verified_0","verified_1","protected_0","protected_1",
 "geo_enabled_0","geo_enabled_1","default_profile_0","default_profile_1",
 "default_profile_image_0","default_profile_image_1"]
BEHAVIOR_NAMES = ["tweet_count_in_file","retweet_ratio","reply_ratio","mention_ratio",
 "url_ratio","hashtag_ratio","tweet_repetition_ratio","avg_tweet_length"]


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_data(name):
    fd=DATA_ROOT/name/"features"; td=fd/"text_embeddings"; gd=fd/"graphs"
    req=[fd/"feature_node_index.csv",fd/"profile_features.npy",fd/"behavior_features.npy",
      fd/"labels.npy",fd/"split_masks.npz",fd/"feature_metadata.json",
      td/"description_embeddings.npy",td/"description_valid_mask.npy",
      td/"tweet_embeddings.npy",td/"tweet_valid_mask.npy",
      gd/"explicit_edges.npz",gd/"implicit_edges.npz",gd/"positive_edges.npz"]
    for p in req:
        if not p.exists(): raise FileNotFoundError(p)
    meta=json.loads((fd/"feature_metadata.json").read_text(encoding="utf-8"))
    if meta.get("profile_feature_names")!=PROFILE_NAMES: raise ValueError("Profile schema mismatch")
    if meta.get("behavior_feature_names")!=BEHAVIOR_NAMES: raise ValueError("Behavior schema mismatch")
    idx=pd.read_csv(fd/"feature_node_index.csv",dtype={"user_id":str},keep_default_na=False)
    n=len(idx)
    def arr(path,dtype): return np.asarray(np.load(path,mmap_mode="r"),dtype=dtype)
    p=arr(fd/"profile_features.npy",np.float32); b=arr(fd/"behavior_features.npy",np.float32)
    y=arr(fd/"labels.npy",np.int64); d=arr(td/"description_embeddings.npy",np.float32)
    t=np.array(np.load(td/"tweet_embeddings.npy",mmap_mode="r"),dtype=np.float32,copy=True)
    dm=arr(td/"description_valid_mask.npy",bool); tm=arr(td/"tweet_valid_mask.npy",bool)
    if p.shape!=(n,16) or b.shape!=(n,8) or d.shape!=(n,768) or t.shape!=(n,768):
        raise ValueError(f"{name}: feature shape mismatch")
    if any(len(x)!=n for x in (y,dm,tm)): raise ValueError("Node count mismatch")
    masks=np.load(fd/"split_masks.npz")
    tr=masks["train_mask"].astype(bool); va=masks["val_mask"].astype(bool); te=masks["test_mask"].astype(bool)
    sup=masks["support_mask"].astype(bool) if "support_mask" in masks.files else np.zeros(n,bool)
    if any(len(x) != n for x in (tr, va, te, sup)):
        raise ValueError("Split-mask length does not match node count.")
    if np.any((tr&va)|(tr&te)|(va&te)|(tr&sup)|(va&sup)|(te&sup)) or not np.all(tr|va|te|sup):
        raise ValueError("Train/validation/test/support masks must be mutually exclusive and cover every node.")
    if np.any(y[tr]<0): raise ValueError("Training labels contain invalid values")
    with np.load(gd/"explicit_edges.npz") as z:
        ee=z["edge_index"].astype(np.int64); et=z["edge_type"].astype(np.int64)
    with np.load(gd/"implicit_edges.npz") as z:
        ie=z["edge_index"].astype(np.int64); iw=z["edge_weight"].astype(np.float32)
    with np.load(gd/"positive_edges.npz") as z:
        pe=z["edge_index"].astype(np.int64); pw=z["edge_weight"].astype(np.float32)
    for name_e,e in (("explicit",ee),("implicit",ie),("positive",pe)):
        if e.ndim!=2 or e.shape[0]!=2: raise ValueError(f"{name_e} edge_index must be [2,E]")
        if e.size and (e.min()<0 or e.max()>=n): raise ValueError(f"{name_e} edge index out of range")
    if len(et)!=ee.shape[1] or len(iw)!=ie.shape[1] or len(pw)!=pe.shape[1]:
        raise ValueError("Edge metadata length mismatch")
    if et.size and np.any(et < 0):
        raise ValueError("Explicit relation types must be nonnegative")
    if not np.isfinite(pw).all() or not np.isfinite(iw).all():
        raise ValueError("Non-finite graph edge weights")
    if not np.isfinite(iw).all() or np.any(iw<0) or not np.isfinite(pw).all() or np.any(pw<0):
        raise ValueError("Edge weights must be finite and nonnegative")
    # Invalid/missing tweet embeddings are explicitly zeroed before projection.
    t[~tm]=0.0
    for feature_name, feature_array in (("profile",p),("behavior",b),("tweet",t),("description",d)):
        if not np.isfinite(feature_array).all():
            raise ValueError(f"{name}: {feature_name} contains NaN or Inf values")
    if not np.isfinite(iw).all() or not np.isfinite(pw).all() or np.any(iw < 0) or np.any(pw < 0):
        raise ValueError(f"{name}: graph weights must be finite and nonnegative")
    return dict(profile=p,behavior=b,tweet=t,description=d,description_mask=dm,
      tweet_mask=tm,labels=y,train_mask=tr,val_mask=va,test_mask=te,support_mask=sup,
      explicit_edge_index=ee,explicit_edge_type=et,implicit_edge_index=ie,
      implicit_edge_weight=iw,positive_edge_index=pe,positive_edge_weight=pw,index=idx)


def build_typed_adjacency(data):
    """Relation 0: explicit; relation 1: semantic implicit.
    Assumes edge_index[0] is source and edge_index[1] is destination;
    messages are aggregated source -> destination. Verify this convention
    against the graph-construction metadata before the real-data smoke test.
    """
    n=len(data["labels"]); adj=[[] for _ in range(n)]
    ee=data["explicit_edge_index"]; et=data["explicit_edge_type"]
    ie=data["implicit_edge_index"]; iw=data["implicit_edge_weight"]
    # Explicit relation types are collapsed to explicit relation family, since source
    # metadata defines heterogeneous explicit subtypes but the architecture has 2 families.
    for s,d,r in zip(ee[0],ee[1],et):
        if s!=d: adj[int(d)].append((int(s),0,1.0))
    for s,d,w in zip(ie[0],ie[1],iw):
        if s!=d: adj[int(d)].append((int(s),1,float(w)))
    # Remove exact duplicates, retaining maximum weight per (src,dst,relation).
    for i,row in enumerate(adj):
        dedup={}
        for s,r,w in row: dedup[(s,r)]=max(w,dedup.get((s,r),0.0))
        adj[i]=[(s,r,w) for (s,r),w in dedup.items()]
    return adj


class LayerwiseSampler:
    """Build true GraphSAGE blocks. Blocks are returned in forward layer order."""
    def __init__(self, adjacency, fanouts, seed, deterministic=False):
        self.adj=adjacency
        self.fanouts=list(fanouts)
        self.seed=int(seed)
        self.deterministic=bool(deterministic)
        self.rng=np.random.default_rng(seed)

    def sample(self, output_nodes):
        dst_nodes=np.asarray(list(dict.fromkeys(map(int,output_nodes))),dtype=np.int64)
        # Evaluation is stateless: identical output nodes always receive identical
        # sampled neighborhoods across epochs and repeated metric calculations.
        if self.deterministic:
            mix = int(np.sum((dst_nodes.astype(np.uint64) + 1) * np.uint64(2654435761), dtype=np.uint64) % np.uint64(2**32))
            rng = np.random.default_rng((self.seed + mix) % (2**32))
        else:
            rng = self.rng
        reverse_blocks=[]
        for fanout in reversed(self.fanouts):
            dst_map={int(g):i for i,g in enumerate(dst_nodes)}
            chosen_by_dst={}
            for dst in dst_nodes.tolist():
                neigh=self.adj[dst]
                if fanout >= 0 and len(neigh)>fanout:
                    pick=rng.choice(len(neigh),size=fanout,replace=False)
                    chosen_by_dst[dst]=[neigh[int(k)] for k in pick]
                else:
                    chosen_by_dst[dst]=list(neigh)
            records=[rec for dst in dst_nodes.tolist() for rec in chosen_by_dst[dst]]
            src_nodes=np.asarray(list(dict.fromkeys(dst_nodes.tolist()+[x[0] for x in records])),dtype=np.int64)
            src_map={int(g):i for i,g in enumerate(src_nodes)}
            rel_edges=[[] for _ in range(2)]; rel_weights=[[] for _ in range(2)]
            for dst in dst_nodes.tolist():
                dl=dst_map[dst]
                for src,rel,w in chosen_by_dst[dst]:
                    rel_edges[rel].append((src_map[src],dl))
                    rel_weights[rel].append(w)
            rel_t=[]; weight_t=[]
            for r in range(2):
                e=np.asarray(rel_edges[r],dtype=np.int64).T if rel_edges[r] else np.empty((2,0),np.int64)
                rel_t.append(torch.as_tensor(e,dtype=torch.long))
                weight_t.append(torch.as_tensor(rel_weights[r],dtype=torch.float32))
            reverse_blocks.append(dict(src_nodes=src_nodes,dst_nodes=dst_nodes,
                dst_count=len(dst_nodes),relations=rel_t,weights=weight_t))
            dst_nodes=src_nodes
        return list(reversed(reverse_blocks))



def validate_blocks(blocks, expected_outputs):
    if not blocks:
        raise RuntimeError("Sampler returned no blocks")
    if not np.array_equal(blocks[-1]["dst_nodes"], np.asarray(expected_outputs,dtype=np.int64)):
        raise RuntimeError("Last block destinations do not match requested output node order")
    for i in range(len(blocks)-1):
        if not np.array_equal(blocks[i]["dst_nodes"], blocks[i+1]["src_nodes"]):
            raise RuntimeError(f"Block chain mismatch between layers {i} and {i+1}")
    for block in blocks:
        for edge in block["relations"]:
            if edge.numel():
                if edge.min()<0 or edge[0].max()>=len(block["src_nodes"]) or edge[1].max()>=block["dst_count"]:
                    raise RuntimeError("Sampled block contains an invalid local edge index")
    return True

def move_blocks(blocks,device):
    return [dict(dst_count=b["dst_count"],relations=[e.to(device) for e in b["relations"]],
                 weights=[w.to(device) for w in b["weights"]]) for b in blocks]


def make_view(data, input_nodes, blocks, device, feature_drop, use_aug):
    def tx(key): return torch.as_tensor(data[key][input_nodes],dtype=torch.float32,device=device)
    p,b,t=tx("profile"),tx("behavior"),tx("tweet")
    if use_aug and feature_drop>0:
        p=F.dropout(p,p=feature_drop,training=True)
        b=F.dropout(b,p=feature_drop,training=True)
        t=F.dropout(t,p=feature_drop,training=True)
    output_nodes=blocks[-1]["dst_nodes"]
    return dict(profile=p,behavior=b,tweet=t,
      tweet_mask=torch.as_tensor(data["tweet_mask"][input_nodes],device=device),
      output_description=torch.as_tensor(data["description"][output_nodes],dtype=torch.float32,device=device),
      output_description_mask=torch.as_tensor(data["description_mask"][output_nodes],device=device),
      blocks=move_blocks(blocks,device))


def build_positive_adjacency(data, num_nodes):
    """Deduplicated undirected positive-neighbor lists; retain maximum edge confidence."""
    rows=[{} for _ in range(num_nodes)]
    src,dst=data["positive_edge_index"]; weights=data["positive_edge_weight"]
    for s,d,w in zip(src.tolist(),dst.tolist(),weights.tolist()):
        if s==d: continue
        w=float(w)
        rows[s][d]=max(w,rows[s].get(d,0.0))
        rows[d][s]=max(w,rows[d].get(s,0.0))
    return [[(j,w) for j,w in row.items()] for row in rows]


def make_positive_pairs(positive_adj, output_nodes, node_to_output):
    """Canonical undirected pair set; no duplicate directions."""
    selected=set(map(int,output_nodes.tolist()))
    pairs={}
    for s in selected:
        for d,w in positive_adj[s]:
            if d in selected and s<d:
                pairs[(s,d)]=max(w,pairs.get((s,d),0.0))
    if not pairs:
        return torch.empty((2,0),dtype=torch.long),torch.empty(0,dtype=torch.float32)
    items=list(pairs.items())
    e=torch.tensor([[node_to_output[a],node_to_output[b]] for (a,b),_ in items],dtype=torch.long).t().contiguous()
    w=torch.tensor([v for _,v in items],dtype=torch.float32)
    return e,w


def relation_loss(model,q1,q2,t1,t2,edge,weight):
    if edge.numel()==0:return q1.new_zeros(())
    s,d=edge[0],edge[1]
    per=0.25*(model.byol_distance(q1[s],t2[d])+model.byol_distance(q1[d],t2[s])+
              model.byol_distance(q2[s],t1[d])+model.byol_distance(q2[d],t1[s]))
    w=weight.to(per.dtype).clamp_min(0)
    return (per*w).sum()/w.sum().clamp_min(1e-8)


def metric_pack(y,prob,threshold):
    pred=(prob>=threshold).astype(np.int64)
    return dict(accuracy=float(accuracy_score(y,pred)),
      precision=float(precision_score(y,pred,zero_division=0)),
      recall=float(recall_score(y,pred,zero_division=0)),
      f1=float(f1_score(y,pred,zero_division=0)),
      ap=float(average_precision_score(y,prob)),
      roc_auc=float(roc_auc_score(y,prob)) if len(np.unique(y))==2 else None,
      confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())


def select_threshold(y,prob):
    cand=np.unique(np.r_[prob,0.5]); scores=[f1_score(y,prob>=x,zero_division=0) for x in cand]
    return float(cand[int(np.argmax(scores))])


def batch_forward(model,data,centers,sampler,positive_adj,device,feature_drop=0.0,
                  positive_fanout=5, include_positive=True):
    # Add positive neighbors to output nodes so relation loss has actual endpoints.
    center_set=set(map(int,centers.tolist()))
    extra=set()
    if include_positive:
        for center in center_set:
            neigh=positive_adj[center]
            if positive_fanout>=0 and len(neigh)>positive_fanout:
                chosen=np.random.choice(len(neigh),size=positive_fanout,replace=False)
                extra.update(neigh[int(k)][0] for k in chosen)
            else:
                extra.update(x[0] for x in neigh)
    output_nodes=np.asarray(list(dict.fromkeys(list(map(int,centers.tolist()))+sorted(extra))),dtype=np.int64)
    blocks=sampler.sample(output_nodes)
    validate_blocks(blocks,output_nodes)
    input_nodes=blocks[0]["src_nodes"]
    node_to_output={int(g):i for i,g in enumerate(output_nodes)}
    # Block's final destination order must equal output_nodes.
    v1=make_view(data,input_nodes,blocks,device,feature_drop,True)
    seed_local=torch.tensor([node_to_output[int(x)] for x in centers],device=device)
    pos_edge,pos_w=make_positive_pairs(positive_adj,output_nodes,node_to_output)
    return output_nodes,seed_local,v1,None,pos_edge.to(device),pos_w.to(device),len(centers)


@torch.no_grad()
def encode_batch(model,data,centers,sampler,device,view2=False):
    output_nodes=np.asarray(centers,dtype=np.int64)
    blocks=sampler.sample(output_nodes); validate_blocks(blocks,output_nodes)
    input_nodes=blocks[0]["src_nodes"]
    view=make_view(data,input_nodes,blocks,device,0.0,False)
    out=model.encode_online(view)
    return out,output_nodes,blocks


@torch.no_grad()
def predict(model,data,ids,sampler1,sampler2,args,device,amp):
    model.eval(); probs=[]
    for st in range(0,len(ids),args.eval_batch_size):
        centers=ids[st:st+args.eval_batch_size]
        o1,_,_=encode_batch(model,data,centers,sampler1,device)
        o2,_,_=encode_batch(model,data,centers,sampler2,device)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
            logits=model.classifier(0.5*(o1["fused"]+o2["fused"]))
        probs.extend(torch.softmax(logits.float(),-1)[:,1].cpu().numpy().tolist())
    return np.asarray(probs,dtype=np.float32)


def run_one(dataset,seed,args,device):
    seed_all(seed); data=load_data(dataset); n=len(data["labels"])
    adjacency=build_typed_adjacency(data); sampler=LayerwiseSampler(adjacency,args.fanouts,seed)
    positive_adj=build_positive_adjacency(data,n)
    model=SARGLFinalMiniBatch(hidden_dim=args.hidden_dim,projection_dim=args.projection_dim,
      num_layers=len(args.fanouts),dropout=args.dropout,byol_momentum=args.momentum).to(device)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
      lr=args.lr,weight_decay=args.weight_decay)
    amp=args.amp and device.type=="cuda"; scaler=torch.amp.GradScaler("cuda",enabled=amp)
    outdir=OUT_ROOT/dataset/f"seed_{seed}"; outdir.mkdir(parents=True,exist_ok=True)
    train_ids=np.flatnonzero(data["train_mask"])
    for ep in range(1,args.warmup_epochs+1):
        model.train(); np.random.shuffle(train_ids); losses=[]
        for st in range(0,len(train_ids),args.batch_size):
            centers=train_ids[st:st+args.batch_size]
            out_nodes,seed_local,v1,_,_,_,_=batch_forward(model,data,centers,sampler,
                positive_adj,device,0.0,positive_fanout=args.positive_fanout,
                include_positive=False)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                o=model.encode_online(v1); logits=model.classifier(o["fused"][seed_local])
                y=torch.as_tensor(data["labels"][centers],device=device)
                loss=F.cross_entropy(logits.float(),y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip)
            scaler.step(opt); scaler.update(); losses.append(float(loss.detach().cpu()))
        print(f"[Warm-up {ep}/{args.warmup_epochs}] loss={np.mean(losses):.5f}")

    # Freeze relation selection: warm-up representations score edges once.
    # Compute cosine similarity from warm-up graph embeddings on sampled batches.
    model.eval(); scores=[]
    for st in range(0,n,args.infer_batch_size):
        centers=np.arange(st,min(n,st+args.infer_batch_size),dtype=np.int64)
        out,outs,_=encode_batch(model,data,centers,sampler,device)
        z=F.normalize(out["graph"],dim=-1).cpu().numpy()
        scores.extend(zip(outs.tolist(),z.tolist()))
    zall=np.zeros((n,args.hidden_dim),np.float32)
    for ids,z in scores: zall[ids]=z
    ee=data["explicit_edge_index"]; ie=data["implicit_edge_index"]
    base_e=np.concatenate([ee,ie],axis=1)
    base_r=np.concatenate([np.zeros(ee.shape[1],np.int64),np.ones(ie.shape[1],np.int64)])
    sim=(zall[base_e[0]]*zall[base_e[1]]).sum(-1)
    keep=np.zeros(len(sim),bool)
    for r in (0,1):
        ids=np.flatnonzero(base_r==r)
        if len(ids):
            k=max(1,int(round(len(ids)*(1-args.edge_drop))))
            keep[ids[np.argpartition(sim[ids],-k)[-k:]]]=True
    frozen_e=base_e[:,keep]
    frozen_r=base_r[keep]
    frozen_w=np.concatenate([np.ones(ee.shape[1],np.float32),data["implicit_edge_weight"]])[keep]
    np.savez_compressed(outdir/"frozen_view2_edges.npz",edge_index=frozen_e,
                        relation_type=frozen_r,edge_weight=frozen_w)
    frozen_adj=[[] for _ in range(n)]
    for (s,d),r,w in zip(frozen_e.T.tolist(),frozen_r.tolist(),frozen_w.tolist()):
        frozen_adj[d].append((s,r,float(w)))
    sampler_view2=LayerwiseSampler(frozen_adj,args.fanouts,seed+1)
    # Separate deterministic samplers are used only for validation and final test.
    # This prevents validation metrics from changing solely because RNG state advanced.
    sampler_eval1=LayerwiseSampler(adjacency,args.fanouts,seed+100003,deterministic=True)
    sampler_eval2=LayerwiseSampler(frozen_adj,args.fanouts,seed+200003,deterministic=True)

    # Initialize target after warm-up.
    model.target_encoder.load_state_dict(model.encoder.state_dict())
    model.target_projector.load_state_dict(model.online_projector.state_dict())
    model.freeze_target()
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=5,min_lr=1e-6)
    best_ap=-1.; bad=0; hist=[]
    for ep in range(1,args.epochs+1):
        model.train(); np.random.shuffle(train_ids); rows=[]; start=time.time()
        for st in range(0,len(train_ids),args.batch_size):
            centers=train_ids[st:st+args.batch_size]
            out_nodes,seed_local,v1,_,pos_e,pos_w,nseed=batch_forward(
                model,data,centers,sampler,positive_adj,device,args.feature_drop,
                positive_fanout=args.positive_fanout,include_positive=True)
            # Construct second view with frozen relation topology and same sampled output nodes.
            blocks2=sampler_view2.sample(out_nodes)
            validate_blocks(blocks2,out_nodes)
            input2=blocks2[0]["src_nodes"]
            # Need identical node ordering across views to define paired BYOL; use shared sampled
            # blocks only if sampled node sets align. Build both views from same sampled topology
            # would violate frozen graph. Here construct paired per-layer block with same dst order.
            # This explicit check prevents silently misaligned local indices.
            if not np.array_equal(blocks2[-1]["dst_nodes"],out_nodes):
                raise RuntimeError("View2 output node ordering mismatch")
            v2=make_view(data,input2,blocks2,device,args.feature_drop,True)
            # Separate input node sets mean representations correspond by output order.
            seed_t=seed_local
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                o1=model.encode_online(v1); o2=model.encode_online(v2)
                q1=model.project_online(o1["fused"]); q2=model.project_online(o2["fused"])
                with torch.no_grad():
                    t1=model.encode_target(v1); t2=model.encode_target(v2)
                f1=o1["fused"][seed_t]; f2=o2["fused"][seed_t]
                logits=model.classifier(.5*(f1+f2))
                y=torch.as_tensor(data["labels"][centers],device=device)
                lcls=F.cross_entropy(logits.float(),y)
                lbyol=.5*(model.byol_distance(q1[seed_t],t2[seed_t]).mean()+
                           model.byol_distance(q2[seed_t],t1[seed_t]).mean())
                # Positive edges are indexed by output nodes. Both views must share output order.
                pe,pw=make_positive_pairs(positive_adj,out_nodes,{int(x):i for i,x in enumerate(out_nodes)})
                lrel=relation_loss(model,q1,q2,t1,t2,pe.to(device),pw.to(device))
                seedmask=torch.zeros(len(out_nodes),dtype=torch.bool,device=device); seedmask[seed_t]=True
                lalign=.5*(model.alignment_loss(o1["graph"],v1["output_description"],
                     v1["output_description_mask"],seedmask)+
                    model.alignment_loss(o2["graph"],v2["output_description"],
                     v2["output_description_mask"],seedmask))
                ramp=min(1.,ep/max(1,args.ssl_ramp_epochs)); alpha=args.lambda_ssl*.5*(1-np.cos(np.pi*ramp))
                loss=lcls+alpha*(lbyol+args.lambda_rel*lrel+args.lambda_align*lalign)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip)
            scaler.step(opt); scaler.update(); model.update_target()
            rows.append([float(loss.detach()),float(lcls.detach()),float(lbyol.detach()),
                         float(lrel.detach()),float(lalign.detach()),float(alpha)])
        val_ids=np.flatnonzero(data["val_mask"])
        # Evaluate using the full/base relation topology for deterministic protocol.
        val_prob=predict(model,data,val_ids,sampler_eval1,sampler_eval2,args,device,amp); vy=data["labels"][val_ids]
        thr=select_threshold(vy,val_prob); vm=metric_pack(vy,val_prob,thr); scheduler.step(vm["ap"])
        avg=np.mean(rows,axis=0); rec=dict(epoch=ep,loss=avg[0],loss_cls=avg[1],
          loss_byol=avg[2],loss_relation=avg[3],loss_alignment=avg[4],ssl_weight=avg[5],
          val_ap=vm["ap"],val_f1=vm["f1"],threshold=thr,seconds=time.time()-start)
        hist.append(rec); pd.DataFrame(hist).to_csv(outdir/"training_log.csv",index=False,encoding="utf-8-sig")
        print(f"[{ep:03d}/{args.epochs}] loss={rec['loss']:.5f} cls={rec['loss_cls']:.5f} "
              f"BYOL={rec['loss_byol']:.5f} REL={rec['loss_relation']:.5f} "
              f"ALIGN={rec['loss_alignment']:.5f} VAL F1={vm['f1']:.4f} AP={vm['ap']:.4f}")
        if vm["ap"]>best_ap+1e-6:
            best_ap=vm["ap"];bad=0
            torch.save({"model":model.state_dict(),"epoch":ep,"best_val_ap":best_ap,
              "args":vars(args),"model_version":"SARGL-V2-Fixed"},outdir/"best_model.pt")
        else: bad+=1
        if bad>=args.patience: break
    ck=torch.load(outdir/"best_model.pt",map_location=device,weights_only=False);model.load_state_dict(ck["model"])
    val_ids=np.flatnonzero(data["val_mask"]); val_prob=predict(model,data,val_ids,sampler_eval1,sampler_eval2,args,device,amp)
    vy=data["labels"][val_ids];thr=select_threshold(vy,val_prob)
    test_ids=np.flatnonzero(data["test_mask"]);test_prob=predict(model,data,test_ids,sampler_eval1,sampler_eval2,args,device,amp)
    result=dict(model_version="SARGL-V2-Fixed",dataset=dataset,seed=seed,best_epoch=ck["epoch"],threshold=thr,
      validation_sampling="deterministic_stateless",test_sampling="deterministic_stateless",
      validation=metric_pack(vy,val_prob,thr),test=metric_pack(data["labels"][test_ids],test_prob,thr),
      args=vars(args))
    (outdir/"final_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("FINAL TEST:",json.dumps(result["test"],indent=2));return result


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=["all",*DATASETS],default="twibot-20")
    p.add_argument("--seed",type=int,default=42);p.add_argument("--all-seeds",action="store_true")
    p.add_argument("--warmup-epochs",type=int,default=15);p.add_argument("--epochs",type=int,default=150)
    p.add_argument("--patience",type=int,default=25);p.add_argument("--ssl-ramp-epochs",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=256);p.add_argument("--eval-batch-size",type=int,default=256)
    p.add_argument("--positive-fanout",type=int,default=5)
    p.add_argument("--infer-batch-size",type=int,default=256);p.add_argument("--fanouts",type=int,nargs="+",default=[5,5,5])
    p.add_argument("--hidden-dim",type=int,default=128);p.add_argument("--projection-dim",type=int,default=128)
    p.add_argument("--dropout",type=float,default=.3);p.add_argument("--feature-drop",type=float,default=.1)
    p.add_argument("--edge-drop",type=float,default=.15);p.add_argument("--lambda-ssl",type=float,default=.1)
    p.add_argument("--lambda-rel",type=float,default=.5);p.add_argument("--lambda-align",type=float,default=1.)
    p.add_argument("--lr",type=float,default=1e-4);p.add_argument("--weight-decay",type=float,default=1e-4)
    p.add_argument("--momentum",type=float,default=.996);p.add_argument("--grad-clip",type=float,default=1.)
    p.add_argument("--device",default="auto");p.add_argument("--no-amp",action="store_true")
    p.add_argument("--smoke-test",action="store_true",
                   help="Enable short-run guardrails; does not change model architecture")
    return p.parse_args()


if __name__=="__main__":
    args=parse_args();args.amp=not args.no_amp
    if len(args.fanouts)!=3: raise ValueError("Exactly three fanouts required")
    if args.smoke_test and (args.epochs > 3 or args.warmup_epochs > 2):
        raise ValueError("--smoke-test requires --epochs <= 3 and --warmup-epochs <= 2")
    device=torch.device("cuda" if args.device=="auto" and torch.cuda.is_available()
       else "cpu" if args.device=="auto" else args.device)
    ds=DATASETS if args.dataset=="all" else (args.dataset,)
    seeds=SEEDS if args.all_seeds else (args.seed,)
    results=[]
    for name in ds:
        for seed in seeds:
            results.append(run_one(name,seed,args,device))
            if device.type=="cuda":torch.cuda.empty_cache()
    OUT_ROOT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([dict(dataset=r["dataset"],seed=r["seed"],**r["test"]) for r in results]).to_csv(
      OUT_ROOT/"stageA_minibatch_results.csv",index=False,encoding="utf-8-sig")
    (OUT_ROOT/"stageA_minibatch_results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
