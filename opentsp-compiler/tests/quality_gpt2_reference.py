"""Independent Torch GPT-2 decoder at the campaign's declared storage precision.

No compiler frontend, custom serving operators, L1 twin or OpenTSP arithmetic
routines are used. Weights are read directly from the actual HF model.
"""
import math
import torch
import torch.nn.functional as F


class GPT2PrecisionOracle:
    def __init__(self, model):
        self.config = model.config
        self.weights = {name:value.detach().cpu().float() for name,value in model.state_dict().items()}
        self.cache = [None]*self.config.n_layer

    def linear(self, x, prefix):
        return F.linear(x.half().float(),self.weights[prefix+'.weight'].T.half().float(),
                        self.weights[prefix+'.bias'])

    def norm(self, x, prefix):
        return F.layer_norm(x,(self.config.n_embd,),self.weights[prefix+'.weight'],
                            self.weights[prefix+'.bias'],self.config.layer_norm_epsilon)

    @torch.inference_mode()
    def step(self, token, position):
        x = (self.weights['transformer.wte.weight'][token].half().float() +
             self.weights['transformer.wpe.weight'][position].half().float()).reshape(1,-1)
        heads,dimension=self.config.n_head,self.config.n_embd//self.config.n_head
        for layer in range(self.config.n_layer):
            prefix=f'transformer.h.{layer}'
            projected=self.linear(self.norm(x,prefix+'.ln_1'),prefix+'.attn.c_attn')
            q,k,v=(value.reshape(heads,dimension) for value in projected.chunk(3,dim=-1))
            k,v=k.half(),v.half()
            previous=self.cache[layer]
            keys=k[None] if previous is None else torch.cat((previous[0],k[None]),dim=0)
            values=v[None] if previous is None else torch.cat((previous[1],v[None]),dim=0)
            self.cache[layer]=(keys,values)
            scores=torch.einsum('hd,thd->ht',q.half().float(),keys.float())/math.sqrt(dimension)
            probabilities=torch.softmax(scores,dim=-1).half().float()
            context=torch.einsum('ht,thd->hd',probabilities,values.float()).reshape(1,-1)
            x=x+self.linear(context,prefix+'.attn.c_proj')
            expanded=self.linear(self.norm(x,prefix+'.ln_2'),prefix+'.mlp.c_fc')
            activated=.5*expanded*(1+torch.tanh(math.sqrt(2/math.pi)*(expanded+.044715*expanded**3)))
            x=x+self.linear(activated,prefix+'.mlp.c_proj')
        final=self.norm(x,'transformer.ln_f')
        logits=F.linear(final.half().float(),self.weights['transformer.wte.weight'].half().float())
        return logits.numpy().copy(),tuple((keys.numpy().copy(),values.numpy().copy()) for keys,values in self.cache)
