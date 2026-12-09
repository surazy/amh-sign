"""Fit a shared nonlinear decoder from word and demonstration embeddings."""
import numpy as np


def fit_decoder(coeff,words,epochs=100):
    rng=np.random.default_rng(42)
    flat=coeff.reshape(len(coeff),-1)
    center=flat.mean(0)
    centered=flat-center
    # Learn output directions using the smaller example-by-example Gram matrix.
    values,left=np.linalg.eigh(centered@centered.T)
    rank=min(480,int((values>max(values[-1]*1e-7,1e-5)).sum()))
    values=np.sqrt(values[-rank:][::-1])
    left=left[:,-rank:][:,::-1].copy()
    directions=(left.T@centered)/values[:,None]
    scores=left*np.sqrt(len(left))
    output_scale=values/np.sqrt(len(left))
    embed_dim=min(192,rank)
    vocabulary,word_index=np.unique(words,return_inverse=True)
    unique,count=np.unique(word_index,return_counts=True)
    initial=scores[:,:embed_dim]
    word_vectors=np.zeros((len(vocabulary),embed_dim),dtype='float32')
    np.add.at(word_vectors,word_index,initial)
    word_vectors/=count[:,None]
    variant_vectors=(initial-word_vectors[word_index]).copy()
    multiple=(count[word_index]>1)[:,None]
    hidden=384
    def initialize(shape):
        return (rng.standard_normal(shape)/np.sqrt(shape[0])).astype('float32')
    p=dict(word_vectors=word_vectors,variant_vectors=variant_vectors,
           hidden_weights=initialize((embed_dim,hidden)),hidden_bias=np.zeros(hidden,'f'),
           output_weights=initialize((hidden,rank))*.05,output_bias=np.zeros(rank,'f'))
    first={k:np.zeros_like(v) for k,v in p.items()}
    second={k:np.zeros_like(v) for k,v in p.items()}
    trace=[]
    for step in range(1,epochs+1):
        z=p['word_vectors'][word_index]+p['variant_vectors']*multiple
        h=np.tanh(z@p['hidden_weights']+p['hidden_bias'])
        pred=h@p['output_weights']+p['output_bias']
        pred[:,:embed_dim]+=z
        residual=pred-scores
        if step in (1,10,25,50,epochs):
            trace.append((step,float(np.mean(residual**2))))
        grad=2*residual/residual.size
        dh=(grad@p['output_weights'].T)*(1-h*h)
        dz=dh@p['hidden_weights'].T+grad[:,:embed_dim]
        dw=np.zeros_like(p['word_vectors'])
        np.add.at(dw,word_index,dz)
        grads=dict(word_vectors=dw,variant_vectors=dz*multiple,
                   hidden_weights=z.T@dh,hidden_bias=dh.sum(0),
                   output_weights=h.T@grad,output_bias=grad.sum(0))
        for k,g in grads.items():
            first[k]=.9*first[k]+.1*g
            second[k]=.999*second[k]+.001*g*g
            rate=.012 if k.endswith('vectors') else .004
            p[k]-=rate*(first[k]/(1-.9**step))/(np.sqrt(second[k]/(1-.999**step))+1e-8)
    return dict(**p,word_index=word_index,output_directions=directions,
                output_center=center,output_scale=output_scale.astype('float32'),
                loss_trace=np.asarray(trace),neutral_coeff=coeff.mean(0))


def coefficients(model,i):
    z=model['word_vectors'][model['word_index'][i]]+model['variant_vectors'][i]
    h=np.tanh(z@model['hidden_weights']+model['hidden_bias'])
    pred=h@model['output_weights']+model['output_bias']
    pred[...,:z.shape[-1]]+=z
    flat=(pred*model['output_scale'])@model['output_directions']+model['output_center']
    return flat.reshape(z.shape[:-1]+(model['basis'].shape[1],len(model['mean'])))
