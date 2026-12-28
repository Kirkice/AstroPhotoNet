from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _enhance_cloud(cloud, isp, save, folder):
    from astrophotonet import v7, v72
    from astrophotonet.v6.controls import Strengths

    knobs = Strengths(shrink=0)
    features, scene = v7.prepare(cloud, adaptive=True, starless=True)
    gains = isp(scene.cuda())
    adaptive = np.empty_like(cloud)
    for i, stripe in enumerate(features.split(128)):
        adaptive[i*128:i*128+len(stripe)] = v7.render(stripe.cuda(), gains, knobs).cpu().numpy()
    del features
    save(folder/'nebula-v71.png', adaptive)
    low, high = np.percentile(v72._luma(adaptive[::4, ::4]), (20, 99))
    with TemporaryDirectory(prefix='astro-v8-') as tmp:
        directory = Path(tmp)
        save(directory/'diffuse.png', adaptive)
        # Already separated: no second star detection or sky estimation.
        enhanced = v72._apply(directory, adaptive, 'balanced', knobs, adaptive,
                              0., 1., low, high)
    save(folder/'nebula-v72.png', enhanced)
    print('cloud mean absolute changes V7.1 / V7.2',
          float(np.abs(adaptive-cloud).mean()), float(np.abs(enhanced-adaptive).mean()))
    return enhanced


def generate(folder,torch,cv2,F,write_finished,compact,tok,enc,vae,unet,scheduler,ts,mask,grid,target,*,layers=None,isp=None):
    from astrophotonet.images import read_finished
    def upload(a):
        return torch.from_numpy(a).to('cuda').permute(2,0,1)[None]
    def cpu(x):return x[0].permute(1,2,0).contiguous().cpu().numpy()
    def layer(name):return upload(layers[name] if layers is not None else read_finished(folder/(name+'.png')))
    def up(x):return F.interpolate(x,scale_factor=2,mode='bicubic',align_corners=False).clamp_(0,1)
    def diffuse(x,prompt):
        cond=enc(tok(prompt,max_length=77,padding='max_length',truncation=True,return_tensors='pt').input_ids.cuda())[0]
        h,w=x.shape[-2:];window=upload(mask);size=window.shape[-1]
        out=torch.zeros_like(x);counts=torch.zeros_like(x[:,:1])
        for y in grid(h):
            for left in grid(w):
                sl=(...,slice(y,y+size),slice(left,left+size))
                z=vae.encode((x[sl]*2-1).half()).latent_dist.sample()*vae.config.scaling_factor
                pred=unet(z,ts,encoder_hidden_states=cond).sample
                clean=scheduler.step(pred,ts,z).prev_sample
                image=vae.decode(clean/vae.config.scaling_factor).sample.float().clamp_(-1,1).add_(1).mul_(.5)
                out[sl].addcmul_(window,image);counts[sl]+=window
        out/=counts
        assert torch.isfinite(out).all()
        out-=upload(compact(cpu(out)))
        return out.clamp_(0,1)
    torch.manual_seed(2237)
    cloud=layer('nebula')
    source=cloud if layers is None else upload(_enhance_cloud(layers['nebula'],isp,write_finished,folder))
    fine=diffuse(up(source),target+', starless deep sky nebula, intricate filamentary ridges, fine turbulent wisps, dark dust pillars, bright ionized gas, high resolution astrophotography')
    print('single nebula pass',cloud.shape,'->',fine.shape,flush=True)
    support=F.avg_pool2d(cloud.amax(1,keepdim=True),31,1,15,count_include_pad=False)
    gate=(up(support)/.036).clamp_(0,1)
    gate=gate.square()*(3-2*gate)
    generated=fine*gate
    stars=up(layer('stars'));sky=up(layer('sky'))
    if layers is None:
        merged=(sky+generated+stars).clamp_(0,1)
        assert torch.isfinite(merged).all() and torch.equal(merged.masked_select(gate==0),(sky+stars).clamp_(0,1).masked_select(gate==0))
        write_finished(folder/'single-cloud.png',cpu(generated))
        write_finished(folder/'single.png',cpu(merged))
    else:
        background=diffuse(sky,'smooth dark starless night sky, even faint gradients, clean deep space background')
        weak=torch.lerp(sky,background,.15)
        print('single sky pass, 15% blend; mean change',float((weak-sky).abs().mean()))
        write_finished(folder/'sky-2x.png',cpu(weak))
        write_finished(folder/'nebula-2x.png',cpu(generated))
        write_finished(folder/'stars-2x.png',cpu(stars))
        # Reserve the original stellar flux. Compress only diffuse highlights
        # using one scale across RGB, rather than clipping individual channels.
        light=weak+generated
        ratio=(light/(1-stars).clamp_min(1e-6)).amax(1,keepdim=True)
        excess=(ratio-.85).relu()
        peak=ratio-excess+.15*excess/torch.hypot(excess,torch.full_like(excess,.15))
        merged=stars+light*(peak/ratio.clamp_min(1e-8))
        assert torch.isfinite(merged).all() and merged.max()<=1.00001 and (merged>=stars).all()
        write_finished(folder/'merged.png',cpu(merged.clamp_(0,1)))
        print(folder/'merged.png')
    print('peak allocated GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
