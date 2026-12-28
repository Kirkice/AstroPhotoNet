import sys,os
from pathlib import Path
root=Path(__file__).resolve().parent
strong=sys.argv[2:3]==['--strong']
v81=sys.argv[2:3]==['--v8.1']
v8=v81 or sys.argv[2:3]==['--v8']
if v8 and (len(sys.argv)!=5 or sys.argv[1]!=('xl' if v81 else 'sd')):
    sys.exit('Usage: render.py (sd --v8 | xl --v8.1) INPUT TARGET')
three_layer=strong or v8 or sys.argv[2:3]==['--three-layer']
if three_layer:
    import psutil,time
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:4])
    for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[var]='4'
    sys.path.insert(0,str(root.parents[1]))
sys.path.insert(0,str(root/'libs'))
os.environ['HF_HUB_OFFLINE']='1'
import cv2,torch,numpy as np
if three_layer:
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    def stamp():
        torch.cuda.synchronize()
        t=proc.cpu_times()
        return time.perf_counter(),t.user+t.system
    def report(stage,start):
        t,c=stamp()
        print(stage,round(t-start[0],2),'sec, process CPU % of machine',round(100*(c-start[1])/(t-start[0])/psutil.cpu_count(),1),flush=True)
    started=stamp()
from PIL import Image
from diffusers import AutoencoderKL,UNet2DConditionModel,DDPMScheduler,ControlNetModel,EulerDiscreteScheduler,StableDiffusionXLControlNetImg2ImgPipeline
from transformers import CLIPTokenizer,CLIPTextModel,CLIPTextModelWithProjection
from peft import LoraConfig
mode=sys.argv[1];base=root/'weights'/mode;torch.manual_seed(2237);torch.set_grad_enabled(False)
prompt='deep space astrophotography, Rosette emission nebula, fine dark dust lanes, intricate filaments of red hydrogen gas, sparse tiny white stars, dark sky, long exposure, sharp detail'
def model(cls,name):return cls.from_pretrained(base/name,variant='fp16',torch_dtype=torch.float16,use_safetensors=True).eval()
tok=CLIPTokenizer.from_pretrained(base/'tokenizer');enc=model(CLIPTextModel,'text_encoder');unet=model(UNet2DConditionModel,'unet');vae=model(AutoencoderKL,'vae')
if mode=='sd':
    ck=torch.load(root/'weights/osediff.pkl',map_location='cpu',weights_only=True)
    for net,key,names in [(unet,'unet',['encoder','decoder','others']),(vae,'vae',['encoder'])]:
        for name in names:net.add_adapter(LoraConfig(r=ck['rank_'+key],target_modules=ck[f'{key}_lora_{name}_modules']),adapter_name='default_'+name)
        state=ck['state_dict_'+key];used=set()
        for name,p in net.named_parameters():
            if 'lora' in name or (key=='unet' and 'conv_in' in name):p.copy_(state[name]);used.add(name)
        expected=set(state) if key=='unet' else {k for k in state if '.default_encoder.' in k}
        assert used==expected,expected-used
        net.set_adapter(['default_'+name for name in names]);net.to('cuda',dtype=torch.float16).eval()
    scheduler=DDPMScheduler.from_pretrained(base/'scheduler');scheduler.set_timesteps(timesteps=[999],device='cuda');scheduler.alphas_cumprod=scheduler.alphas_cumprod.cuda();ts=999;cond=enc.cuda()(tok(prompt,max_length=77,padding='max_length',truncation=True,return_tensors='pt').input_ids.cuda())[0]
    def render(a):
        x=torch.from_numpy(a.copy()).cuda().permute(2,0,1)[None].half()/127.5-1
        z=vae.encode(x).latent_dist.sample()*vae.config.scaling_factor
        pred=unet(z,ts,encoder_hidden_states=cond).sample
        clean=scheduler.step(pred,ts,z).prev_sample
        return (vae.decode(clean/vae.config.scaling_factor).sample[0].float().clamp(-1,1).permute(1,2,0).cpu().numpy()+1)*127.5
    size=768;name='OSEDiff'
    def layer_renderer(description):
        tokens=tok(description,max_length=77,padding='max_length',truncation=True,return_tensors='pt')
        conditioning=enc(tokens.input_ids.cuda())[0]
        def tile(x):
            z=vae.encode((x*2-1).half()).latent_dist.sample()*vae.config.scaling_factor
            pred=unet(z,ts,encoder_hidden_states=conditioning).sample
            clean=scheduler.step(pred,ts,z).prev_sample
            return vae.decode(clean/vae.config.scaling_factor).sample.float().clamp_(-1,1).add_(1).mul_(.5)
        return tile
else:
    cn=model(ControlNetModel,'../control')
    enc2=model(CLIPTextModelWithProjection,'text_encoder_2')
    tok2=CLIPTokenizer.from_pretrained(base/'tokenizer_2')
    pipe=StableDiffusionXLControlNetImg2ImgPipeline(
        vae=vae.float(),text_encoder=enc,text_encoder_2=enc2,tokenizer=tok,tokenizer_2=tok2,
        unet=unet,controlnet=cn,scheduler=EulerDiscreteScheduler.from_pretrained(base/'scheduler'),
        add_watermarker=False)
    pipe.set_progress_bar_config(disable=True)
    size=768 if v81 else 1024
    name='SDXL'
    def layer_renderer(description):
        negative='painting, landscape, planet, flowers, text, watermark, galaxy spiral, lens flare, cartoon, large stars, faces'
        if v81:
            negative+=', stars, star clusters, point sources, grain, halos'
        # Keep both text encoders off the GPU while denoising the tiles.
        embeds=pipe.encode_prompt(prompt=description,negative_prompt=negative,device=torch.device('cpu'))
        pos,neg,pooled,neg_pooled=(e.cuda() for e in embeds)
        unet.cuda();cn.cuda();vae.cuda()
        def tile(x):
            a=x[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()
            gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
            if v81:
                # Lift faint gradients for edge detection only, not the image itself.
                gray=cv2.convertScaleAbs(gray,alpha=4)
            edge=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),12,32)
            return pipe(prompt_embeds=pos,negative_prompt_embeds=neg,pooled_prompt_embeds=pooled,
                        negative_pooled_prompt_embeds=neg_pooled,image=x,control_image=Image.fromarray(edge).convert('RGB'),
                        height=size,width=size,strength=.32,num_inference_steps=25,guidance_scale=4.5,
                        controlnet_conditioning_scale=.8,generator=torch.Generator('cuda').manual_seed(2237),
                        output_type='pt').images.float()
        return tile
    if not v81:
        xl_tile=layer_renderer(prompt)
        def render(a):
            x=torch.from_numpy(a.copy()).cuda().permute(2,0,1)[None].float()/255
            return xl_tile(x)[0].permute(1,2,0).cpu().numpy()*255
window=np.hanning(size).astype('float32').clip(.001);mask=np.outer(window,window)[:,:,None]
def grid(n):return np.linspace(0,n-size,int(np.ceil((n-size)/(size-192)))+1,dtype=int)
def process(src,dst,layered=False):
    torch.manual_seed(2237)
    a=cv2.imread(str(src),-1)
    h,w=np.array(a.shape[:2])*2
    def up(v):return cv2.resize(v,(w,h),interpolation=cv2.INTER_CUBIC)
    if layered:
        sys.path.insert(0,str(root.parents[1]))
        from astrophotonet.decomposition import decompose
        rgb=a[:,:,::-1].astype(np.float32)/65535
        layers=decompose(rgb)
        diffuse=rgb-layers['stars']
        protect=np.maximum(layers['star_mask'],np.clip(layers['stars'].max(2)/.035,0,1))
        del layers
        ref=up(diffuse).clip(0,1)*255
    else:
        ref=up(a[:,:,::-1]).astype(np.float32)/257
    img=ref.round().astype('uint8');out=np.zeros_like(ref);cnt=np.zeros((h,w,1),np.float32)
    for y in grid(h):
        for x in grid(w):
            sl=np.s_[y:y+size,x:x+size];v=render(img[sl]);assert np.isfinite(v).all();out[sl]+=mask*v;cnt[sl]+=mask
    out/=cnt
    if mode=='sd':
        out=(out-out.mean((0,1)))*(ref.std((0,1))/out.std((0,1)))+ref.mean((0,1))
    if layered:
        out=np.clip(out/255,0,1).astype(np.float32)
        out-=decompose(out)['stars']
        delta=out-ref/255
        lock=up(cv2.dilate(protect,np.ones((3,3),np.uint8))).clip(0,1)
        lock[lock>.95]=1
        base=up(rgb).clip(0,1)
        result=base+delta*(1-lock[:,:,None])
        locked=lock==1
        assert locked.any() and np.array_equal(result[locked],base[locked])
        print('locked pixels',locked.sum(),'max core difference',np.max(np.abs(result[locked]-base[locked])))
        assert cv2.imwrite(str(dst),np.clip(result[:,:,::-1]*65535,0,65535).round().astype('uint16'))
    else:
        assert cv2.imwrite(str(dst),np.clip(out[:,:,::-1],0,255).round().astype('uint8'))
    print(dst,w,h,flush=True)
if three_layer:
    from astrophotonet.denoise import load_denoiser,predict_png
    from astrophotonet.decomposition import _star_mask, _compact_excess, _diffuse
    from astrophotonet.images import write_finished, LUMA
    def compact(image):
        mask=_star_mask(cv2.transform(image,np.array([LUMA],np.float32)))
        # Keep the extended PSF fitter from claiming bright nebula cores.
        local=cv2.morphologyEx(image,cv2.MORPH_OPEN,np.ones((25,25),np.uint8))
        return np.minimum(_compact_excess(image,mask),np.maximum(image-local,0))
    import torch.nn.functional as F
    src=Path(sys.argv[3])
    folder=root.parent/'three-layer'/src.parent.name.split()[0]
    if v8:
        folder=root.parent/('v8.1' if v81 else 'v8')/src.parent.name/src.stem
    folder.mkdir(parents=True,exist_ok=True)
    report('load',started)
    started=stamp()
    if strong:
        from strong_nebula import generate
        generate(folder,torch,F,write_finished,compact,layer_renderer,mask,grid,sys.argv[4])
        report('strong nebula and composite',started)
        sys.exit()
    device=torch.device('cuda')
    if v8:
        model=load_denoiser(root.parent/'v71-55x30/best.pt',device,'v7.1')
        backbone=model.backbone
        isp=model.isp
        del model
    else:
        backbone=load_denoiser(root.parents[1]/'models/v6-nebula-55-epoch8.pt',device,'v6')
    print(torch.cuda.get_device_name(),next(backbone.parameters()).device,next(unet.parameters()).device,next(vae.parameters()).device)
    rgb=predict_png(backbone,src,device,512,96)
    del backbone
    report('V6.5',started)
    started=stamp()
    stellar=compact(rgb)
    diffuse=rgb-stellar
    bg,_,retained=_diffuse(diffuse)
    shape=rgb.shape[1::-1]
    nebula=np.maximum(diffuse-cv2.resize(bg,shape),0)*(1-cv2.resize(retained,shape)[:,:,None])
    layers=dict(stars=stellar,nebula=nebula,sky=diffuse-nebula)
    diffuse=layers['nebula']+layers['sky']
    assert np.allclose(layers['stars']+diffuse,rgb,atol=2e-7,rtol=0)
    report('decompose',started)
    started=stamp()
    for key in ('stars','nebula','sky'):
        write_finished(folder/(key+'.png'),layers[key])
    report('write 3 layers',started)
    if v8:
        from strong_nebula import generate
        started=stamp()
        generate(folder,torch,F,write_finished,compact,layer_renderer,mask,grid,sys.argv[4],layers=layers,isp=isp)
        report(name+' dual generation and merge',started)
        sys.exit()
    started=stamp()
    def upload(a):
        return torch.from_numpy(a).to(device).permute(2,0,1)[None]
    def double(a):
        return F.interpolate(upload(a),scale_factor=2,mode='bicubic',align_corners=False).clamp_(0,1)
    stars=double(layers['stars'])
    ref=double(diffuse)
    del layers,diffuse
    h,w=ref.shape[-2:]
    prompt=sys.argv[4]+', starless nebula, diffuse light, subtle dust filaments, smooth dark sky, deep space astrophotography'
    cond=enc(tok(prompt,max_length=77,padding='max_length',truncation=True,return_tensors='pt').input_ids.cuda())[0]
    window_gpu=torch.from_numpy(mask).cuda().permute(2,0,1)[None]
    out=torch.zeros_like(ref)
    counts=torch.zeros_like(ref[:,:1])
    torch.manual_seed(2237)
    for y in grid(h):
        for x in grid(w):
            sl=(...,slice(y,y+size),slice(x,x+size))
            z=vae.encode((ref[sl]*2-1).half()).latent_dist.sample()*vae.config.scaling_factor
            pred=unet(z,ts,encoder_hidden_states=cond).sample
            clean=scheduler.step(pred,ts,z).prev_sample
            v=vae.decode(clean/vae.config.scaling_factor).sample.float().clamp_(-1,1).add_(1).mul_(.5)
            out[sl].addcmul_(window_gpu,v)
            counts[sl]+=window_gpu
    out/=counts
    std,mean=torch.std_mean(out,dim=(2,3),keepdim=True)
    target_std,target_mean=torch.std_mean(ref,dim=(2,3),keepdim=True)
    out.sub_(mean).mul_(target_std/std).add_(target_mean).clamp_(0,1)
    assert torch.isfinite(out).all()
    report('CUDA SR and stitching',started)
    print('peak allocated GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
    started=stamp()
    generated=compact(out[0].permute(1,2,0).contiguous().cpu().numpy())
    out-=upload(generated)
    report('remove generated point sources',started)
    started=stamp()
    result=(out+stars).clamp_(0,1)
    write_finished(folder/'merged.png',result[0].permute(1,2,0).contiguous().cpu().numpy())
    report('merge and save',started)
elif len(sys.argv)==2:
    process(root.parent/'rosette-model-comparison/V7.2.png',root/(name+'.png'))
else:
    gallery=root.parent/'osediff-gallery'
    layered=sys.argv[2]=='--layered'
    if layered:
        prompt='starless Rosette nebula, diffuse red gas, fine dark dust lanes, subtle hydrogen filaments, smooth deep sky background'
        cond=enc(tok(prompt,max_length=77,padding='max_length',truncation=True,return_tensors='pt').input_ids.cuda())[0]
        process(root.parent/'rosette-model-comparison/V7.2.png',gallery/'Rosette-layered.png',True)
    for target in sys.argv[3 if layered else 2:]:
        prompt='deep space astrophotography, '+{'B33':'Horsehead and Flame nebula, dark dust lanes against red emission gas','M42':'Orion nebula, luminous pink gas, dark dust filaments, bright core','M45':'Pleiades star cluster, faint blue reflection nebula, fine wisps of dust','M33':'Triangulum spiral galaxy, delicate spiral arms, luminous galactic core'}[target]+', tiny stars, dark sky, long exposure, sharp detail'
        if layered:prompt=prompt.replace('tiny stars','starless diffuse light, smooth background').replace('Pleiades star cluster','Pleiades')
        cond=enc(tok(prompt,max_length=77,padding='max_length',truncation=True,return_tensors='pt').input_ids.cuda())[0]
        process(gallery/(target+'-base.png'),gallery/(target+('-layered.png' if layered else '-2x.png')),layered)
