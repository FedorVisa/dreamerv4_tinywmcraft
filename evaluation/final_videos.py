"""Render independent replay and original first-draw decodes, then count decoded frames."""
import shutil
import subprocess
import sys
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from evaluation.final_protocol import NAMES,ROOT,SMOKE,sha,dump,locked

def binary(name):
    exe=shutil.which(name) or shutil.which(name+'.exe')
    if not exe:
        raise FileNotFoundError(name)
    return exe

def font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf',size)
    except OSError:
        return ImageFont.load_default(size=size)

INK='#10243a'
COLORS=['#91b5d5','#55d7c6','#ffc477']
def frame(world,tracks,t,title):
    canvas=Image.new('RGB',(410*len(tracks),534),INK)
    draw=ImageDraw.Draw(canvas)
    draw.text((16,12),title,fill='white',font=font(19))
    draw.text((16,39),f'World {world}    /    Step {t}',fill='#b9ccdc',font=font(17))
    for j,(label,a,color) in enumerate(tracks):
        left=410*j+16
        n=len(a['reward'])
        step=min(t,n)
        draw.text((left,70),label,fill=color,font=font(19))
        canvas.paste(Image.fromarray(a['rgb'][step]).resize((378,378),Image.Resampling.NEAREST),(left,101))
        action='reset' if not step else 'action '+str(a['action'][step-1])
        status='  TERMINAL' if step==n and a['done'][-1] else ''
        total=a['reward'][:step].sum(dtype=float)
        draw.text((left,493),f'{action}    Return {total:.2f}{status}',fill=color,font=font(17))
    return canvas

def render(out,world,stem,tracks,title,steps,gif=False):
    path=out/(stem+'.mp4')
    cmd=[binary('ffmpeg'),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',
         f'{410*len(tracks)}x534','-r','10','-i','-','-an','-c:v','libx264','-crf','17',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    previews=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for t in range(steps+1):
            img=frame(world,tracks,t,title)
            proc.stdin.write(img.tobytes())
            if gif and t%2==0 and t<=80:
                previews.append(img.resize((img.width//2,267),Image.Resampling.LANCZOS))
        proc.stdin.close()
        assert proc.wait()==0
    if gif:
        previews[0].save(path.with_suffix('.gif'),save_all=True,append_images=previews[1:],duration=200,loop=0)
        with Image.open(path.with_suffix('.gif')) as im:
            assert im.n_frames==len(previews)
    info=json.loads(subprocess.check_output([binary('ffprobe'),'-v','error','-count_frames','-show_entries',
        'stream=codec_name,nb_read_frames,width,height','-of','json',str(path)]))['streams'][0]
    assert int(info['nb_read_frames'])==steps+1 and info['codec_name']=='h264'
    return dict(info,sha256=sha(path),world=world,title=title,tracks=[x[0] for x in tracks])

def run(smoke=False):
    root=SMOKE if smoke else ROOT
    if not smoke:
        locked()
    out=root/'video' if smoke else Path('videos/final')
    out.mkdir(parents=True,exist_ok=True)
    records={}
    tracks=[]
    for i,name in enumerate(NAMES[:3]):
        with np.load(root/'replay'/f'{name}.npz') as z:
            a=dict(z)
        world=int(a['world'])
        length=len(a['action'])
        with np.load(root/'native'/name/'0000.npz') as z:
            assert world==z['worlds'][0] and length==z['length'][0]
            for k in ['action','reward','done']:
                np.testing.assert_array_equal(a[k],z[k][:length,0])
        real=('Real   /   '+name,a,COLORS[i])
        tracks.append(real)
        stem=name+'-real'
        records[stem]=render(out,world,stem,[real],'Craftax Classic',length)
        for mode in ('open','closed'):
            with np.load(root/mode/name/'0000.npz') as z:
                m=dict(action=z['action'][:,0,0],reward=z['reward'][:,0,0],done=z['hit'][:,0,0],
                       rgb=np.concatenate([a['rgb'][:1],z['video_rgb']]))
                steps=min(length,int(z['active'][:,0,0].sum()))
            m={k:v[:steps+int(k=='rgb')] for k,v in m.items()}
            if mode=='open':
                np.testing.assert_array_equal(a['action'][:steps],m['action'])
            label='Same recorded actions' if mode=='open' else 'Independent policy rollout'
            stem=name+'-'+mode
            records[stem]=render(out,world,stem,[real,('Imagined   /   '+name,m,'#ffa991')],
                label+'    /    Draw 1',steps,gif=i==2 and mode=='open')
    records['matched']=render(out,world,'matched',tracks,'Matched world    /    Finished episodes held at terminal',
        max(len(a['action']) for _,a,_ in tracks),gif=True)
    dump(out/'index.json',records)
    print(len(records),'MP4 files decoded')

if __name__=='__main__':
    run('--smoke' in sys.argv)
