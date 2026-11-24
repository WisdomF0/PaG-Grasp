"""Offline frozen Florence-2 and DINOv2 extraction. Run with CUDA for useful speed."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor


def canvas(image, size=448):
    w, h = image.size
    scale = min(size/w, size/h)
    nw, nh = round(w*scale), round(h*scale)
    left, top = (size-nw)//2, (size-nh)//2
    result = Image.new('RGB', (size,size), (0,0,0))
    result.paste(image.resize((nw,nh)), (left,top))
    return result, (scale,left,top)


def extract(args):
    device = torch.device(args.device)
    florence = AutoModelForCausalLM.from_pretrained('microsoft/Florence-2-large-ft', trust_remote_code=True,
                                         torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32,
                                         local_files_only=True).eval().to(device)
    fp = AutoProcessor.from_pretrained('microsoft/Florence-2-large-ft', trust_remote_code=True, local_files_only=True)
    dino = AutoModel.from_pretrained('facebook/dinov2-small', local_files_only=True).eval().to(device)
    dp = AutoProcessor.from_pretrained('facebook/dinov2-small', local_files_only=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in Path(args.manifest).read_text().splitlines()]
    for i,row in enumerate(rows):
        key, scene = row['key'], row['scene_id']
        target = output / (key+'.pt')
        if target.exists():
            continue
        image = Image.open(Path(args.root)/'grasp-anything/image'/(scene+'.jpg')).convert('RGB')
        image, transform = canvas(image)
        dinopath = output/(scene+'.dino.pt')
        with torch.inference_mode():
            if not dinopath.exists():
                dinput = dp(images=image, return_tensors='pt', do_resize=False, do_center_crop=False)
                patches = dino(**{k:v.to(device) for k,v in dinput.items()}).last_hidden_state[:,1:]
                assert patches.shape[1:] == (1024,384), patches.shape
                torch.save(patches.reshape(1,32,32,384).permute(0,3,1,2).half().cpu()[0], dinopath)
            # Florence phrase grounding uses the prompt itself, without GT rewriting.
            phrase = row['prompt'].strip().rstrip('.')
            prompt = '<CAPTION_TO_PHRASE_GROUNDING>' + phrase
            finput = fp(text=prompt, images=image, return_tensors='pt')
            finput = {k:(v.to(device=device, dtype=next(florence.parameters()).dtype) if k == 'pixel_values' else v.to(device)) for k,v in finput.items()}
            image_features = florence._encode_image(finput['pixel_values'])
            token_features = florence.get_input_embeddings()(finput['input_ids'])
            merged, attn = florence._merge_input_ids_with_image_features(image_features, token_features)
            states = florence.get_encoder()(inputs_embeds=merged, attention_mask=attn, return_dict=True).last_hidden_state.float()
            z = states.mean(1)[0].half().cpu()
            ids = florence.generate(**finput, max_new_tokens=128, num_beams=1)
            answer = fp.batch_decode(ids, skip_special_tokens=False)[0]
            parsed = fp.post_process_generation(answer, task='<CAPTION_TO_PHRASE_GROUNDING>', image_size=(448,448))
            boxes = parsed.get('<CAPTION_TO_PHRASE_GROUNDING>',{}).get('bboxes',[])
            box = torch.tensor(boxes[0] if boxes else [-1.,-1.,-1.,-1.])
        torch.save({'z':z, 'box':box, 'transform':transform, 'answer':answer}, target)
        if (i+1)%10 == 0: print(i+1, '/', len(rows), flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='/home/fyh/data')
    p.add_argument('--manifest',default='runs/manifest.jsonl')
    p.add_argument('--output',default='runs/features')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    extract(p.parse_args())
