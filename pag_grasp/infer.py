"""Dense PaG-Grasp RGB + prompt inference, without depth or query modules."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor

from pag_grasp.features import canvas
from pag_grasp.model import PaGGraspHeads,decode_top1


class DensePredictor:
    def __init__(self,checkpoint,device='cuda'):
        self.device=torch.device(device)
        ck=torch.load(checkpoint,weights_only=True,map_location='cpu')
        self.model=PaGGraspHeads(ck['z_dim']).to(self.device).eval()
        self.model.load_state_dict(ck['model'])
        if any('depth' in name or 'query' in name for name in ck['model']):
            raise ValueError('Inference checkpoint must contain only dense model weights')
        dtype=torch.float16 if self.device.type=='cuda' else torch.float32
        self.florence=AutoModelForCausalLM.from_pretrained(
            'microsoft/Florence-2-large-ft',trust_remote_code=True,torch_dtype=dtype,
            local_files_only=True).to(self.device).eval()
        self.florence_processor=AutoProcessor.from_pretrained(
            'microsoft/Florence-2-large-ft',trust_remote_code=True,local_files_only=True)
        self.dino=AutoModel.from_pretrained('facebook/dinov2-small',local_files_only=True).to(self.device).eval()
        self.dino_processor=AutoProcessor.from_pretrained('facebook/dinov2-small',local_files_only=True)

    @torch.inference_mode()
    def predict(self,image_rgb,prompt):
        """Return (x,y,w,h,theta_radians) in source-image pixel coordinates."""
        if not isinstance(image_rgb,Image.Image):
            image_rgb=Image.fromarray(np.asarray(image_rgb).astype(np.uint8),'RGB')
        image,transform=canvas(image_rgb.convert('RGB'))
        dinput=self.dino_processor(images=image,return_tensors='pt',do_resize=False,do_center_crop=False)
        patch=self.dino(**{k:v.to(self.device) for k,v in dinput.items()}).last_hidden_state[:,1:]
        patch=patch.reshape(1,32,32,384).permute(0,3,1,2).float()
        task='<CAPTION_TO_PHRASE_GROUNDING>'
        finput=self.florence_processor(text=task+prompt.strip().rstrip('.'),images=image,return_tensors='pt')
        finput={k:(v.to(device=self.device,dtype=next(self.florence.parameters()).dtype)
                    if k=='pixel_values' else v.to(self.device)) for k,v in finput.items()}
        encoded_image=self.florence._encode_image(finput['pixel_values'])
        tokens=self.florence.get_input_embeddings()(finput['input_ids'])
        merged,attention=self.florence._merge_input_ids_with_image_features(encoded_image,tokens)
        states=self.florence.get_encoder()(inputs_embeds=merged,attention_mask=attention,return_dict=True).last_hidden_state.float()
        z=states.mean(1)
        ids=self.florence.generate(**finput,max_new_tokens=128,num_beams=1)
        answer=self.florence_processor.batch_decode(ids,skip_special_tokens=False)[0]
        grounded=self.florence_processor.post_process_generation(answer,task=task,image_size=(448,448))
        boxes=grounded.get(task,{}).get('bboxes',[])
        box=torch.tensor(boxes[0] if boxes else [-1.,-1.,-1.,-1.],device=self.device)[None]
        output=self.model(patch,z,box)
        grasp=decode_top1(output,min_wh=(20,5))[0].clone()
        scale,left,top=transform
        grasp[0]=(grasp[0]-left)/scale;grasp[1]=(grasp[1]-top)/scale
        grasp[2:4]/=scale
        return tuple(float(v) for v in grasp)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--image',required=True);p.add_argument('--prompt',required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    print(DensePredictor(args.checkpoint,args.device).predict(Image.open(Path(args.image)),args.prompt))
