"""RGB and text inference for D-PaG-Grasp; no depth model or depth input."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor

from d_pag_grasp.model import DPaGGrasp, decode_top1
from pag_grasp.features import canvas


class DPaGPredictor:
    def __init__(self, checkpoint, device='cuda'):
        self.device=torch.device(device)
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model=DPaGGrasp(z_dim=ck['z_dim'],dynamic=ck['dynamic'],init_wh=ck['init_wh']).to(self.device).eval()
        self.model.load_state_dict(ck['model'])
        if any('depth' in key for key in ck['model']):
            raise ValueError('Inference checkpoint must contain no depth head')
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
        """Return (x,y,w,h,theta_radians,score) in original-image coordinates."""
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
        image_features=self.florence._encode_image(finput['pixel_values'])
        token_features=self.florence.get_input_embeddings()(finput['input_ids'])
        merged,attention=self.florence._merge_input_ids_with_image_features(image_features,token_features)
        states=self.florence.get_encoder()(inputs_embeds=merged,attention_mask=attention,return_dict=True).last_hidden_state.float()
        z=states.mean(1)
        ids=self.florence.generate(**finput,max_new_tokens=128,num_beams=1)
        answer=self.florence_processor.batch_decode(ids,skip_special_tokens=False)[0]
        grounded=self.florence_processor.post_process_generation(answer,task=task,image_size=(448,448))
        boxes=grounded.get(task,{}).get('bboxes',[])
        box=torch.tensor(boxes[0] if boxes else [-1.,-1.,-1.,-1.],device=self.device).unsqueeze(0)
        output=self.model(patch,z,box)
        return tuple(float(v) for v in decode_top1(output,transform=transform)[0])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--image',required=True)
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    predictor=DPaGPredictor(args.checkpoint,args.device)
    print(predictor.predict(Image.open(Path(args.image)).convert('RGB'),args.prompt))
