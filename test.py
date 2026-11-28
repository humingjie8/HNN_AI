import os
import re
from typing import List

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from configs import get_test_parser
from data import get_loaders
from models import build_model
from utils import get_device, set_seed

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def denormalize(tensor: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    out = tensor.clone()
    for ch, m, s in zip(out, mean, std):
        ch.mul_(s).add_(m)
    return out.clamp(0.0, 1.0)


def sort_checkpoints(weights_dir: str) -> List[str]:
    """Return checkpoint paths sorted numerically by (task_id, epoch)."""
    pattern = re.compile(r'PraNet-(\d+)-(\d+)\.pth$')
    matched = []
    for fname in os.listdir(weights_dir):
        if fname.startswith('PraNet-') and fname.endswith('.pth'):
            m = pattern.match(fname)
            sort_key = (int(m.group(1)), int(m.group(2))) if m else (10**9, 10**9)
            matched.append((sort_key, os.path.join(weights_dir, fname)))
    matched.sort(key=lambda item: item[0])
    return [path for _, path in matched]


@torch.no_grad()
def run_inference(opt) -> None:
    set_seed(opt.seed)
    device = get_device(opt.device)
    print(f'[Info] Running inference on device: {device}')

    if opt.split == 'all':
        ratio_set = [1.0, 0.0, 0.0]
        loader_key = 'train_loader'
    elif opt.split == 'val':
        test_ratio = max(0.0, 1.0 - opt.train_ratio - opt.val_ratio)
        ratio_set = [opt.train_ratio, opt.val_ratio, test_ratio]
        loader_key = 'val_loader'
    else:
        test_ratio = max(0.0, 1.0 - opt.train_ratio - opt.val_ratio)
        ratio_set = [opt.train_ratio, opt.val_ratio, test_ratio]
        loader_key = 'test_loader'

    data_loaders = get_loaders(
        dataroot=opt.data_root,
        batchsize=opt.batchsize,
        trainsize=opt.testsize,
        ratio_set=ratio_set,
        num_workers=opt.num_workers,
        seed=opt.seed,
        shuffle_train=False,
        drop_last_train=False,
    )
    task_num = len(data_loaders)

    weight_files = sort_checkpoints(opt.weights_dir)
    if not weight_files:
        raise FileNotFoundError(f'No PraNet-*.pth checkpoints found in {opt.weights_dir}')
    print(f'[Info] Found {len(weight_files)} checkpoints: {[os.path.basename(p) for p in weight_files]}')

    model_name_key = 'pranet' if opt.model == 'auto' else opt.model
    for weight_file in weight_files:
        model = build_model(model_name_key, task_num=task_num)
        model.load_state_dict(torch.load(weight_file, map_location=device))
        model.to(device)
        model.eval()

        model_name = os.path.splitext(os.path.basename(weight_file))[0]
        print(f'[Info] Inference with checkpoint: {model_name}')

        for t, loaders in enumerate(data_loaders):
            task_name = loaders['name']
            loader = loaders[loader_key]

            save_path = os.path.join(opt.weights_dir, 'results', opt.method, model_name, task_name)
            for sub in ('outputs', 'masks', 'images', 'overlay'):
                os.makedirs(os.path.join(save_path, sub), exist_ok=True)

            global_counter = 0
            for images, gts in loader:
                for j in range(len(images)):
                    global_counter += 1
                    image = images[j].unsqueeze(0).to(device)
                    gt = gts[j].numpy().astype(np.float32)
                    gt = gt / (gt.max() + 1e-8)

                    if opt.model == 'pranet':
                        _, _, _, res2 = model(image)
                        res = res2[t]
                    else:
                        res = model(image)[t]

                    res = F.interpolate(res, size=gt.shape[1:], mode='bilinear', align_corners=False)
                    res = torch.sigmoid(res).cpu().numpy().squeeze()
                    res = (res - res.min()) / (res.max() - res.min() + 1e-8)

                    # Save predicted saliency map
                    Image.fromarray((res * 255).astype(np.uint8)).save(
                        os.path.join(save_path, 'outputs', f'{global_counter}.png')
                    )

                    # Save binary ground-truth mask
                    Image.fromarray((gt.squeeze() * 255).astype(np.uint8)).save(
                        os.path.join(save_path, 'masks', f'{global_counter}.png')
                    )

                    # Save original RGB image
                    img_np = denormalize(image.squeeze(0).cpu()).permute(1, 2, 0).numpy()
                    img_pil = Image.fromarray((img_np * 255).astype(np.uint8), mode='RGB')
                    img_pil.save(os.path.join(save_path, 'images', f'{global_counter}.png'))

                    # Save heatmap overlay
                    img_rgba = img_pil.convert('RGBA')
                    img_rgba.putalpha(Image.new('L', img_rgba.size, 128))

                    res_color = cv2.applyColorMap((res * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    res_color = cv2.cvtColor(res_color, cv2.COLOR_BGR2RGB)
                    res_rgba = Image.fromarray(res_color).convert('RGBA')
                    res_rgba.putalpha(Image.fromarray((res * 255).astype(np.uint8), mode='L'))

                    if img_rgba.size != res_rgba.size:
                        res_rgba = res_rgba.resize(img_rgba.size)

                    overlay_img = Image.alpha_composite(res_rgba, img_rgba)
                    overlay_img.save(os.path.join(save_path, 'overlay', f'{global_counter}.png'))


if __name__ == '__main__':
    parser = get_test_parser()
    args = parser.parse_args()
    run_inference(args)
