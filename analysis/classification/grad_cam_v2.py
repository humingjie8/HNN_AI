# v2: Using GradCAM++ to generate CAMs for CNN models on different tasks/datasets.
# adjust for CNN models
import matplotlib.pyplot as plt
import torch
from torch.nn.functional import softmax, interpolate
from torchvision.io.image import read_image
from torchvision.models import resnet18
from torchvision.transforms.functional import normalize, resize, to_pil_image
import numpy as np
import sys, os, time, argparse, glob, re
from PIL import Image
import scipy.ndimage

from torchcam.methods import SmoothGradCAMpp, LayerCAM, GradCAM, GradCAMpp
from torchcam.utils import overlay_mask

import AGS_net

from arguments import get_args
from datetime import datetime

torch.set_default_tensor_type(torch.FloatTensor)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#################################################
# 注意，运行时修改配置文件中的batch_size=1


# Arguments
args = get_args()
args.batch_size = 1

# Seed
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
else:
    print('[CUDA unavailable]'); sys.exit()
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Set this to your image path if you wish to run it on your own data
# img_path = "cat.png"
args.experiment = 'r_cifar100'
args.batch_size = 1
# Args -- Experiment 确认数据集

if args.experiment == 's_cifar100':
    from dataloaders import s_cifar100 as dataloader
elif args.experiment == 'r_cifar100':
    from dataloaders import r_cifar100 as dataloader
elif args.experiment == 'r_cifar10_100':
    from dataloaders import r_cifar10_100 as dataloader
elif args.experiment == 'omniglot':
    from dataloaders import omniglot as dataloader

# Load
print('Load data...')
data, taskcla, inputsize = dataloader.get(seed=args.seed, tasknum=args.tasknum) # num_task is provided by dataloader
print('\nInput size =', inputsize, '\nTask info =', taskcla)

for t, ncla in taskcla:
    xtrain = data[t]['train']['x']
    ytrain = data[t]['train']['y']
    xvalid = data[t]['valid']['x']
    yvalid = data[t]['valid']['y']


    # 对数据进行切片操作
    data[t]['train']['x'] = xtrain[:500]
    data[t]['train']['y'] = ytrain[:500]
    data[t]['valid']['x'] = xvalid[:500]
    data[t]['valid']['y'] = yvalid[:500]

# Instantiate your model here

net = AGS_net.AGSNet_CNN(inputsize, taskcla).cuda()


# # Get your input
# img = read_image(img_path)
# # Preprocess it for your chosen model
# input_tensor = normalize(resize(img, (224, 224)) / 255., [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# Configuration: methods and corresponding weight directories can be passed at runtime.
parser = argparse.ArgumentParser()
parser.add_argument('--methods', default='BP,EWC,HNN', help='Comma-separated method names')
parser.add_argument('--weight_dirs', default='experiments\\hnn_5e6_20260110-224301_044_seed46,experiments\\hnn_5e6_20260110-230825_006_seed48,experiments\\hnn_5e6_20260111-031425_093_seed85', help='Comma-separated weight directories matching methods')
parser.add_argument('--save_root', default='result/grad_cam/compare/', help='Root folder to save CAMs')
parser.add_argument('--match_pattern', default='*_bestmodel_weight.pth', help='Glob pattern to match weight files')
parser.add_argument('--max_samples', type=int, default=None, help='Max samples per task to process (default: all)')
parser.add_argument('--viz_size', type=int, default=224, help='High-resolution size for saved original images')
parser.add_argument('--split', choices=['train','valid'], default='valid', help='Dataset split to use for CAM generation')
args2, _ = parser.parse_known_args()

methods = [m.strip() for m in args2.methods.split(',')]
weight_dirs = [p.strip() for p in args2.weight_dirs.split(',')]
save_root = args2.save_root
max_samples = args2.max_samples

if len(methods) != len(weight_dirs):
  raise ValueError('Number of methods must match number of weight_dirs')

os.makedirs(save_root, exist_ok=True)

# Helper to parse task index from filename (first integer found)
def parse_task_idx_from_name(fn):
  m = re.search(r"(\d+)", os.path.basename(fn))
  return int(m.group(1)) if m else None


def compute_manual_smooth_cam(net, cam_extractor, img_tensor, task_idx, class_idx,
                              n_samples=8, noise_sigma=0.05, blur_sigma=1.0,
                              interp_mode='bicubic', device=device, tta=False):
  """
  Compute SmoothGrad-style CAM by averaging CAMs over noisy inputs.
  img_tensor: (1,C,H,W) torch tensor (0..1)
  Returns: 2D numpy array (H,W) normalized to 0..1
  """
  cams_acc = None
  total_count = 0
  orig_H = img_tensor.shape[2]
  orig_W = img_tensor.shape[3]

  # TTA ops: identity, optionally horizontal flip
  ops = [lambda x: x]
  invs = [lambda c: c]
  from torchvision.transforms.functional import hflip
  if tta:
    ops.append(lambda x: hflip(x))
    invs.append(lambda c: np.fliplr(c))

  for op, inv in zip(ops, invs):
    img_op = op(img_tensor)
    for k in range(n_samples):
      noisy = img_op + torch.randn_like(img_op) * noise_sigma
      noisy = noisy.clamp(0.0, 1.0).to(device)

      out_noisy = net.forward(noisy)
      if isinstance(out_noisy, (list, tuple)):
        scores_noisy = out_noisy[task_idx]
      else:
        scores_noisy = out_noisy

      if not torch.is_tensor(scores_noisy):
        scores_noisy = torch.tensor(scores_noisy, device=device).float()
      else:
        scores_noisy = scores_noisy.to(device).float()
      if scores_noisy.dim() == 1:
        scores_noisy = scores_noisy.unsqueeze(0)

      #debugging info
      # print(scores_noisy.requires_grad)

      cams = cam_extractor(class_idx, scores=scores_noisy)
      cam_low = cams[0].squeeze(0).cpu().numpy()

      # inverse TTA if needed (we applied inv after accumulation)
      cam_low = inv(cam_low)

      if cams_acc is None:
        cams_acc = cam_low.astype('float32')
      else:
        cams_acc += cam_low.astype('float32')
      total_count += 1

  if total_count == 0:
    raise RuntimeError('no cams computed')

  cam_avg = cams_acc / float(total_count)

  # gaussian smoothing on low-res cam
  cam_smooth = scipy.ndimage.gaussian_filter(cam_avg, sigma=blur_sigma)

  # upsample to original image size
  cam_t = torch.from_numpy(cam_smooth).unsqueeze(0).unsqueeze(0).float().to(device)
  cam_resized_t = interpolate(cam_t, size=(orig_H, orig_W), mode=interp_mode, align_corners=False)[0,0]
  cam_resized = cam_resized_t.cpu().numpy()

  cam_resized = cam_resized - cam_resized.min()
  if cam_resized.max() > 0:
    cam_resized = cam_resized / (cam_resized.max() + 1e-8)
  return cam_resized

# For each method, iterate its weight files in learning order and generate CAMs
for method, wdir in zip(methods, weight_dirs):
  wdir = wdir or '.'
  pattern = os.path.join(wdir, args2.match_pattern)
  weight_files = glob.glob(pattern)
  if not weight_files:
    print(f'[WARN] No weight files found for method {method} in {wdir} with pattern {args2.match_pattern}')
    continue

  # Build sortable list: prefer numeric task index parsed from filename, otherwise use mtime
  sortable = []
  for wf in weight_files:
    idx = parse_task_idx_from_name(wf)
    if idx is None:
      sortable.append((None, os.path.getmtime(wf), wf))
    else:
      sortable.append((idx, 0, wf))
  sortable.sort(key=lambda x: (x[0] is None, x[0] if x[0] is not None else x[1]))
  ordered_files = [s[2] for s in sortable]

  for order_idx, weight_path in enumerate(ordered_files):
    print(f'Processing method={method} weight={weight_path}')
    weight_basename = os.path.splitext(os.path.basename(weight_path))[0]
    # target layer name used for CAM extraction and included in save path
    target_layer_name = "block1.conv2"
    # create root compare folder that includes target layer name and split label
    base_save_root = save_root.rstrip('/\\')
    split_label = args2.split
    save_root_layer = os.path.join(base_save_root + '_' + target_layer_name.replace('.', '_') + '_' + split_label)
    os.makedirs(save_root_layer, exist_ok=True)
    # create per-weight subfolder to store this weight's CAMs
    weight_save_dir = os.path.join(save_root_layer, weight_basename)
    os.makedirs(weight_save_dir, exist_ok=True)
    # Load weight into model
    state = torch.load(weight_path, map_location=device)
    net.load_state_dict(state)
    net.to(device).eval()

    # determine new task index
    parsed_idx = parse_task_idx_from_name(weight_path)
    new_task_idx = parsed_idx if parsed_idx is not None else order_idx



    for task_idx, label in [(new_task_idx, 'new'), (0, 'old')]:
      if task_idx >= len(taskcla):
        print(f'[WARN] task_idx {task_idx} out of range, skipping')
        continue

      # choose split according to CLI arg --split (train or valid)
      if args2.split == 'train':
        x_all = data[task_idx]['train']['x']
        y_all = data[task_idx]['train']['y']
      else:
        x_all = data[task_idx]['valid']['x']
        y_all = data[task_idx]['valid']['y']
      total = x_all.size(0)
      proc_n = total if max_samples is None else min(max_samples, total)
      print(f'  Generating CAMs for task {task_idx} ({label}), samples={proc_n}')

      for si in range(proc_n):
        # prepare CAM extractor for this loaded model (use GradCAMpp + manual SmoothGrad)
        cam_extractor = GradCAMpp(net, target_layer=[target_layer_name], input_shape=(3,32,32))        
        
        img_tensor = x_all[si].unsqueeze(0).to(device)

        # Forward and get scores for task
        outputs = net.forward(img_tensor)
        if isinstance(outputs, (list, tuple)):
          outputs_task = outputs[task_idx]
        else:
          outputs_task = outputs

        if not torch.is_tensor(outputs_task):
          outputs_task = torch.tensor(outputs_task, device=device).float()
        else:
          outputs_task = outputs_task.to(device).float()
        if outputs_task.dim() == 1:
          outputs_task = outputs_task.unsqueeze(0)

        class_idx = int(outputs_task.squeeze(0).argmax().item())

        # zero grads before backward
        net.zero_grad()

        #debugging info
        # pred_max = float(outputs_task.max().item())
        # pred_arg = int(outputs_task.squeeze(0).argmax().item())
        # true_label = int(y_all[si].item()) if 'y_all' in locals() else None
        # print(f'[DBG] method={method} weight={weight_basename} task={label} si={si} pred_class={pred_arg} pred_max={pred_max:.4f} true_label={true_label}')

        # compute manual SmoothGrad using GradCAMpp
        cam_resized = compute_manual_smooth_cam(net, cam_extractor, img_tensor, task_idx, class_idx,
                                               n_samples=8, noise_sigma=0.05, blur_sigma=1.0,
                                               interp_mode='bicubic', device=device, tta=False)

        # convert image to PIL
        image = img_tensor[0].squeeze(0)
        min_val = image.min()
        max_val = image.max()
        normalized_img = (image - min_val) / (max_val - min_val + 1e-8)
        pil_img = Image.fromarray((normalized_img.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8'))

        # Save a high-resolution original image named sample_XXXX_orig.png
        try:
          viz_size = int(args2.viz_size)
        except Exception:
          viz_size = 224
        pil_img_high = pil_img.resize((viz_size, viz_size), resample=Image.BICUBIC)
        orig_fname = f'sample_{si:04d}_{label}_orig.png'
        orig_fpath = os.path.join(weight_save_dir, orig_fname)
        pil_img_high.save(orig_fpath)

        # overlay CAM on original (kept for compatibility)
        result = overlay_mask(pil_img, to_pil_image(torch.from_numpy(cam_resized), mode='F'), alpha=0.5)

        fname = f'sample_{si:04d}_task_{label}_from_{weight_basename}_method_{method}.png'
        fpath = os.path.join(weight_save_dir, fname)
        result.save(fpath)

        # remove hooks after finishing all samples for this weight
        cam_extractor.remove_hooks()
