# v2: Using GradCAM++ to generate CAMs for CNN models on different tasks/datasets.
# modified from the change of train(main_cnnv2.py) that all methods share the same initial weights for task 0
# so the result dir is change also. so the script is also modified accordingly.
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
parser.add_argument('--weight_dirs', default='experiments\hnn_5e6_20260112-050048_029_seed29', help='Comma-separated weight directories matching methods')
parser.add_argument('--save_root', default='result/grad_cam/compare/', help='Root folder to save CAMs')
parser.add_argument('--match_pattern', default='*_bestmodel_weight.pth', help='Glob pattern to match weight files')
parser.add_argument('--max_samples', type=int, default=None, help='Max samples per task to process (default: all)')
parser.add_argument('--viz_size', type=int, default=224, help='High-resolution size for saved original images')
parser.add_argument('--split', choices=['train','valid'], default='train', help='Dataset split to use for CAM generation')
parser.add_argument('--run_dir', default='experiments\hnn_5e6_20260112-050048_029_seed29', help='If set, treat this as an experiments run directory and process its method_* subfolders')
args2, _ = parser.parse_known_args()

methods = [m.strip() for m in args2.methods.split(',')]
weight_dirs = [p.strip() for p in args2.weight_dirs.split(',')]
save_root = args2.save_root
max_samples = args2.max_samples
run_dir = args2.run_dir

if run_dir is None:
    if len(methods) != len(weight_dirs):
      raise ValueError('Number of methods must match number of weight_dirs')
    os.makedirs(save_root, exist_ok=True)
else:
    # Discover methods from run_dir method_* folders
    run_dir = run_dir.replace('\\', '/')
    if not os.path.isdir(run_dir):
        raise ValueError(f'run_dir not found: {run_dir}')
    # method folders are immediate subdirectories starting with 'method'
    method_dirs = [d for d in os.listdir(run_dir) if os.path.isdir(os.path.join(run_dir, d)) and d.lower().startswith('method')]
    method_dirs.sort()
    methods = method_dirs
    # When run_dir mode, we'll save outputs back into the method subfolders; set save_root to run_dir for compatibility
    save_root = run_dir

print(f'Using methods: {methods}')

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
for idx, method in enumerate(methods):
  if run_dir is None:
      wdir = weight_dirs[idx] if idx < len(weight_dirs) else '.'
  else:
      wdir = os.path.join(run_dir, method)
  wdir = wdir or '.'

  #debug print(f'[DBG] Processing method={method} weight_dir={wdir}')
  print(f'Processing method={method} weight_dir={wdir}')
  # search recursively so weights either placed directly under method folder
  # or inside per-weight subfolders are both found
  pattern = os.path.join(wdir, '**', args2.match_pattern)
  weight_files = glob.glob(pattern, recursive=True)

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

  print(f'  Found {len(ordered_files)} weight files for method {method}') 

  for order_idx, weight_path in enumerate(ordered_files):
    print(f'Processing method={method} weight={weight_path}')
    weight_basename = os.path.splitext(os.path.basename(weight_path))[0]
    # target layer name used for CAM extraction and included in save path
    target_layer_name = "block4.conv2"
    # determine weight_save_dir: if run_dir mode, save under run_dir/method/weight_basename, else use save_root
    if run_dir is None:
      # create root compare folder that includes target layer name and split label
      base_save_root = save_root.rstrip('/\\')
      split_label = args2.split
      save_root_layer = os.path.join(base_save_root + '_' + target_layer_name.replace('.', '_') + '_' + split_label)
      os.makedirs(save_root_layer, exist_ok=True)
      # create per-weight subfolder to store this weight's CAMs
      weight_save_dir = os.path.join(save_root_layer, weight_basename)
      os.makedirs(weight_save_dir, exist_ok=True)
    else:
      method_folder = os.path.join(run_dir, method)
      # if the weight file is already inside a subfolder under method_folder, reuse that folder
      parent_dir = os.path.dirname(weight_path)
      if os.path.normpath(parent_dir) != os.path.normpath(method_folder):
        weight_save_dir = parent_dir
        # ensure it exists (it should)
        os.makedirs(weight_save_dir, exist_ok=True)
      else:
        # otherwise create a dedicated folder for this weight under the method folder
        weight_save_dir = os.path.join(method_folder, weight_basename)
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

      # end weights loop for this method

      # continue to next method

# After processing all methods in run_dir mode, build per-sample cross-method, cross-weight comparison grids
if run_dir is not None:
  compare_dir = os.path.join(run_dir, 'visualize_cross_method')
  os.makedirs(compare_dir, exist_ok=True)

  # helper: find all weight files per method and derive a representative ordering key (task idx or mtime)
  method_weights = {}  # method -> dict(basename -> (rep_parsed_idx, rep_mtime))
  for method in methods:
    method_weights[method] = {}
    d = os.path.join(run_dir, method)
    if not os.path.isdir(d):
      continue
    pattern = os.path.join(d, '**', args2.match_pattern)
    wfiles = glob.glob(pattern, recursive=True)
    for wf in wfiles:
      b = os.path.splitext(os.path.basename(wf))[0]
      pidx = parse_task_idx_from_name(wf)
      mtime = os.path.getmtime(wf)
      if b not in method_weights[method]:
        method_weights[method][b] = (pidx, mtime)
      else:
        # keep smallest parsed idx if present, otherwise earliest mtime
        cur_pidx, cur_m = method_weights[method][b]
        if cur_pidx is None and pidx is not None:
          method_weights[method][b] = (pidx, mtime)
        elif cur_pidx is not None and pidx is not None:
          method_weights[method][b] = (min(cur_pidx, pidx), min(cur_m, mtime))

  # build global ordered weight list (union across methods) with sort key
  all_basenames = set()
  for m, bd in method_weights.items():
    all_basenames.update(bd.keys())

  basename_keys = {}
  for b in all_basenames:
    # collect parsed idxs and mtimes from available methods
    pidxs = [method_weights[m][b][0] for m in methods if b in method_weights.get(m, {}) and method_weights[m][b][0] is not None]
    mtimes = [method_weights[m][b][1] for m in methods if b in method_weights.get(m, {})]
    if pidxs:
      key = (min(pidxs), 0)
    else:
      key = (None, min(mtimes) if mtimes else 0)
    basename_keys[b] = key

  # sort basenames by parsed idx if present else by mtime
  def sort_key_bn(b):
    k = basename_keys.get(b, (None, 0))
    return (k[0] is None, k[0] if k[0] is not None else k[1])

  ordered_basenames = sorted(all_basenames, key=sort_key_bn)

  # collect sample indices for old task by scanning saved orig files under run_dir
  sample_idx_set = set()
  sample_pattern = os.path.join(run_dir, '**', 'sample_*_old_orig.png')
  for p in glob.glob(sample_pattern, recursive=True):
    m = re.search(r'sample_(\d+)_old_orig', os.path.basename(p))
    if m:
      sample_idx_set.add(int(m.group(1)))
  sample_indices = sorted(sample_idx_set)

  # fallback finder for overlay images
  def find_overlay_path(method, basename, si):
    # expected path
    want_fname = f'sample_{si:04d}_task_old_from_{basename}_method_{method}.png'
    want_path = os.path.join(run_dir, method, basename, want_fname)
    if os.path.isfile(want_path):
      return want_path
    # try direct under method (no per-weight dir)
    want_path2 = os.path.join(run_dir, method, want_fname)
    if os.path.isfile(want_path2):
      return want_path2
    # recursive fallback: look for files containing sample index and 'old'
    pattern = os.path.join(run_dir, method, '**', f'*sample_{si:04d}*old*.png')
    matches = glob.glob(pattern, recursive=True)
    if not matches:
      # looser match: any sample_{si} file
      pattern2 = os.path.join(run_dir, method, '**', f'*sample_{si:04d}*.png')
      matches = glob.glob(pattern2, recursive=True)
    if matches:
      # prefer files that mention basename and method
      for mm in matches:
        bnok = basename in os.path.basename(mm)
        mok = f'method_{method}' in os.path.basename(mm)
        if bnok and mok:
          return mm
      return matches[0]
    return None

  # prepare summary counters
  summary_rows = []

  # create placeholder generator
  from PIL import ImageDraw, ImageFont
  try:
    font = ImageFont.load_default()
  except Exception:
    font = None

  viz_size = int(args2.viz_size) if hasattr(args2, 'viz_size') else 224

  for si in sample_indices:
    manifest_rows = []
    ncols = len(ordered_basenames)
    nmethods = len(methods)
    nrows = 1 + nmethods  # first row = orig, following rows = methods
    header_h = 40
    # compute left label width from longest method name (including 'orig')
    tmp_img = Image.new('RGB', (10,10))
    tmp_draw = ImageDraw.Draw(tmp_img)
    max_label_w = 0
    for mlabel in (['orig'] + methods):
      try:
        tw, th = tmp_draw.textsize(mlabel, font=font)
      except Exception:
        tw = len(mlabel) * 8
      if tw > max_label_w:
        max_label_w = tw
    left_label_w = max(100, max_label_w + 16)
    grid_w = left_label_w + viz_size * ncols
    grid_h = header_h + viz_size * nrows
    grid_img = Image.new('RGB', (grid_w, grid_h), (255,255,255))
    draw = ImageDraw.Draw(grid_img)
    # draw a vertical separator between labels and image grid
    sep_x = left_label_w - 4
    draw.rectangle([sep_x, 0, sep_x+2, grid_h], fill=(200,200,200))

    # for each column (weight basename), place orig at row 0 then methods
    for c_idx, b in enumerate(ordered_basenames):
      # find original image for this column: search methods in order
      orig_path = None
      for method in methods:
        p1 = os.path.join(run_dir, method, b, f'sample_{si:04d}_old_orig.png')
        if os.path.isfile(p1):
          orig_path = p1
          break
        p2 = os.path.join(run_dir, method, f'sample_{si:04d}_old_orig.png')
        if os.path.isfile(p2):
          orig_path = p2
          break
      if orig_path is None:
        # recursive fallback
        patt = os.path.join(run_dir, '**', f'sample_{si:04d}_old_orig.png')
        matches = glob.glob(patt, recursive=True)
        if matches:
          orig_path = matches[0]

      if orig_path and os.path.isfile(orig_path):
        try:
          im_orig = Image.open(orig_path).convert('RGB')
          im_orig = im_orig.resize((viz_size, viz_size), resample=Image.BICUBIC)
          found_orig = 1
        except Exception:
          im_orig = Image.new('RGB', (viz_size, viz_size), (200,200,200))
          found_orig = 0
      else:
        im_orig = Image.new('RGB', (viz_size, viz_size), (230,230,230))
        dtmp = ImageDraw.Draw(im_orig)
        txt = 'ORIG_MISSING'
        w, h = dtmp.textsize(txt, font=font) if font else (0,0)
        dtmp.text(((viz_size-w)/2, (viz_size-h)/2), txt, fill=(80,80,80), font=font)
        found_orig = 0

      # paste orig at row 0 (respect left label offset)
      grid_img.paste(im_orig, (left_label_w + c_idx * viz_size, header_h + 0 * viz_size))
      manifest_rows.append({'method': 'orig', 'weight_basename': b, 'sample_idx': si, 'overlay_path': orig_path if orig_path else '', 'found': int(found_orig)})

      # now each method row
      for m_idx, method in enumerate(methods):
        p = find_overlay_path(method, b, si)
        found = p is not None
        if found:
          try:
            im = Image.open(p).convert('RGB')
            im = im.resize((viz_size, viz_size), resample=Image.BICUBIC)
          except Exception:
            im = Image.new('RGB', (viz_size, viz_size), (200,200,200))
            d = ImageDraw.Draw(im)
            txt = 'ERR'
            if font:
              d.text((10,10), txt, fill=(0,0,0), font=font)
            else:
              d.text((10,10), txt, fill=(0,0,0))
        else:
          im = Image.new('RGB', (viz_size, viz_size), (230,230,230))
          d = ImageDraw.Draw(im)
          txt = 'MISSING'
          w, h = d.textsize(txt, font=font) if font else (0,0)
          d.text(((viz_size-w)/2, (viz_size-h)/2), txt, fill=(80,80,80), font=font)

        # paste at (col, row = 1 + m_idx) with left label offset
        grid_img.paste(im, (left_label_w + c_idx * viz_size, header_h + (1 + m_idx) * viz_size))
        manifest_rows.append({'method': method, 'weight_basename': b, 'sample_idx': si, 'overlay_path': p if p else '', 'found': int(found)})

      # draw column header with basename centered (account for left label width)
      header_txt = b
      w, h = draw.textsize(header_txt, font=font) if font else (0,0)
      draw.text((left_label_w + c_idx*viz_size + (viz_size-w)/2, 6), header_txt, fill=(0,0,0), font=font)

    # draw left-side row labels (orig + methods)
    for r_idx in range(nrows):
      label = 'orig' if r_idx == 0 else methods[r_idx-1]
      try:
        lw, lh = draw.textsize(label, font=font)
      except Exception:
        lw, lh = (len(label)*8, 10)
      y = header_h + r_idx * viz_size + (viz_size - lh) / 2
      draw.text((6, y), label, fill=(0,0,0), font=font)

    # write grid image for this sample
    out_png = os.path.join(compare_dir, f'sample_{si:04d}_old_compare.png')
    grid_img.save(out_png)
    print('Saved sample compare:', out_png)

    # write manifest for this sample (now includes orig and each method per weight)
    import csv
    man_f = os.path.join(compare_dir, f'sample_{si:04d}_manifest.csv')
    with open(man_f, 'w', newline='', encoding='utf-8') as cf:
      writer = csv.DictWriter(cf, fieldnames=['method','weight_basename','sample_idx','overlay_path','found'])
      writer.writeheader()
      for r in manifest_rows:
        writer.writerow(r)

    # update summary: per method count missing across all weights for this sample
    for method in ['orig'] + methods:
      missing = sum(1 for r in manifest_rows if r['method']==method and r['found']==0)
      total = sum(1 for r in manifest_rows if r['method']==method)
      summary_rows.append({'sample_idx': si, 'method': method, 'missing': missing, 'total': total})

  # write overall summary CSV
  sum_f = os.path.join(compare_dir, 'summary_missing.csv')
  import csv
  with open(sum_f, 'w', newline='', encoding='utf-8') as sf:
    writer = csv.DictWriter(sf, fieldnames=['sample_idx','method','missing','total'])
    writer.writeheader()
    for r in summary_rows:
      writer.writerow(r)
  print('Wrote summary:', sum_f)
