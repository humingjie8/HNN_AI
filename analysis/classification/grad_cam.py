# All imports
import matplotlib.pyplot as plt
import torch
from torch.nn.functional import softmax, interpolate
from torchvision.io.image import read_image
from torchvision.models import resnet18
from torchvision.transforms.functional import normalize, resize, to_pil_image
import numpy as np
import sys, os, time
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
# model = resnet18(pretrained=True).eval()

if 'af' in args.approach :
    net = AGS_net.AGSNet(inputsize, taskcla).cuda()
    net_emp = AGS_net.AGSNet(inputsize, taskcla).cuda()
else:
  # net = conv_net.AlexNet(inputsize, taskcla).cuda()
  net = AGS_net.AGSNet(inputsize, taskcla).cuda()


# # Get your input
# img = read_image(img_path)
# # Preprocess it for your chosen model
# input_tensor = normalize(resize(img, (224, 224)) / 255., [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
vo2_save_floder = 'result/grad_cam/vo2/'
emp_save_floder = 'result/grad_cam/emp/'
model_folder = 'result/2024-05-24-2/'
# Get data 
tar_task = 0

for i in range(9):
  tar_task += 1
  vo2_model_path = model_folder+str(tar_task)+'_bestmodel_weight.pth'
  emp_model_path = model_folder+str(tar_task)+'_79_emp_model_weight.pth'

  for t, ncla in taskcla:
    if t <= tar_task:
      print('start')
      xtrain = data[t]['train']['x'].cuda()
      xvalid = data[t]['valid']['x'].cuda()

      ytrain = data[t]['train']['y'].cuda()
      yvalid = data[t]['valid']['y'].cuda()
      task = t
      x = xtrain
      y = ytrain

      r=np.arange(x.size(0))
      # np.random.shuffle(r)
      r=torch.LongTensor(r).cuda()

      # Loop batches
      for i in range(0,len(r),args.batch_size):
          vo2_model_state_dict = torch.load(vo2_model_path)
          net.load_state_dict(vo2_model_state_dict)
          net.train()

          emp_model_state_dict = torch.load(emp_model_path)
          net_emp.load_state_dict(emp_model_state_dict)
          net_emp.train()

          #确定提取的网络层
          cam_extractor_vo2 = GradCAMpp(net, target_layer=["neuron1"], input_shape=(3,32,32))  
          cam_extractor_emp = GradCAMpp(net_emp, target_layer=["neuron1"], input_shape=(3,32,32))

          if i > 1000:
            break
          
          if i + args.batch_size > len(r):
              # 如果剩余数据不足一个batch，跳过这些数据
              continue
          
          b = r[i:i+args.batch_size]
          # print('num_b:',len(b))

          images=x[b].cuda()
          targets=y[b].cuda()

          # Forward current model
          spike_num_img_vo2 = torch.zeros(len(b), ncla).cuda()
          spike_num_img_emp = torch.zeros(len(b), ncla).cuda()
          for time in range(args.T_sim):
              outputs_vo2 = net.forward(images)[t]
              spike_num_img_vo2 += outputs_vo2  

              outputs_emp = net_emp.forward(images)[t]
              spike_num_img_emp += outputs_emp        
          spike_rate_vo2 = spike_num_img_vo2/args.T_sim
          spike_rate_emp = spike_num_img_emp/args.T_sim

          out_vo2 = spike_rate_vo2
          out_emp = spike_rate_emp
          # Retrieve the CAM by passing the class index and the model output
          cams_vo2 = cam_extractor_vo2(out_vo2.squeeze(0).argmax().item(), out_vo2)
          cams_emp = cam_extractor_emp(out_emp.squeeze(0).argmax().item(), out_emp)
          # 取出单张图片并去掉批次维度
          image = images[0].squeeze(0)
          # 先归一化到0和1之间
          min_val = image.min()
          max_val = image.max()
          normalized_img = (image - min_val) / (max_val - min_val)


          # 转换为PIL Image格式 (假设像素值在[0,1])
          pil_img = Image.fromarray((normalized_img.permute(1, 2, 0).cpu().numpy() * 255).astype('uint8'))

          # # Overlayed on the image
          for name, cam in zip(cam_extractor_vo2.target_names, cams_vo2):
            result_vo2 = overlay_mask(pil_img, to_pil_image(cam.squeeze(0), mode='F'), alpha=0.5)

          for name, cam in zip(cam_extractor_emp.target_names, cams_emp):
            result_emp = overlay_mask(pil_img, to_pil_image(cam.squeeze(0), mode='F'), alpha=0.5)


          vo2_img_name = f'vo2_image_{tar_task,t,i}.png'
          vo2_save_path = vo2_save_floder+vo2_img_name
          result_vo2.save(vo2_save_path)

          emp_img_name = f'emp_image_{tar_task,t,i}.png'
          emp_save_path = emp_save_floder+emp_img_name
          result_emp.save(emp_save_path)

          # Once you're finished, clear the hooks on your model
          cam_extractor_vo2.remove_hooks()   
          cam_extractor_emp.remove_hooks() 

          with torch.no_grad():
            net.reset_()    # reset the neuron voltage every batch, to ensure independency between batchs
            net.quant_()    # quantize the weights after weight update

            net_emp.reset_()    # reset the neuron voltage every batch, to ensure independency between batchs
            net_emp.quant_()
