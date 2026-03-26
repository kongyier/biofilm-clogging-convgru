import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
from encoder import Encoder
from decoder import Decoder
from model import ED
import argparse
from loaddataset import biofilm_dataset
import torch
from torch import nn
import numpy as np
from sklearn.metrics import r2_score
import matplotlib as mpl
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt
from collections import OrderedDict
from ConvRNN import CGRU_cell, CLSTM_cell
from skimage.metrics import structural_similarity as ssim

# 参数解析
parser = argparse.ArgumentParser()
parser.add_argument('-clstm', '--convlstm', help='use convlstm', action='store_true')
parser.add_argument('-cgru', '--convgru', help='use convgru', action='store_true')
parser.add_argument('-frames_input', default=3, type=int)
parser.add_argument('-frames_output', default=1, type=int)
parser.add_argument('-width', default=432, type=int)
parser.add_argument('-height', default=180, type=int)
args = parser.parse_args()

TIMESTAMP = "2026-03-27-convgru"
save_dir = './results/' + TIMESTAMP
data_path = './biofilm_deal/'
images_dir = './images/' + TIMESTAMP

# 模型结构定义 (保持不变)
convlstm_encoder_params = [
    [OrderedDict({'conv1_leaky_1': [2, 16, 3, 1, 1]}), OrderedDict({'conv2_leaky_1': [64, 64, 3, 2, 1]}), OrderedDict({'conv3_leaky_1': [96, 96, 3, 2, 1]})],
    [CLSTM_cell(shape=(args.height, args.width), input_channels=16, filter_size=5, num_features=64),
     CLSTM_cell(shape=(args.height // 2, args.width // 2), input_channels=64, filter_size=5, num_features=96),
     CLSTM_cell(shape=(args.height // 4, args.width // 4), input_channels=96, filter_size=5, num_features=96)]
]
convlstm_decoder_params = [
    [OrderedDict({'deconv1_leaky_1': [96, 96, 4, 2, 1]}), OrderedDict({'deconv2_leaky_1': [96, 96, 4, 2, 1]}),
     OrderedDict({'conv3_leaky_1': [64, 16, 3, 1, 1], 'conv4_leaky_1': [16, 2, 1, 1, 0]})],
    [CLSTM_cell(shape=(args.height // 4, args.width // 4), input_channels=96, filter_size=5, num_features=96),
     CLSTM_cell(shape=(args.height // 2, args.width // 2), input_channels=96, filter_size=5, num_features=96),
     CLSTM_cell(shape=(args.height, args.width), input_channels=96, filter_size=5, num_features=64)]
]
convgru_encoder_params = [
    [OrderedDict({'conv1_leaky_1': [2, 16, 3, 1, 1]}), OrderedDict({'conv2_leaky_1': [64, 64, 3, 2, 1]}), OrderedDict({'conv3_leaky_1': [96, 96, 3, 2, 1]})],
    [CGRU_cell(shape=(args.height, args.width), input_channels=16, filter_size=5, num_features=64),
     CGRU_cell(shape=(args.height // 2, args.width // 2), input_channels=64, filter_size=5, num_features=96),
     CGRU_cell(shape=(args.height // 4, args.width // 4), input_channels=96, filter_size=5, num_features=96)]
]
convgru_decoder_params = [
    [OrderedDict({'deconv1_leaky_1': [96, 96, 4, 2, 1]}), OrderedDict({'deconv2_leaky_1': [96, 96, 4, 2, 1]}),
     OrderedDict({'conv3_leaky_1': [64, 16, 3, 1, 1], 'conv4_leaky_1': [16, 1, 1, 1, 0]})],
    [CGRU_cell(shape=(args.height // 4, args.width // 4), input_channels=96, filter_size=5, num_features=96),
     CGRU_cell(shape=(args.height // 2, args.width // 2), input_channels=96, filter_size=5, num_features=96),
     CGRU_cell(shape=(args.height, args.width), input_channels=96, filter_size=5, num_features=64)]
]

if args.convlstm:
    encoder_params, decoder_params = convlstm_encoder_params, convlstm_decoder_params
else:
    encoder_params, decoder_params = convgru_encoder_params, convgru_decoder_params

# 加载模型
encoder = Encoder(encoder_params[0], encoder_params[1]).cuda()
decoder = Decoder(decoder_params[0], decoder_params[1]).cuda()
net = ED(encoder, decoder)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if torch.cuda.device_count() > 1:
    net = nn.DataParallel(net)
net.to(device)

# 辅助工具函数
def add_right_cax(ax, pad, width):
    axpos = ax.get_position()
    caxpos = mpl.transforms.Bbox.from_extents(axpos.x1 + pad, axpos.y0, axpos.x1 + pad + width, axpos.y1)
    return ax.figure.add_axes(caxpos)

def get_transformed_extent():
    # 坐标转化逻辑：(旧x: 9.6890, 旧y: 2.2454) -> (新x: 2.6, 新y: 1.8729)
    dx = 2.81 - 9.65
    dy = 1.92 - 2.28
    pixel_to_mm = 0.00366
    x_min = (1872 * pixel_to_mm) + dx
    x_max = ((1320 + 1872) * pixel_to_mm) + dx
    y_min = (96 * pixel_to_mm) + dy
    y_max = ((96 + 550) * pixel_to_mm) + dy
    return [x_min, x_max, y_max, y_min] # [left, right, bottom, top]

# 1. 绘制 Reference 与 Prediction 对比图
def plot_biofilm_comparison(label, pred, path, index):
    plt.rc('font', family='Arial', size=12)
    plt.rc('mathtext', fontset='stix')
    
    ssim_value = ssim(label, pred, data_range=1.0)
    r2_val = r2_score(label.reshape(-1), pred.reshape(-1))
    extent = get_transformed_extent()

    fig, ax = plt.subplots(1, 2, figsize=(14, 5), dpi=300, sharex=True, sharey=True)
    cmap_well = plt.cm.Greys_r

    ax[0].imshow(label, cmap=cmap_well, vmin=0, vmax=1, extent=extent)
    ax[0].set_title('(a) Reference', fontsize=14)
    
    im = ax[1].imshow(pred, cmap=cmap_well, vmin=0, vmax=1, extent=extent)
    ax[1].set_title(f'(b) Prediction\nSSIM: {ssim_value:.3f}  R$^2$: {r2_val:.3f}', fontsize=14)

    formatter = mpl.ticker.FormatStrFormatter('%.1f')
    for a in ax:
        a.xaxis.set_major_formatter(formatter)
        a.yaxis.set_major_formatter(formatter)
        a.set_xlabel('X (mm)')
    ax[0].set_ylabel('Y (mm)')

    cax = add_right_cax(ax[1], pad=0.02, width=0.02)
    fig.colorbar(im, cax=cax, ticks=mpl.ticker.MultipleLocator(0.2))

    plt.savefig(f"{path}/{index}.png", bbox_inches='tight')
    plt.close()

# 2. 独立绘制误差分布图 (高对比度彩色方案)
def plot_error_map(label, pred, path, index):
    plt.rc('font', family='Arial', size=12)
    extent = get_transformed_extent()
    
    # 计算误差绝对值
    error_map = np.abs(pred - label)
    
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    
    # 修改点 1：将 cmap 换成 'inferno' (从黑到紫到橘到黄)，对比度极高
    # 修改点 2：根据您的图片，大部分误差很小，建议将 vmax 从 0.3 下调至 0.15，让细微误差“显现”出来
    im = ax.imshow(error_map, cmap='inferno', vmin=0, vmax=0.15, extent=extent)
    
    ax.set_title('Absolute Prediction Error (|Pred - Ref|)', fontsize=14, fontweight='bold')
    
    # 坐标轴格式化
    formatter = mpl.ticker.FormatStrFormatter('%.1f')
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')

    # 添加颜色条并设置标签
    cax = add_right_cax(ax, pad=0.02, width=0.02)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label('Absolute Error', fontsize=10)

    plt.savefig(f"{path}/{index}_error.png", bbox_inches='tight')
    plt.close()
    
def save_grayscale_image(image, path, index):
    if isinstance(image, torch.Tensor): image = image.cpu().numpy()
    if image.ndim == 3: image = image.squeeze()
    fig = plt.figure(figsize=(13.2, 5.5), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    ax.imshow(image, cmap='gray', vmin=0, vmax=1, origin='upper')
    plt.savefig(f"{path}/{index}_raw.png", bbox_inches='tight', pad_inches=0)
    plt.close()

# 加载模型参数
model_info = torch.load(save_dir + '/' + 'checkpoint_33_0.000036.pth.tar')
net.load_state_dict(model_info['state_dict'])

# 加载数据
testFolder = biofilm_dataset(
    is_train=False,
    path=data_path,
    n_frames_input=args.frames_input,
    n_frames_output=args.frames_output,
    width=args.width,
    height=args.height,
    subset='3'
)

# 外推预测
test_start_index = 0
pre_num = 13
if not os.path.isdir(images_dir + 'extra'): os.makedirs(images_dir + 'extra')

with torch.no_grad():
    net.eval()
    
    # 初始预测
    _, targetVar, inputVar, target_flow, input_flow = testFolder.get_sample(test_start_index)
    inputs = inputVar.to(device)
    label = targetVar.to(device)
    
    inputs_flow = input_flow.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, args.height, args.width).to(device)
    fused_features = torch.cat((inputs, inputs_flow), dim=2)
    
    pred_all = net(fused_features)
    pred_fig = pred_all[:,:,0,:,:].unsqueeze(2).cpu().numpy()
    label_np = label.cpu().numpy()

    for index in range(args.frames_output):
        idx = test_start_index + args.frames_input + index
        plot_biofilm_comparison(label_np[0, index, 0, :, :], pred_fig[0, index, 0, :, :], images_dir + 'extra', idx)
        plot_error_map(label_np[0, index, 0, :, :], pred_fig[0, index, 0, :, :], images_dir + 'extra', idx)
            
    # 循环外推
    test_start_index += args.frames_output
    for i in range(int(np.round(pre_num/args.frames_output - 1))):
        _, targetVar, _, target_flow, _ = testFolder.get_sample(test_start_index)
        
        inputVar[0, 0:-args.frames_output] = inputVar[0, args.frames_output:].clone()
        inputVar[0, -args.frames_output:] = torch.from_numpy(pred_fig[0, :])
        
        inputs_img = inputVar.to(device)
        inputs_flow_current = inputs_flow.to(device)
        
        fused_features = torch.cat((inputs_img, inputs_flow_current), dim=2)
        pred_all = net(fused_features)
        pred_fig = pred_all[:,:,0,:,:].unsqueeze(2).cpu().numpy()
        label_np = targetVar.numpy()

        for index in range(args.frames_output):
            idx = test_start_index + args.frames_input + index
            plot_biofilm_comparison(label_np[0, index, 0, :, :], pred_fig[0, index, 0, :, :], images_dir + 'extra', idx)
            plot_error_map(label_np[0, index, 0, :, :], pred_fig[0, index, 0, :, :], images_dir + 'extra', idx)

        test_start_index += args.frames_output