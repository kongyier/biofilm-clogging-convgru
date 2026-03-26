import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
from encoder import Encoder
from decoder import Decoder
from model import ED
# from data.mm import MovingMNIST
from loaddataset import biofilm_dataset
import torch
from torch import nn
from torch.optim import lr_scheduler
import torch.optim as optim
import sys
from earlystopping import EarlyStopping
from tqdm import tqdm
import numpy as np
#from tensorboardX import SummaryWriter
# tensorboard --logdir=/public/home/yhn/ConvLSTM_biofilm/runs/2023-07-06T00-00-00 --port 8008
from collections import OrderedDict
from ConvRNN import CGRU_cell, CLSTM_cell
import argparse

TIMESTAMP = "2026-03-26-convgru"
save_dir  = './results/' + TIMESTAMP
data_path = './biofilm_deal/'
save_loss = './losses/'+ TIMESTAMP

parser = argparse.ArgumentParser()
parser.add_argument('-clstm',
                    '--convlstm',
                    help='use convlstm as base cell',
                    action='store_true')
parser.add_argument('-cgru',
                    '--convgru',
                    help='use convgru as base cell',
                    action='store_true')
parser.add_argument('--batch_size',
                    default=4,
                    type=int,
                    help='mini-batch size')
parser.add_argument('-lr', default=1e-4, type=float, help='G learning rate')
parser.add_argument('-frames_input',
                    default=3,
                    type=int,
                    help='sum of input frames')
parser.add_argument('-frames_output',
                    default=1,
                    type=int,
                    help='sum of predict frames')
parser.add_argument('-width',
                    default=432,
                    type=int,
                    help='resize the image, width'
                    )
parser.add_argument('-height',
                    default=180,
                    type=int,
                    help='resize the image, height'
                    )
                
parser.add_argument('-epochs', default=200, type=int, help='sum of epochs')
args = parser.parse_args()



# build model
# in_channels=v[0], out_channels=v[1], kernel_size=v[2], stride=v[3], padding=v[4]
convlstm_encoder_params = [
    [
        OrderedDict({'conv1_leaky_1': [2, 16, 3, 1, 1]}),
        OrderedDict({'conv2_leaky_1': [64, 64, 3, 2, 1]}),
        OrderedDict({'conv3_leaky_1': [96, 96, 3, 2, 1]}),
    ],

    [
        CLSTM_cell(shape=(args.height, args.width), input_channels=16, filter_size=5, num_features=64),
        CLSTM_cell(shape=(args.height // 2, args.width // 2), input_channels=64, filter_size=5, num_features=96),
        CLSTM_cell(shape=(args.height // 4, args.width // 4), input_channels=96, filter_size=5, num_features=96)
    ]
]

convlstm_decoder_params = [
    [
        OrderedDict({'deconv1_leaky_1': [96, 96, 4, 2, 1]}),
        OrderedDict({'deconv2_leaky_1': [96, 96, 4, 2, 1]}),
        OrderedDict({
            'conv3_leaky_1': [64, 16, 3, 1, 1],
            'conv4_leaky_1': [16, 2, 1, 1, 0]
        }),
    ],

    [
        CLSTM_cell(shape=(args.height // 4, args.width // 4), input_channels=96, filter_size=5, num_features=96),
        CLSTM_cell(shape=(args.height // 2, args.width // 2), input_channels=96, filter_size=5, num_features=96),
        CLSTM_cell(shape=(args.height, args.width), input_channels=96, filter_size=5, num_features=64),
    ]
]

convgru_encoder_params = [
    [
        OrderedDict({'conv1_leaky_1': [2, 16, 3, 1, 1]}),
        OrderedDict({'conv2_leaky_1': [64, 64, 3, 2, 1]}),
        OrderedDict({'conv3_leaky_1': [96, 96, 3, 2, 1]}),
    ],

    [
        CGRU_cell(shape=(args.height, args.width), input_channels=16, filter_size=5, num_features=64),
        CGRU_cell(shape=(args.height // 2, args.width // 2), input_channels=64, filter_size=5, num_features=96),
        CGRU_cell(shape=(args.height // 4, args.width // 4), input_channels=96, filter_size=5, num_features=96)
    ]
]

convgru_decoder_params = [
    [
        OrderedDict({'deconv1_leaky_1': [96, 96, 4, 2, 1]}),
        OrderedDict({'deconv2_leaky_1': [96, 96, 4, 2, 1]}),
        OrderedDict({
            'conv3_leaky_1': [64, 16, 3, 1, 1],
            'conv4_leaky_1': [16, 1, 1, 1, 0]
        }),
    ],

    [
        CGRU_cell(shape=(args.height // 4, args.width // 4), input_channels=96, filter_size=5, num_features=96),
        CGRU_cell(shape=(args.height // 2, args.width // 2), input_channels=96, filter_size=5, num_features=96),
        CGRU_cell(shape=(args.height, args.width), input_channels=96, filter_size=5, num_features=64),
    ]
]


random_seed = 1996
np.random.seed(random_seed)
torch.manual_seed(random_seed)
if torch.cuda.device_count() > 1:
    torch.cuda.manual_seed_all(random_seed)
else:
    torch.cuda.manual_seed(random_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


print(args)
argsDict = args.__dict__
if not os.path.isdir(save_loss):
    os.makedirs(save_loss)
if not os.path.isdir(save_dir):
    os.makedirs(save_dir)
with open(save_dir + '/' + 'setting.txt', 'w') as f:
    f.writelines('------------------ start ------------------' + '\n')
    for eachArg, value in argsDict.items():
        f.writelines(eachArg + ' : ' + str(value) + '\n')
    f.writelines('------------------- end -------------------')



print('load train data')
trainFolder = biofilm_dataset(is_train=True,
                          path=data_path,
                          n_frames_input=args.frames_input,
                          n_frames_output=args.frames_output,
                          width = args.width,
                          height = args.height)
print('load test data')
validFolder = biofilm_dataset(is_train=False,
                          path=data_path,
                          n_frames_input=args.frames_input,
                          n_frames_output=args.frames_output,
                          width = args.width,
                          height = args.height)
print('bulid trainLoader')                        
trainLoader = torch.utils.data.DataLoader(trainFolder,
                                          batch_size=args.batch_size,
                                          shuffle=False)
print(len(trainLoader))

print('bulid validLoader') 
validLoader = torch.utils.data.DataLoader(validFolder,
                                          batch_size=args.batch_size,
                                          shuffle=False)
print(len(validLoader))


if args.convlstm:
    encoder_params = convlstm_encoder_params
    decoder_params = convlstm_decoder_params
if args.convgru:
    encoder_params = convgru_encoder_params
    decoder_params = convgru_decoder_params
else:
    encoder_params = convgru_encoder_params
    decoder_params = convgru_decoder_params


def train():
    '''
    main function to run the training
    '''
    encoder = Encoder(encoder_params[0], encoder_params[1]).cuda()
    decoder = Decoder(decoder_params[0], decoder_params[1]).cuda()
    net = ED(encoder, decoder)
    #run_dir = './runs/' + TIMESTAMP
    #if not os.path.isdir(run_dir):
    #    os.makedirs(run_dir)
    #tb = SummaryWriter(run_dir)
    # initialize the early_stopping object
    early_stopping = EarlyStopping(patience=15, verbose=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
    net.to(device)

    if os.path.exists(os.path.join(save_dir, 'checkpoint.pth.tar')):
        # load existing model
        print('==> loading existing model')
        model_info = torch.load(os.path.join(save_dir, 'checkpoint.pth.tar'))
        net.load_state_dict(model_info['state_dict'])
        optimizer = torch.optim.Adam(net.parameters())
        optimizer.load_state_dict(model_info['optimizer'])
        cur_epoch = model_info['epoch'] + 1
    else:
        if not os.path.isdir(save_dir):
            os.makedirs(save_dir)
        cur_epoch = 0
    lossfunction = nn.MSELoss().cuda()
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    pla_lr_scheduler = lr_scheduler.ReduceLROnPlateau(optimizer,
                                                      factor=0.8,
                                                      patience=4,
                                                      verbose=True)

    # to track the training loss as the model trains
    train_losses = []
    # to track the validation loss as the model trains
    valid_losses = []
    # to track the average training loss per epoch as the model trains
    avg_train_losses = []
    # to track the average validation loss per epoch as the model trains
    avg_valid_losses = []
    # mini_val_loss = np.inf
    for epoch in range(cur_epoch, args.epochs + 1):
        ###################
        # train the model #
        ###################
        t = tqdm(trainLoader, leave=False, total=len(trainLoader))
        for i, (idx, targetVar, inputVar, target_flow, input_flow, _, _) in enumerate(t):
            inputs = inputVar.to(device)  # B,S,C,H,W
            label = targetVar.to(device)  # B,S,C,H,W
            #print('inputs.shape:',inputs.shape)
            #print('label.shape:',label.shape)
            inputs_flow = input_flow #B S C
            label_flow = target_flow #B S C
            
            inputs_flow = inputs_flow.unsqueeze(-1).unsqueeze(-1)
            inputs_flow = inputs_flow.expand(-1, -1, -1, args.height, args.width).to(device) # B S C H W

            #print('inputs_flow.shape:',inputs_flow.shape)
            #print('label_flow.shape:',label_flow.shape)
            fused_features = torch.cat((inputs, inputs_flow), dim=2).to(device)
            #print('fused_features.shape:',fused_features.shape)
            optimizer.zero_grad()
            net.train()
            pred = net(fused_features)  # B,S,C,H,W
            #print('pred.shape:',pred.shape)
            pred_fig = pred[:,:,0,:,:].unsqueeze(2)

            #print('-------------------training---------------------')
            #print('pred_fig.shape:',pred_fig.shape)
            #print('pred_flow.shape:',pred_flow.shape)
            #print('label.shape:',label.shape)
            #print('label_flow.shape:',label_flow.shape)
            loss_fig = lossfunction(pred_fig, label)
            #print('-------------------training---------------------')

            loss = loss_fig 

            loss_aver = loss.item() / args.batch_size
            train_losses.append(loss_aver)
            loss.backward()
            torch.nn.utils.clip_grad_value_(net.parameters(), clip_value=10.0)
            optimizer.step()
            t.set_postfix({
                'trainloss': '{:.6f}'.format(loss_aver),
                'epoch': '{:02d}'.format(epoch)
            })
        #tb.add_scalar('TrainLoss', loss_aver, epoch)
        ######################
        # validate the model #
        ######################
        with torch.no_grad():
            net.eval()
            t = tqdm(validLoader, leave=False, total=len(validLoader))
            for i, (idx, targetVar, inputVar, target_flow, input_flow, _, _) in enumerate(t):
                if i == 3000:
                    break
                inputs = inputVar.to(device)
                label = targetVar.to(device)

                inputs_flow = input_flow #B S C

                inputs_flow = inputs_flow.unsqueeze(-1).unsqueeze(-1)
                inputs_flow = inputs_flow.expand(-1, -1, -1, args.height, args.width).to(device) # B S C H W

                fused_features = torch.cat((inputs, inputs_flow), dim=2).to(device)

                pred = net(fused_features)

                pred_fig = pred[:,:,0,:,:].unsqueeze(2)

                # print(pred.shape)
                #print('-------------------validation---------------------')
                #print('pred_fig.shape:',pred_fig.shape)
                #print('pred_flow.shape:',pred_flow.shape)
                #print('label.shape:',label.shape)
                #print('label_flow.shape:',label_flow.shape)
                #print('-------------------validation---------------------')
                
                loss_fig = lossfunction(pred_fig, label)

                loss = loss_fig 

                loss_aver = loss.item() / args.batch_size
                # record validation loss
                valid_losses.append(loss_aver)
                #print ("validloss: {:.6f},  epoch : {:02d}".format(loss_aver,epoch),end = '\r', flush=True)
                t.set_postfix({
                    'validloss': '{:.6f}'.format(loss_aver),
                    'epoch': '{:02d}'.format(epoch)
                })

        #tb.add_scalar('ValidLoss', loss_aver, epoch)
        torch.cuda.empty_cache()
        # print training/validation statistics
        # calculate average loss over an epoch
        train_loss = np.average(train_losses)
        valid_loss = np.average(valid_losses)
        avg_train_losses.append(train_loss)
        avg_valid_losses.append(valid_loss)

        epoch_len = len(str(args.epochs))

        print_msg = (f'[{epoch:>{epoch_len}}/{args.epochs:>{epoch_len}}] ' +
                     f'train_loss: {train_loss:.6f} ' +
                     f'valid_loss: {valid_loss:.6f}')

        print(print_msg)
        # clear lists to track next epoch
        train_losses = []
        valid_losses = []
        pla_lr_scheduler.step(valid_loss)  # lr_scheduler
        model_dict = {
            'epoch': epoch,
            'state_dict': net.state_dict(),
            'optimizer': optimizer.state_dict()
        }
        early_stopping(valid_loss.item(), model_dict, epoch, save_dir)
        if early_stopping.early_stop:
            print("Early stopping")
            break

    with open(save_loss + "/avg_train_losses.txt", 'wt') as f:
        for i in avg_train_losses:
            print(i, file=f)

    with open(save_loss + "/avg_valid_losses.txt", 'wt') as f:
        for i in avg_valid_losses:
            print(i, file=f)


if __name__ == "__main__":
    train()
