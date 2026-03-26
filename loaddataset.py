import numpy as np
import cv2
import os
import random
import torch
import torch.utils.data as data
from PIL import Image
from torchvision import transforms

def load_video(path, width, height):
    # 灰度化及归一化
    transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])

    # Load biofilm video for generating dataset
    name = os.listdir(path)
    name.sort(key=lambda x: int(x.split('(')[0]))
    images = []
    flows = []
    for filename in name:

        part_inside = filename.split('(')[1]
        flow_str = part_inside.split(')')[0]
        flow_single = float(flow_str)
        
        flows.append(flow_single)

        # print(filename)
        # print(flows)
        allimg = cv2.imread(path + '/' + filename)  # H,W,C通道数 (H:565,W:1400,C:3)
        allimg_rgb = cv2.cvtColor(allimg, cv2.COLOR_BGR2RGB) # (3,565,1400), C,H,W
        pillow_allimg = Image.fromarray(allimg_rgb)  #转PIL
        allimg_array = np.array(transform(pillow_allimg))
        allimg_bgr = allimg_array.transpose(1,2,0)

        allimg = cv2.resize(allimg_bgr, (width, height))  # （96,144,3)  H,W,C
        allimg = torch.from_numpy(allimg).unsqueeze(2).numpy()

        # print(allimg.shape)
        images.append(allimg)

    images = np.array(images)
    flows= np.array(flows)

    return images,flows

class biofilm_dataset(data.Dataset):
    def __init__(self, path, is_train, n_frames_input, n_frames_output, width, height,
                transform=None, subset=None):

        super(biofilm_dataset, self).__init__()

        self.dataset = None
        if subset is None:
            subset = '1' if is_train else '2'
            
        self.pic, self.flow = load_video(os.path.join(path, subset), width, height)

        # self.length = int(1e4) if self.dataset is None else self.dataset.shape[1]
        self.length = int(100)
        # self.length = self.pic.shape[0] - n_frames_input - n_frames_output # 样本多可以用

        self.is_train = is_train
        self.n_frames_input = n_frames_input
        self.n_frames_output = n_frames_output
        self.n_frames_total = self.n_frames_input + self.n_frames_output
        self.transform = transform


    def __getitem__(self, idx):
        length = self.n_frames_input + self.n_frames_output  #5
        max_flow = 16.0
        min_flow = 0.0

        if self.is_train:

            ind = random.randint(0, self.pic.shape[0] - length -1)
            images = self.pic[ind:ind+length, :, :, :]
            flows = self.flow[ind:ind+length]
            # print(images.shape)

        else:
            ind = random.randint(0, self.pic.shape[0] - length -1)
            images = self.pic[ind:ind+length, :, :, :]
            flows = self.flow[ind:ind+length]

        images = images.transpose(0, 3, 1, 2)
        input_fig = images[:self.n_frames_input]
        input_flow = flows[:self.n_frames_input]

        if self.n_frames_output > 0:
            output_fig = images[self.n_frames_input:length]
            output_flow = flows[self.n_frames_input:length]
        else:
            output_fig = []
            output_flow = []

        frozen =  input_fig[-1]

        output_fig = torch.from_numpy(output_fig).contiguous().float()
        input_fig = torch.from_numpy(input_fig).contiguous().float()

        output_flow = torch.from_numpy((output_flow - min_flow) / (max_flow - min_flow) ).contiguous().float().unsqueeze(1)
        input_flow = torch.from_numpy((input_flow - min_flow) / (max_flow - min_flow) ).contiguous().float().unsqueeze(1)

        out = [idx, output_fig, input_fig, output_flow, input_flow, frozen, np.zeros(1)]
        return out

    def __len__(self):
        return self.length  # 一次生成随机一组

    def get_sample(self, index):
        # 准备读取的帧数，包括输入与输出
        length = self.n_frames_input + self.n_frames_output # 5
        max_flow = 16.0
        min_flow = 0.0

        images = self.pic[index:index+length, :, :, :]
        flows = self.flow[index:index+length]

        images = images.transpose(0, 3, 1, 2) # S,H,W,C to S,C,H,W  B,S,C,H,W，只有一个样本
        input_fig = images[:self.n_frames_input]
        input_flow = flows[:self.n_frames_input]

        if self.n_frames_output > 0:
            output_fig = images[self.n_frames_input:length]
            output_flow = flows[self.n_frames_input:length]
        else:
            output_fig = []
            output_flow = []

        # B,S,C,H,W
        output_fig = np.expand_dims(output_fig, axis = 0)
        input_fig = np.expand_dims(input_fig, axis = 0)

        output_fig = torch.from_numpy(output_fig).contiguous().float()
        input_fig = torch.from_numpy(input_fig).contiguous().float()

        output_flow = torch.from_numpy((output_flow - min_flow) / (max_flow - min_flow) ).contiguous().float().unsqueeze(0).unsqueeze(-1)
        input_flow = torch.from_numpy((input_flow - min_flow) / (max_flow - min_flow) ).contiguous().float().unsqueeze(0).unsqueeze(-1)


        out = [index, output_fig, input_fig, output_flow, input_flow]
        return out

    import numpy as np
    import cv2
    import os
    import random
    import torch
    import torch.utils.data as data
    from PIL import Image
    from torchvision import transforms

    def load_video(path, width, height):
        # 灰度化及归一化
        transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor()])

        # Load biofilm video for generating dataset
        name = os.listdir(path)
        name.sort(key=lambda x: int(x[:-4]))
        images = []
        flows = []
        for filename in name:
            flow_single = int(filename[:-4])
            flows.append(flow_single)

            # print(filename)
            allimg = cv2.imread(path + '/' + filename)  # H,W,C通道数 (H:565,W:1400,C:3)
            allimg_rgb = cv2.cvtColor(allimg, cv2.COLOR_BGR2RGB)  # (3,565,1400), C,H,W
            pillow_allimg = Image.fromarray(allimg_rgb)  # 转PIL
            allimg_array = np.array(transform(pillow_allimg))
            allimg_bgr = allimg_array.transpose(1, 2, 0)

            allimg = cv2.resize(allimg_bgr, (width, height))  # （96,144,3)  H,W,C
            allimg = torch.from_numpy(allimg).unsqueeze(2).numpy()

            # print(allimg.shape)
            images.append(allimg)

        images = np.array(images)
        flows = np.array(flows)

        return images, flows

    class biofilm_dataset(data.Dataset):
        def __init__(self, path, is_train, n_frames_input, n_frames_output, width, height,
                     transform=None):

            super(biofilm_dataset, self).__init__()

            # For resize the images, 原始331*519，变为64*96, width 96, height 144

            self.dataset = None
            if is_train:
                self.pic, self.flow = load_video(path + '/' + '1', width, height)
            else:
                self.pic, self.flow = load_video(path + '/' + '2', width, height)

            # self.length = int(1e4) if self.dataset is None else self.dataset.shape[1]
            self.length = int(100)
            # self.length = self.pic.shape[0] - n_frames_input - n_frames_output # 样本多可以用

            self.is_train = is_train
            self.n_frames_input = n_frames_input
            self.n_frames_output = n_frames_output
            self.n_frames_total = self.n_frames_input + self.n_frames_output
            self.transform = transform

        def __getitem__(self, idx):
            length = self.n_frames_input + self.n_frames_output  # 5
            max_flow = 16.0
            min_flow = 0.0

            if self.is_train:

                ind = random.randint(0, self.pic.shape[0] - length - 1)
                images = self.pic[ind:ind + length, :, :, :]
                flows = self.flow[ind:ind + length]
                # print(images.shape)

            else:
                ind = random.randint(0, self.pic.shape[0] - length - 1)
                images = self.pic[ind:ind + length, :, :, :]
                flows = self.flow[ind:ind + length]

                # images = self.pic[idx:idx+length, :, :, :]

            images = images.transpose(0, 3, 1, 2)  # S,H,W,C to S,C,H,W   B,S,C,H,W，只有一个样本
            input_fig = images[:self.n_frames_input]
            input_flow = flows[self.n_frames_input:self.n_frames_input + 1] - flows[
                                                                              self.n_frames_input - 1:self.n_frames_input]

            if self.n_frames_output > 0:
                output_fig = images[self.n_frames_input:length]
            else:
                output_fig = []

            frozen = input_fig[-1]

            input_fig = torch.from_numpy(input_fig).contiguous().float()

            input_flow = torch.from_numpy(
                (input_flow - min_flow) / (max_flow - min_flow)).contiguous().float().unsqueeze(1)

            # print(input.size())
            # print(output.size())

            out = [idx, output_fig, input_fig, input_flow, frozen, np.zeros(1)]
            return out

        def __len__(self):
            return self.length  # 一次生成随机一组

        def get_sample(self, index):
            # 准备读取的帧数，包括输入与输出
            length = self.n_frames_input + self.n_frames_output  # 5
            max_flow = 16.0
            min_flow = 0.0

            images = self.pic[index:index + length, :, :, :]
            flows = self.flow[index:index + length]

            images = images.transpose(0, 3, 1, 2)  # S,H,W,C to S,C,H,W  B,S,C,H,W，只有一个样本
            input_fig = images[:self.n_frames_input]
            input_flow = flows[self.n_frames_input:self.n_frames_input + 1] - flows[
                                                                              self.n_frames_input - 1:self.n_frames_input]

            if self.n_frames_output > 0:
                output_fig = images[self.n_frames_input:length]
            else:
                output_fig = []

            # frozen = input[-1]

            # B,S,C,H,W
            output_fig = np.expand_dims(output_fig, axis=0)
            input_fig = np.expand_dims(input_fig, axis=0)

            input_fig = torch.from_numpy(input_fig).contiguous().float()

            input_flow = torch.from_numpy(
                (input_flow - min_flow) / (max_flow - min_flow)).contiguous().float().unsqueeze(0).unsqueeze(-1)

            # print(input.size())
            # print(output.size())

            # out = [index, output, input, frozen, np.zeros(1)]
            out = [index, output_fig, input_fig, input_flow]
            return out


