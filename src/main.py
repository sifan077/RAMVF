import os
# os.environ["CUDA_VISIBLE_DEVICES"] = '2'
from model import RAMVF
from train import train
from data_set import MyDataset
import torch
import argparse
import random
import numpy as np
from transformers import CLIPProcessor

import pickle
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

def set_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='1', type=str, help='device number')
    parser.add_argument('--model', default='RAMVF', type=str, help='the model name', choices=['RAMVF'])
    parser.add_argument('--text_name', default='text_json_final', type=str, help='the text data folder name')
    parser.add_argument('--simple_linear', default=False, type=bool, help='linear implementation choice')
    parser.add_argument('--num_train_epochs', default=10, type=int, help='number of train epoched')
    parser.add_argument('--train_batch_size', default=32, type=int, help='batch size in train phase')
    parser.add_argument('--dev_batch_size', default=32, type=int, help='batch size in dev phase')
    parser.add_argument('--label_number', default=2, type=int, help='the number of classification labels')
    parser.add_argument('--text_size', default=512, type=int, help='text hidden size')
    parser.add_argument('--image_size', default=768, type=int, help='image hidden size')
    parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
    parser.add_argument("--optimizer_name", type=str, default='adam',
                        help="use which optimizer to train the model.")
    parser.add_argument('--learning_rate', default=5e-4, type=float, help='learning rate for modules expect CLIP')
    parser.add_argument('--clip_learning_rate', default=1e-6, type=float, help='learning rate for CLIP')
    parser.add_argument('--max_len', default=77, type=int, help='max len of text based on CLIP')
    parser.add_argument('--layers', default=3, type=int, help='number of transform layers')
    parser.add_argument('--max_grad_norm', default=5.0, type=float, help='grad clip norm')
    parser.add_argument('--weight_decay', default=0.05, type=float, help='weight decay')
    parser.add_argument('--warmup_proportion', default=0.2, type=float, help='warm up proportion')
    parser.add_argument('--dropout_rate', default=0.1, type=float, help='dropout rate')
    parser.add_argument('--output_dir', default='../output_dir/', type=str, help='the output path')
    parser.add_argument('--limit', default=None, type=int, help='the limited number of training examples')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--data_path', type=str, default='../data', help='MMSD root containing dataset_image and text JSON folders')
    parser.add_argument('--mask_method', choices=['patch', 'block'], default='patch', help='use mask/ or mask_block/ generated data')
    parser.add_argument('--image_mask_ratio', default=None, type=int, help='image missing ratio (0-100) for incomplete data')
    parser.add_argument('--text_mask_ratio', default=None, type=int, help='text missing ratio (0-100) for incomplete data')
    parser.add_argument('--total_mask_ratio', default=None, type=int, help='total missing ratio (0-100) for incomplete data')
    parser.add_argument('--early_stop_patience', default=3, type=int, help='early stop patience')
    return parser.parse_args()


def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def main():
    args = set_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = torch.device("cuda" if torch.cuda.is_available() and int(args.device) >= 0 else "cpu")

    seed_everything(args.seed)

      

    dataset_options = dict(
        text_name=args.text_name,
        limit=args.limit,
        data_path=args.data_path,
        image_mask_ratio=args.image_mask_ratio,
        text_mask_ratio=args.text_mask_ratio,
        mask_method=args.mask_method,
    )
    train_data = MyDataset(mode='train', **dataset_options)
    dev_data = MyDataset(mode='valid', **dataset_options)
    test_data = MyDataset(mode='test', **dataset_options)

    if args.model == 'RAMVF':
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model = RAMVF(args)
    else:
        raise RuntimeError('Error model name!')

    model.to(device)

    # 计算并打印参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 转化为M
    total_params /= 1e6
    trainable_params /= 1e6
    print("\033[1;32m" + "="*50 + "\033[0m")
    print("\033[1;32m" + "           模型参数统计              " + "\033[0m")
    print("\033[1;32m" + "="*50 + "\033[0m")
    print(f"\033[1;34m总参数量:     \033[1;36m{total_params:.2f}M\033[0m")
    print(f"\033[1;34m可训练参数量: \033[1;36m{trainable_params:.2f}M\033[0m")
    print("\033[1;32m" + "="*50 + "\033[0m")
    


    train(args, model, device, train_data, dev_data, test_data, processor)



if __name__ == '__main__':
    main()
