import os
from model import RAMVF
from transformers import CLIPProcessor
from torch.utils.data import DataLoader
import torch
from data_set import MyDataset
import argparse
from tqdm import tqdm
import json
import numpy as np
from sklearn import metrics


def predict(args, model, device, data, processor, pre = None):

    data_loader = DataLoader(data, batch_size=args.test_batch_size, collate_fn=MyDataset.collate_func,shuffle=False)
    n_correct, n_total = 0, 0
    t_targets_all, t_outputs_all = None, None

    model.eval()
    data = []
    image = []
    text = []
    logit = []
    with open(pre,'w',encoding='utf-8') as fout:
        with torch.no_grad():
            for i_batch, t_batch in enumerate(data_loader):
                text_list, image_list, label_list, id_list = t_batch
                image.extend(id_list)
                text.extend(text_list)
                inputs = processor(text=text_list, images=image_list, padding='max_length', truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
                labels = torch.tensor(label_list).to(device)

                t_targets = labels
                loss, t_outputs = model(inputs,labels=labels)
                logit.extend(t_outputs.cpu().tolist())

                n_correct += (torch.argmax(t_outputs, -1) == t_targets).sum().item()
                n_total += len(t_outputs)

                if t_targets_all is None:
                    t_targets_all = t_targets
                    t_outputs_all = t_outputs
                else:
                    t_targets_all = torch.cat((t_targets_all, t_targets), dim=0)
                    t_outputs_all = torch.cat((t_outputs_all, t_outputs), dim=0)
        if pre != None:
            predict = torch.argmax(t_outputs_all, -1).cpu().numpy().tolist()
            label = t_targets_all.cpu().numpy().tolist()
            for image_, text_, label_, predict_, logi_ in zip(image, text,label, predict, logit):
                data.append({'image_id':image_, 'text':text_, 'label':label_, 'predict':predict_, 'logit':logi_}) 
        json.dump({'data': data}, fout, ensure_ascii=False, indent=4)            
        
        acc = n_correct / n_total
        f1 = metrics.f1_score(t_targets_all.cpu(), torch.argmax(t_outputs_all, -1).cpu())
        precision =  metrics.precision_score(t_targets_all.cpu(),torch.argmax(t_outputs_all, -1).cpu())
        recall = metrics.recall_score(t_targets_all.cpu(),torch.argmax(t_outputs_all, -1).cpu())
        f1_ = metrics.f1_score(t_targets_all.cpu(), torch.argmax(t_outputs_all, -1).cpu(), labels=[0, 1],average='macro')
        precision_ =  metrics.precision_score(t_targets_all.cpu(),torch.argmax(t_outputs_all, -1).cpu(), labels=[0, 1],average='macro')
        recall_ = metrics.recall_score(t_targets_all.cpu(),torch.argmax(t_outputs_all, -1).cpu(), labels=[0, 1],average='macro')
        
        # 打印更明显的预测结果
        print("\033[1;32m" + "="*60 + "\033[0m")
        print("\033[1;32m" + "                           测试结果                          " + "\033[0m")
        print("\033[1;32m" + "="*60 + "\033[0m")
        print(f"\033[1;34m准确率 (Accuracy):     \033[1;36m{acc:.4f}\033[0m")
        print(f"\033[1;34m宏平均 F1 (Macro F1):  \033[1;36m{f1_:.4f}\033[0m")
        print(f"\033[1;34m宏平均 精确率:         \033[1;36m{precision_:.4f}\033[0m")
        print(f"\033[1;34m宏平均 召回率:         \033[1;36m{recall_:.4f}\033[0m")
        print(f"\033[1;34m微平均 F1 (Micro F1):  \033[1;36m{f1:.4f}\033[0m")
        print(f"\033[1;34m微平均 精确率:         \033[1;36m{precision:.4f}\033[0m")
        print(f"\033[1;34m微平均 召回率:         \033[1;36m{recall:.4f}\033[0m")
        print("\033[1;32m" + "="*60 + "\033[0m")



def set_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='0', type=str, help='device number')
    parser.add_argument('--max_len', type=int, default=77, help='max length of text')
    parser.add_argument('--text_size', default=512, type=int, help='text hidden size')
    parser.add_argument('--image_size', default=768, type=int, help='image hidden size')
    parser.add_argument('--dropout_rate', default=0.5, type=float, help='dropout rate')
    parser.add_argument('--label_number', type=int, default=2, help='number of classification labels')
    parser.add_argument('--test_batch_size', type=int, default=8, help='batch size for text phase')
    parser.add_argument('--model_path', type=str, default="../output_dir/RAMVF", help='save model dpath')
    parser.add_argument('--save_file', type=str, default="result.json", help='save result path')
    parser.add_argument('--text_name', default='text_json_final', type=str, help='the text data folder name')
    parser.add_argument('--layers', default=3, type=int, help='number of layers of transformers')
    parser.add_argument('--simple_linear', default=False, type=bool, help='linear implementation choice')
    parser.add_argument('--data_path', type=str, default='../data', help='MMSD root containing dataset_image and text JSON folders')
    parser.add_argument('--mask_method', choices=['patch', 'block'], default='patch', help='use mask/ or mask_block/ generated data')
    parser.add_argument('--image_mask_ratio', type=int, default=None, help='image missing ratio (e.g., 0, 20, 40)')
    parser.add_argument('--text_mask_ratio', type=int, default=None, help='text missing ratio (e.g., 0, 20, 40)')
    return parser.parse_args()


def main():
    args = set_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = torch.device("cuda" if torch.cuda.is_available() and int(args.device) >= 0 else "cpu")

    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = RAMVF(args)

    test_data = MyDataset(
        mode='test',
        text_name=args.text_name,
        limit=None,
        data_path=args.data_path,
        image_mask_ratio=args.image_mask_ratio,
        text_mask_ratio=args.text_mask_ratio,
        mask_method=args.mask_method,
    )

    # model.load_state_dict(torch.load(os.path.join(args.model_path, "model.pt"), map_location="cpu"))
    model.load_state_dict(torch.load(os.path.join(args.model_path), map_location="cpu"))
    model.to(device)
    model.eval()

    predict(args, model, device, test_data, processor, pre=args.save_file)


if __name__ == '__main__':
    main()
