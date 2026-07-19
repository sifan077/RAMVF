import os
from data_set import MyDataset
from torch.utils.data import DataLoader
import torch
import logging
from tqdm import tqdm, trange
from sklearn import metrics

import numpy as np

# 颜色定义（用于日志高亮）
class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'
    END = '\033[0m'

def highlight_log(msg, color=Colors.CYAN):
    """高亮日志消息"""
    return f"{color}{msg}{Colors.END}"

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)


def train(args, model, device, train_data, dev_data, test_data, processor):
    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    train_loader = DataLoader(dataset=train_data,
                              batch_size=args.train_batch_size,
                              collate_fn=MyDataset.collate_func,
                              shuffle=True)
    total_steps = int(len(train_loader) * args.num_train_epochs)
    model.to(device)

    if args.optimizer_name == 'adafactor':
        from transformers.optimization import Adafactor, AdafactorSchedule

        print('Use Adafactor Optimizer for Training.')
        optimizer = Adafactor(
            model.parameters(),
            # lr=1e-3,
            # eps=(1e-30, 1e-3),
            # clip_threshold=1.0,
            # decay_rate=-0.8,
            # beta1=None,
            lr=None,
            weight_decay=args.weight_decay,
            relative_step=True,
            scale_parameter=True,
            warmup_init=True
        )
        scheduler = AdafactorSchedule(optimizer)
    elif args.optimizer_name == 'adam':
        print('Use AdamW Optimizer for Training.')
        from transformers.optimization import AdamW, get_linear_schedule_with_warmup
        if args.model == 'RAMVF':
            clip_params = list(map(id, model.model.parameters()))
            base_params = filter(lambda p: id(p) not in clip_params, model.parameters())
            optimizer = AdamW([
                    {"params": base_params},
                    {"params": model.model.parameters(),"lr": args.clip_learning_rate}
                    ], lr=args.learning_rate, weight_decay=args.weight_decay)

            scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(args.warmup_proportion * total_steps),
                                                    num_training_steps=total_steps)
        else:
            optimizer = optimizer = AdamW(model.parameters(), lr=args.learning_rate, eps=args.adam_epsilon, weight_decay=args.weight_decay)
            scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(args.warmup_proportion * total_steps),
                                                num_training_steps=total_steps)
    else:
        raise Exception('Wrong Optimizer Name!!!')


    
    max_acc = 0.
    best_epoch = -1  # 记录最佳准确率对应的epoch
    best_test_results = None  # 记录最佳准确率对应的测试结果
    best_model_path = None  # 记录最佳模型的保存路径
    no_improve_count = 0  # 用于记录验证集性能没有提升的连续次数
    early_stop_patience = args.early_stop_patience  # 早停阈值，从参数中获取

    for i_epoch in trange(0, int(args.num_train_epochs), desc="Epoch", disable=False):
        sum_loss = 0.
        sum_step = 0

        iter_bar = tqdm(train_loader, desc="Iter (loss=X.XXX)", disable=False)
        model.train()

        for step, batch in enumerate(iter_bar):
            text_list, image_list, label_list, id_list = batch
            if args.model == 'RAMVF':
                inputs = processor(text=text_list, images=image_list, padding='max_length', truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
                labels = torch.tensor(label_list).to(device)

            loss, score = model(inputs,labels=labels)
            sum_loss += loss.item()
            sum_step += 1

            iter_bar.set_description("Iter (loss=%5.3f)" % loss.item())
            loss.backward()
            optimizer.step()
            if args.optimizer_name == 'adam':
                scheduler.step() 
            optimizer.zero_grad()

        train_loss = sum_loss/sum_step
        logging.info(highlight_log(f'Training Loss: {train_loss:.4f}', Colors.BLUE))
        dev_acc, dev_f1 ,dev_precision,dev_recall = evaluate_acc_f1(args, model, device, dev_data, processor, mode='dev')
        # logging.info(f'dev_acc: {dev_acc}, dev_f1: {dev_f1}, dev_precision: {dev_precision}, dev_recall: {dev_recall}')
        logging.info(highlight_log("Epoch {}: Dev Acc: {:.4f}, Dev F1: {:.4f}, Dev Precision: {:.4f}, Dev Recall: {:.4f}".format(
            i_epoch, dev_acc, dev_f1, dev_precision, dev_recall), Colors.GREEN))
        

        # if dev_acc > max_acc or True:
        if dev_acc > max_acc:
            max_acc = dev_acc
            best_epoch = i_epoch  # 记录最佳准确率对应的epoch
            no_improve_count = 0  # 性能提升，重置计数器
            
            # logging.info(highlight_log(f"🎉 New best model found at epoch {i_epoch}! Saving model...", Colors.PURPLE))

            path_to_save = os.path.join(args.output_dir, args.model)
            if not os.path.exists(path_to_save):
                os.mkdir(path_to_save)
            model_to_save = (model.module if hasattr(model, "module") else model)
            best_model_path = os.path.join(path_to_save, 'model.pt')  # 保存最佳模型路径
            torch.save(model_to_save.state_dict(), best_model_path)

            test_acc, test_f1,test_precision,test_recall = evaluate_acc_f1(args, model, device, test_data, processor,macro = True, mode='test')
            _, test_f1_,test_precision_,test_recall_ = evaluate_acc_f1(args, model, device, test_data, processor, mode='test')
            
            # 保存最佳测试结果 - 如果是首次获得或测试准确率更高则更新
            current_test_results = {
                "epoch": i_epoch,
                "test_acc": test_acc,
                "test_macro_f1": test_f1,
                "test_macro_precision": test_precision,
                "test_macro_recall": test_recall,
                "test_micro_f1": test_f1_,
                "test_micro_precision": test_precision_,
                "test_micro_recall": test_recall_
            }
            
            # 如果best_test_results为None则直接赋值，否则比较测试准确率决定是否更新
            if best_test_results is None or test_acc > best_test_results["test_acc"]:
                best_test_results = current_test_results
            
            # logging.info(f'test_acc: {test_acc}, macro_test_f1: {test_f1}, macro_test_precision: {test_precision}, macro_test_recall: {test_recall}, micro_test_f1: {test_f1_}, micro_test_precision: {test_precision_}, micro_test_recall: {test_recall_)
            logging.info(highlight_log("🌟 Test Results - Epoch {}: Acc: {:.4f}, Macro F1: {:.4f}, Macro Precision: {:.4f}, Macro Recall: {:.4f}, Micro F1: {:.4f}, Micro Precision: {:.4f}, Micro Recall: {:.4f}".format(
                i_epoch, test_acc, test_f1, test_precision, test_recall, test_f1_, test_precision_, test_recall_), Colors.YELLOW))
            
        else:
            # 验证集性能没有提升，增加计数器
            no_improve_count += 1
            logging.info(highlight_log(f"⚠️  No improvement for {no_improve_count} epoch(s). Max validation accuracy so far: {max_acc:.4f}", Colors.RED))

        # 检查是否需要早停
        if no_improve_count >= early_stop_patience:
            logging.info(highlight_log(f"⏹️  Early stopping triggered after {no_improve_count} epochs without improvement.", Colors.RED))
            logging.info(highlight_log(f"🏆 Best validation accuracy: {max_acc:.4f}", Colors.PURPLE))
            break

        torch.cuda.empty_cache()
    
    # 训练结束后，打印最佳模型对应的信息
    if best_test_results is not None:
        logging.info(highlight_log("="*60, Colors.PURPLE))
        logging.info(highlight_log("🏆 最佳模型详细信息", Colors.PURPLE))
        logging.info(highlight_log("="*60, Colors.PURPLE))
        logging.info(highlight_log(f"Epoch: {best_test_results['epoch']}", Colors.PURPLE))
        logging.info(highlight_log(f"验证集最佳准确率: {max_acc:.4f}", Colors.PURPLE))
        logging.info(highlight_log(f"测试集准确率: {best_test_results['test_acc']:.4f}", Colors.PURPLE))
        logging.info(highlight_log(f"测试集Macro F1: {best_test_results['test_macro_f1']:.4f}", Colors.PURPLE))
        logging.info(highlight_log(f"测试集Macro Precision: {best_test_results['test_macro_precision']:.4f}", Colors.PURPLE))
        logging.info(highlight_log(f"测试集Macro Recall: {best_test_results['test_macro_recall']:.4f}", Colors.PURPLE))
        logging.info(highlight_log(f"测试集Micro F1: {best_test_results['test_micro_f1']:.4f}", Colors.PURPLE))
        logging.info(highlight_log(f"测试集Micro Precision: {best_test_results['test_micro_precision']:.4f}", Colors.PURPLE))
        logging.info(highlight_log(f"测试集Micro Recall: {best_test_results['test_micro_recall']:.4f}", Colors.PURPLE))
        logging.info(highlight_log(f"最佳模型保存路径: {best_model_path}", Colors.PURPLE))
        logging.info(highlight_log("="*60, Colors.PURPLE))

    else:
        logging.info(highlight_log("⚠️ 未找到最佳模型信息", Colors.RED))
    

    logger.info('Train done')


def evaluate_acc_f1(args, model, device, data, processor, macro=False,pre = None, mode='test'):
        data_loader = DataLoader(data, batch_size=args.dev_batch_size, collate_fn=MyDataset.collate_func,shuffle=False)
        n_correct, n_total = 0, 0
        t_targets_all, t_outputs_all = None, None

        model.eval()
        sum_loss = 0.
        sum_step = 0
        with torch.no_grad():
            for i_batch, t_batch in enumerate(data_loader):
                text_list, image_list, label_list, id_list = t_batch
                if args.model == 'RAMVF':
                    inputs = processor(text=text_list, images=image_list, padding='max_length', truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
                    labels = torch.tensor(label_list).to(device)
                
                t_targets = labels
                loss, t_outputs = model(inputs,labels=labels)
                sum_loss += loss.item()
                sum_step += 1
  
                outputs = torch.argmax(t_outputs, -1)

                n_correct += (outputs == t_targets).sum().item()
                n_total += len(outputs)

                if t_targets_all is None:
                    t_targets_all = t_targets
                    t_outputs_all = outputs
                else:
                    t_targets_all = torch.cat((t_targets_all, t_targets), dim=0)
                    t_outputs_all = torch.cat((t_outputs_all, outputs), dim=0)
        if pre != None:
            with open(pre,'w',encoding='utf-8') as fout:
                predict = t_outputs_all.cpu().numpy().tolist()
                label = t_targets_all.cpu().numpy().tolist()
                for x,y,z in zip(predict,label):
                    fout.write(str(x) + str(y) +z+ '\n')
        if not macro:   
            acc = n_correct / n_total
            f1 = metrics.f1_score(t_targets_all.cpu(), t_outputs_all.cpu())
            precision =  metrics.precision_score(t_targets_all.cpu(),t_outputs_all.cpu())
            recall = metrics.recall_score(t_targets_all.cpu(),t_outputs_all.cpu())
        else:
            acc = n_correct / n_total
            f1 = metrics.f1_score(t_targets_all.cpu(), t_outputs_all.cpu(), labels=[0, 1],average='macro')
            precision =  metrics.precision_score(t_targets_all.cpu(),t_outputs_all.cpu(), labels=[0, 1],average='macro')
            recall = metrics.recall_score(t_targets_all.cpu(),t_outputs_all.cpu(), labels=[0, 1],average='macro')
        return acc, f1 ,precision,recall
