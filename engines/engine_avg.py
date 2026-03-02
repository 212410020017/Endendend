import os
import json
import copy
import time
import torch
import numpy as np
import pandas as pd
import configparser
from copy import deepcopy

from models.model import ServerEncoder, ClientEncoder
from data_provider.data_factory import data_provider
from engines.client_avg import Engine_Forecasting

class Engine(object):
    '''
    server
    '''
    def __init__(self, args):
        args.device = torch.device('cuda:{}'.format(args.gpu))
        model_map_dict = {
            'gpt2': './gpt2_local'
        }
        self.data_name_map = {
            'ETTh1': 0,
            'ETTh2': 1,
            'ETTm1': 2,
            'ETTm2': 3,
            'Electricity': 4,
            'Weather': 5,
            'Exchange': 6,
            'Illness': 7
        }
        args.model_path = model_map_dict[args.lm_pretrain_model]
        if args.lm_pretrain_model == 'gpt2':
            self.server_encoder = ServerEncoder(args).to(args.device)
            args.d_model = self.server_encoder.d_model
            self.word_embeddings = self.server_encoder.backbone.get_input_embeddings().weight.clone().detach().requires_grad_(True)

        self.client_encoder = ClientEncoder(args, self.word_embeddings).to(args.device)
        self.client_head = None

        self.args = args

        self._print_trainable_parameters(self.server_encoder)
        self._construct_unified_dataloaders()

    def _print_trainable_parameters(self, server_encoder):
        freeze = 0
        trainable = 0
        for name, param in server_encoder.named_parameters():
            if param.requires_grad:
                trainable += param.nelement()
            else:
                freeze += param.nelement()
        self.args.logger.info('Trainable Params: {}, All Params: {}, Percent: {}'.format(
                              trainable, freeze + trainable, trainable / (freeze + trainable)))


    def _construct_unified_dataloaders(self):
        self.clients = [None] * len(self.data_name_map)
        self.client_train_selection = [0] * len(self.data_name_map)
        self.client_test_selection  = [0] * len(self.data_name_map)
        self.client_valid_set = []
        self.client_test_set = []
        self.train_batches = 0
        self.client_train_set = []
        if self.args.is_training:
            df = pd.read_csv(self.args.training_list)
        else:
            df = pd.read_csv(self.args.inference_list)
        for i, row in df.iterrows():
            args = copy.deepcopy(self.args)
            data_name = row['Data']
            train_flag = row['Train']
            valid_flag = row['Valid']
            test_flag = row['Test']

            config = configparser.ConfigParser()
            config.read('data_configs/' + data_name + '.conf')
            data_config = config['config']

            args.data_path = data_config['data_path']
            args.data_reader = data_config['data_reader']
            args.data_id = data_config['data_id']
            args.features = data_config['features']
            args.seq_len = int(data_config['seq_len'])
            args.stride = int(data_config['stride'])
            args.batch_size = int(data_config['batch_size'])

            args.pred_len = int(row['Prediction'])
            args.mask_rate = self.args.mask_rate

            client_idx = self.data_name_map[data_name]
            if self.clients[client_idx] is None:
                client = Engine_Forecasting(args, self.server_encoder, self.client_encoder, self.client_head)
                self.clients[client_idx] = client

            setting = '{}_{}_{}_{}_{}_{}'.format(args.data_id, args.features, args.seq_len, args.pred_len, args.stride, args.batch_size, args.learning_rate)
            self.args.logger.info('***** Task: {} *****'.format(setting))

            if self.args.is_training:
                if train_flag:
                    _, train_loader = data_provider(args, 'train')
                    self.clients[client_idx].train_loaders = train_loader
                    self.clients[client_idx].train_batches = len(train_loader)
                    self.client_train_selection[client_idx] += 1
                    if self.client_train_selection[client_idx] <= 1:
                        self.train_batches += len(train_loader)
                        self.client_train_set.append(client_idx)
                if valid_flag:
                    _, valid_loader = data_provider(args, 'val')
                    self.clients[client_idx].valid_loaders = valid_loader
                    self.client_valid_set.append(client_idx)

                if test_flag:
                    _, test_loader = data_provider(args, 'test')
                    self.clients[client_idx].test_loaders.append(test_loader)
                    self.client_test_selection[client_idx] += 1
                    if self.client_test_selection[client_idx] <= 1:
                        self.client_test_set.append(client_idx)

            else:
                _, test_loader = data_provider(args, 'test')
                self.clients[client_idx].test_loaders.append(test_loader)
                self.client_test_selection[client_idx] += 1
                if self.client_test_selection[client_idx] <= 1:
                    self.client_test_set.append(client_idx)

    def train(self):
        self.args.logger.info('Start training!')

        self.client_train_selection = np.array(self.client_train_selection) / np.sum(self.client_train_selection)
        wait = 0
        
        # 【修改1】将 best_valid_loss 初始化为 None，用于后续保存每个数据集的最佳 Loss 数组
        best_valid_loss = None 
        
        for e in range(self.args.train_epochs):
            batch_cnt = [0] * len(self.clients)

            # --- [新增] 计算少样本本地步数放大系数 ---
            if 0 < self.args.percent < 100:
                # 5% 则放大 20 倍，10% 则放大 10 倍，保证绝对迭代步数充足以收敛 VQ 码本
                amplification_factor = int(100 / self.args.percent)
            else:
                amplification_factor = 1
            # ------------------------------------------

            #train with one batch
            t1 = time.time()
            train_loss = []
            client_states = []
            set_batches = np.int32(self.train_batches * self.client_train_selection)
            np.random.shuffle(self.client_train_set)
            
            for idx in self.client_train_set:
                client_loss_acc = []
                final_client_state = None
                
                # --- [核心修改] 强制本地进行多轮自愈训练 ---
                for _ in range(amplification_factor):
                    if self.args.local_batches == 'set':
                        loss, client_state = self.clients[idx].train_split(self.server_encoder, set_batches[idx], deepcopy(self.client_encoder.state_dict()))
                    else:
                        loss, client_state = self.clients[idx].train_split(self.server_encoder,
                                                                           self.clients[idx].train_batches,
                                                                           deepcopy(self.client_encoder.state_dict()))
                    client_loss_acc.append(loss)
                    final_client_state = client_state # 每次覆盖，只保留放大循环最后一次的状态
                # ------------------------------------------
                
                train_loss.append(np.mean(client_loss_acc))
                client_states.append(final_client_state)

            mtrain_loss = np.mean(train_loss)

            t2 = time.time()
            self.args.logger.info('Epoch: {}, Train Time: {:.6f}, Train Loss: {:.6f}'.format(e + 1, t2 - t1, mtrain_loss))

            self.client_encoder.load_state_dict(self.average_weights(client_states))


            # valid
            v1 = time.time()
            valid_loss = []
            for client_idx in self.client_valid_set:
                loss = self.clients[client_idx].valid_split(self.server_encoder, self.client_encoder.state_dict())
                valid_loss.append(loss)

            valid_loss = np.array(valid_loss)
            mvalid_loss = np.mean(valid_loss)
            
            # ===== 【修改2：计算平均相对改善率】 =====
            if best_valid_loss is None:
                improve = 1.0  # 第一轮默认为 100% 进步
            else:
                # 分别计算每个数据集的进步百分比，然后再求平均，拒绝大尺度 Loss 霸凌
                improve_array = (best_valid_loss - valid_loss) / best_valid_loss
                improve = np.mean(improve_array)
            # ==========================================
            
            v2 = time.time()
            
            # 【修改3：日志打印优化，直观显示百分比】
            self.args.logger.info(
                'Epoch: {}, Valid Time: {:.6f}, Valid Loss: {:.6f}, Valid Mean Improve(%): {:.4f}%'.format(e + 1, v2 - v1, mvalid_loss, improve * 100))

            if improve >= 0:
                torch.save(self.server_encoder.state_dict(),
                           os.path.join(self.args.checkpoint, 'server_model_s' + str(self.args.seed) + '.pth'))
                
                # --- [新增] 保存全局平均的 client_encoder 和 head 供 0 样本使用 ---
                torch.save(self.client_encoder.state_dict(),
                           os.path.join(self.args.checkpoint, 'global_client_encoder_s' + str(self.args.seed) + '.pth'))
                
                # 收集当前所有客户端的 head 并求平均，作为 0 样本的万能回退 head
                global_head_state = self.average_weights([self.clients[i].client_head.state_dict() for i in self.client_train_set])
                torch.save(global_head_state,
                           os.path.join(self.args.checkpoint, 'global_client_head_s' + str(self.args.seed) + '.pth'))
                # -------------------------------------------------------------

                for idx in self.client_train_set:
                    torch.save(self.clients[idx].client_encoder.state_dict(),
                               os.path.join(self.args.checkpoint, 'client_{}_encoder'.format(idx) + str(self.args.seed) + '.pth'))
                    torch.save(self.clients[idx].client_head.state_dict(),
                               os.path.join(self.args.checkpoint, 'client_{}_head'.format(idx) + str(self.args.seed) + '.pth'))
                self.args.logger.info('Saving best model!')
                
                # 【修改4】更新历史最佳记录为当前的 Loss 数组
                best_valid_loss = valid_loss 
                wait = 0
            else:
                torch.save(self.server_encoder.state_dict(), os.path.join(self.args.checkpoint,
                                                                          'server_model_s' + str(self.args.seed) + '_e' + str(
                                                                              e + 1) + '.pth'))
                for idx in self.client_train_set:
                    torch.save(self.clients[idx].client_encoder.state_dict(), os.path.join(self.args.checkpoint,
                                                                              'client_{}_encoder'.format(idx) + str(
                                                                                  self.args.seed) + '_e' + str(
                                                                                  e + 1) + '.pth'))
                    torch.save(self.clients[idx].client_head.state_dict(), os.path.join(self.args.checkpoint,
                                                                                'client_{}_head'.format(idx) + str(
                                                                                    self.args.seed) + '_e' + str(
                                                                                    e + 1) + '.pth'))
                wait += 1
                if wait == self.args.patience:
                    self.args.logger.info('Early stop at epoch {}'.format(e + 1))
                    break

            for idx in self.client_train_set:
                self.args.logger.info('update lr for client_{}'.format(idx))
                self.clients[idx].update_lr()

        self.test()


    def test(self):
        self.args.logger.info('Start testing!')
        
        # 1. 加载 Server Model
        if self.args.eval_model_path != '':
            path_server = self.args.eval_model_path
        else:
            path_server = os.path.join(self.args.checkpoint, 'server_model_s' + str(self.args.seed) + '.pth')
        
        self.server_encoder.load_state_dict(torch.load(path_server))

        # 2. 遍历所有需要测试的客户端
        for idx in self.client_test_set:
            # 默认去寻找该客户端本地的专属权重
            path_encoder = os.path.join(self.args.checkpoint, 'client_{}_encoder'.format(idx) + str(self.args.seed) + '.pth')
            path_head = os.path.join(self.args.checkpoint, 'client_{}_head'.format(idx) + str(self.args.seed) + '.pth')
            
            # --- [核心修改] 零样本（Zero-Shot）全局平庸回退机制 ---
            # 检查：如果是零样本设定 (percent == 0) 或者该数据集确实没有本地训练过的专属权重
            if self.args.percent == 0 or not os.path.exists(path_encoder) or not os.path.exists(path_head):
                self.args.logger.info(f"Client {idx} is in Zero-Shot setting or missing local weights. Fallback to GLOBAL average weights.")
                
                # 指定全局平均权重的路径 (需要确保在 train() 阶段按上一轮的方案保存了这两个文件)
                path_encoder = os.path.join(self.args.checkpoint, 'global_client_encoder_s' + str(self.args.seed) + '.pth')
                path_head = os.path.join(self.args.checkpoint, 'global_client_head_s' + str(self.args.seed) + '.pth')
                
                # 极端情况的最后一道安全网：万一你忘了在 train() 里保存 global 权重，防止程序直接崩溃
                if not os.path.exists(path_encoder):
                    self.args.logger.warning("Global weights NOT FOUND! Falling back to the first available client as a last resort.")
                    fallback_idx = self.client_train_set[0] if (hasattr(self, 'client_train_set') and len(self.client_train_set) > 0) else 0
                    path_encoder = os.path.join(self.args.checkpoint, 'client_{}_encoder'.format(fallback_idx) + str(self.args.seed) + '.pth')
                    path_head = os.path.join(self.args.checkpoint, 'client_{}_head'.format(fallback_idx) + str(self.args.seed) + '.pth')

            # 3. 加载权重并进行测试
            self.clients[idx].client_encoder.load_state_dict(torch.load(path_encoder))
            self.clients[idx].test_split(self.server_encoder, path_head)
            
    def average_weights(self, w):
        w_avg = copy.deepcopy(w[0])
        for key in w_avg.keys():
            for i in range(1, len(w)):
                w_avg[key] += w[i][key]
            w_avg[key] = torch.div(w_avg[key], len(w))

        return w_avg