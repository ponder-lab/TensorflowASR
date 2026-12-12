from utils.user_config import UserConfig
from punc_recover.trainer import punc_trainer
from punc_recover.dataloaders.punc_dataloader import Punc_DataLoader
import tensorflow as tf
import logging
from scripts.utils import write_csv
import timeit
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
class Punc_Trainer():
    def __init__(self,config,):
        self.dg = Punc_DataLoader(config)
        self.runner = punc_trainer.PuncTrainer(config)
        self.runner.set_total_train_steps(self.dg.get_per_epoch_steps() * config['running_config']['num_epochs'])
        self.runner.compile()

    def train(self):
        option = tf.data.Options()
        option.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA
        train_datasets = tf.data.Dataset.from_generator(self.dg.generator,
                                                        self.dg.return_data_types(),
                                                        self.dg.return_data_shape(),
                                                        args=(True,)).with_options(option)
        eval_datasets = tf.data.Dataset.from_generator(self.dg.generator,
                                                       self.dg.return_data_types(),
                                                       self.dg.return_data_shape(),
                                                       args=(False,)).with_options(option)
        self.runner.set_datasets(train_datasets, eval_datasets)
        logging.warning('Training Start, first 5 steps will be slow........')
        start_time = timeit.default_timer()
        skipped_time = 0
        while 1:
            self.runner.fit(epoch=self.dg.epochs)
            if self.runner._finished():
                io_time = timeit.default_timer()
                self.runner.save_checkpoint()
                skipped_time += timeit.default_timer() - io_time
                logging.info('Finish training!')
                break
        time = timeit.default_timer() - start_time - skipped_time
        # The punctuation head's loss and accuracy, averaged over the steps run (the metrics are reset
        # only at log_interval_steps, which the bounded run does not reach).
        write_csv(__file__, self.runner.steps, float(self.runner.train_metrics["bd_acc"].result()),
                  float(self.runner.train_metrics["bd_loss"].result()), time)
if __name__ == '__main__':
    import argparse
    parse = argparse.ArgumentParser()
    parse.add_argument('--data_config', type=str, default='./punc_recover/configs/data.yml',
                       help='the lm data config path')
    parse.add_argument('--model_config', type=str, default='./punc_recover/configs/punc_settings.yml',
                       help='the lm model config path')
    args = parse.parse_args()
    punc_config = UserConfig(args.data_config, args.model_config)
    train=Punc_Trainer(punc_config)
    train.train()
