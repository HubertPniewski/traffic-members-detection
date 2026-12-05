import json
import logging
import os

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from config import CONFIG
from scripts.dataset import KittiDataset
from scripts.model import DetectionLoss, KittiGridDetector
from scripts.utils import decode_predictions, decode_targets


# helper function for logging to a txt file
def setup_logger(log_path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="w", encoding="utf-8"), # write logs to the file
            logging.StreamHandler() # show logs in terminal
        ]
    )
    return logging.getLogger()


# training 
def main():
    torch.manual_seed(CONFIG["seed"]) # set the seed from the config.py
    device = torch.device(CONFIG["device"]) # set a device (GPU (if available) or CPU otherwise)

    # Logs config
    log_name = "sanity_run_log.txt" if CONFIG["sanity_check"] else "train_log.txt"
    log_path = os.path.join(CONFIG["output_dir"], log_name)
    logger = setup_logger(log_path)
    # enable logging for TensorBoard
    writer = SummaryWriter(log_dir=os.path.join(CONFIG["output_dir"], "tb_logs"))

    # Hyperparameters selection logging 
    with open(os.path.join(CONFIG["output_dir"], "hparams.json"), "w") as f:
        json.dump(CONFIG, f, indent=4)
    logger.info(f"Start | Device: {device} | Hparams: {CONFIG}")

    # Data and model
    dataset = KittiDataset(images_dir="data/images", labels_dir="data/labels")   # dataset (dataset.py)
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True)  # data loader 

    model = KittiGridDetector(num_classes=8, freeze_backbone=False).to(device)   # model (model.py)
    criterion = DetectionLoss()                                                  # loss function (model.py)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"]) # optmizer Adam (updates weights)

    # Sanity Check 
    if CONFIG["sanity_check"]:
        logger.info("=== SANITY CHECK: OVERFITTING ON THE 1ST BATCH ===")
        inputs, targets = next(iter(loader))  # get the first batch from the data loader 
        inputs, targets = inputs.to(device), targets.to(device) # move it to the GPU (if available)

        # training
        model.train() # training run
        for step in range(1, CONFIG["sanity_steps"] + 1):
            optimizer.zero_grad() # reset gradients to 0 after previous operations
            preds = model(inputs) # forward pass (images analyzis and generating predictions)
            loss = criterion(preds, targets) # calculating loss 
            loss.backward() # backpropagation (computing gradients)
            optimizer.step() # changing weights 

            writer.add_scalar("Sanity/Loss", loss.item(), step) # write the loss value to TensorBoard every step 
            if step % 15 == 0 or step == 1: # write the loss value to the txt file and the terminal every 15 steps
                logger.info(f"Step [{step}/{CONFIG['sanity_steps']}] | Loss: {loss.item():.6f}")

        # mAP evalutation 
        model.eval() # switch to the evaluation mode
        with torch.no_grad(): # disable gradient tracking (to save the performance)
            final_preds = model(inputs)
            # convert formats (utils.py)
            decoded_preds = decode_predictions(final_preds.cpu(), conf_threshold=0.5) 
            decoded_targets = decode_targets(targets.cpu())

            # compute mAP
            map_metric = MeanAveragePrecision(box_format="xyxy") 
            map_metric.update(decoded_preds, decoded_targets)
            map_res = map_metric.compute()
            map_50 = map_res["map_50"].item()
            logger.info(f"Sanity Check Final mAP@0.5: {map_50:.4f}")

        # save a checkpoint for a demo app
        ckpt_path = os.path.join(CONFIG["checkpoint_dir"], "sanity_model.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": CONFIG
        }, ckpt_path)
        logger.info(f"Zapisano checkpoint: {ckpt_path}")

        # save the summary to TensorBoard
        writer.add_hparams(
            {"lr": CONFIG["learning_rate"], "batch_size": CONFIG["batch_size"]},
            {"hparam/final_loss": loss.item(), "hparam/mAP_50": map_50}
        )

    writer.close()


if __name__ == "__main__":
    main()