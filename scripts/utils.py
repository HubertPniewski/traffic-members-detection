import torch

# convert a model output ([Batch_size, 8, 16, 13]) to a list of dictionaries required by torchmetrics and demo app
def decode_predictions(preds, conf_threshold=0.5, img_size=(256, 512)):
    img_h, img_w = img_size
    batch_size, grid_y, grid_x, _ = preds.shape
    results = []

    for b in range(batch_size):
        boxes, scores, labels = [], [], []
        # logits to probabilities
        obj_probs = torch.sigmoid(preds[b, ..., 0])
        box_preds = torch.sigmoid(preds[b, ..., 1:5])
        cls_probs = torch.softmax(preds[b, ..., 5:], dim=-1)

        for gy in range(grid_y):
            for gx in range(grid_x):
                obj_conf = obj_probs[gy, gx].item()
                if obj_conf >= conf_threshold: # take only those cells, where the chance of any object existing is above conf_threshold
                    cls_conf, cls_id = torch.max(cls_probs[gy, gx], dim=0) # select the class with the highest probability
                    total_score = obj_conf * cls_conf.item() # total score (confidence of the existance of any object * confidence of class)

                    # convert grid coordinates to standard pixel coordinates
                    x_off, y_off, w, h = box_preds[gy, gx].tolist()
                    x_c = (gx + x_off) / grid_x
                    y_c = (gy + y_off) / grid_y

                    # convert coordinates (from the center of the image to a left upper corner and a right lower corner),
                    # max - make sure that the annotations doesn't extend beyond the image outline
                    x_min = max(0.0, (x_c - w / 2.0) * img_w)
                    y_min = max(0.0, (y_c - h / 2.0) * img_h)
                    x_max = min(float(img_w), (x_c + w / 2.0) * img_w)
                    y_max = min(float(img_h), (y_c + h / 2.0) * img_h)

                    boxes.append([x_min, y_min, x_max, y_max])
                    scores.append(total_score)
                    labels.append(cls_id.item())

        # creating a dictionary for torchmetrics
        results.append({
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "scores": torch.tensor(scores, dtype=torch.float32) if scores else torch.zeros((0,)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
        })
    return results

# convert the original data annotations in [Batch_size, 8, 16, 6] format to a format fitting torchmetrics (for mAP)
# the same idea as decode_predictions() function
def decode_targets(targets, img_size=(256, 512)):
    img_h, img_w = img_size
    batch_size, grid_y, grid_x, _ = targets.shape
    results = []

    for b in range(batch_size):
        boxes, labels = [], []
        for gy in range(grid_y):
            for gx in range(grid_x):
                if targets[b, gy, gx, 0] == 1.0:
                    _, x_off, y_off, w, h, cls_id = targets[b, gy, gx].tolist()
                    x_c = (gx + x_off) / grid_x
                    y_c = (gy + y_off) / grid_y

                    x_min = (x_c - w / 2.0) * img_w
                    y_min = (y_c - h / 2.0) * img_h
                    x_max = (x_c + w / 2.0) * img_w
                    y_max = (y_c + h / 2.0) * img_h

                    boxes.append([x_min, y_min, x_max, y_max])
                    labels.append(int(cls_id))

        results.append({
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4)),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
        })
    return results