import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as F


KITTI_CLASSES = {
    0: "Car",
    1: "Van",
    2: "Truck",
    3: "Pedestrian",
    4: "Person_sitting",
    5: "Cyclist",
    6: "Tram",
    7: "Misc"
}

# load and prepare KITTI Dataset
class KittiDataset(Dataset):
    def __init__(self, images_dir, labels_dir):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.image_files = sorted([
            f for f in os.listdir(images_dir)   
            if f.endswith((".jpg", ".png"))
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        # get label path (<image name>.txt)
        base_name = os.path.splitext(img_name)[0]
        lbl_path = os.path.join(self.labels_dir, f"{base_name}.txt")

        # Load an image as RGB
        img = Image.open(img_path).convert("RGB") 
        img_w, img_h = img.size

        boxes = []
        labels = []

        # 2. Wczytanie i konwersja ramek z formatu YOLO na piksele [x_min, y_min, x_max, y_max]
        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cls_id = int(float(parts[0])) # id of the class
                    x_c, y_c, w, h = map(float, parts[1:5]) # position and dimensions of the marking

                    # convert coordinates from YOLO format to PyTorch format
                    # YOLO: (x_c, y_c, w, h), (x_c, y_c): center of the rectangle, (w, h) = w/h of rectangle divided by w/h of image 
                    x_min = (x_c - w / 2.0) * img_w # (x_min, y_min) - left upper corner
                    y_min = (y_c - h / 2.0) * img_h
                    x_max = (x_c + w / 2.0) * img_w # (x_max, y_max) - right lower corner
                    y_max = (y_c + h / 2.0) * img_h

                    boxes.append([x_min, y_min, x_max, y_max])
                    labels.append(cls_id + 1)   # +1 because in torchvision the class 0 always means a background.
                                                # In the dataset 0 is a car, so all cars would be ignored by a model.

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64),
        }

        img_tensor = F.to_tensor(img) # convert image to a PyTorch tensor format 
        return img_tensor, target

# Funkcja pomocnicza dla DataLoadera (obrazy w detekcji mogą mieć różną liczbę ramek)
def collate_fn(batch):
    return tuple(zip(*batch))