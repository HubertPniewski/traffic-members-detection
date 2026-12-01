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
    def __init__(self, images_dir, labels_dir, img_size=(256, 512), grid_size=(8, 16)):
            self.images_dir = images_dir
            self.labels_dir = labels_dir
            self.img_h, self.img_w = img_size
            self.grid_y, self.grid_x = grid_size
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

        # Load an image as RGB and resize it 
        img = Image.open(img_path).convert("RGB")
        img = img.resize((self.img_w, self.img_h))
        img_tensor = F.to_tensor(img)
        
        # Empty grid of labels [8, 16, 6]
        target_grid = torch.zeros((self.grid_y, self.grid_x, 6), dtype=torch.float32)

        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cls_id = int(float(parts[0])) # id of the class
                    x_c, y_c, w, h = map(float, parts[1:5]) # position and dimensions of the marking
                    
                    # Determine which cell the center of the object belongs to
                    gx = min(int(x_c * self.grid_x), self.grid_x - 1)
                    gy = min(int(y_c * self.grid_y), self.grid_y - 1)

                    # local offset inside the cell [0.0 - 1.0]
                    x_offset = (x_c * self.grid_x) - gx
                    y_offset = (y_c * self.grid_y) - gy
                    
                    if target_grid[gy, gx, 0] == 0:
                        target_grid[gy, gx] = torch.tensor([1.0, x_offset, y_offset, w, h, float(cls_id)])

        return img_tensor, target_grid
