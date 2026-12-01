# TEST script to draw a rectangle markings on images

import torchvision.transforms.functional as F
from dataset import KITTI_CLASSES, KittiDataset
from PIL import ImageDraw

# IMPORTANT! Set pathes. 
ds = KittiDataset(images_dir="../data/images", labels_dir="../data/labels")
img_tensor, target = ds[0]

img_pil = F.to_pil_image(img_tensor)
draw = ImageDraw.Draw(img_pil)

for box, label_id in zip(target["boxes"], target["labels"]):
    x_min, y_min, x_max, y_max = box.tolist()
    cls_name = KITTI_CLASSES.get(label_id.item() - 1, str(label_id.item()))
    
    draw.rectangle([x_min, y_min, x_max, y_max], outline="red", width=3)
    draw.text((x_min + 4, max(0, y_min - 12)), cls_name, fill="yellow")

img_pil.save("../data/outputs/test_bbox.jpg")
print("Saved preview in outputs/test_bbox.jpg")