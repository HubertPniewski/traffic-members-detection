import json
import requests
from PIL import Image
import os


records_to_read = 3  # number of records to read


with open("../data/kitti.ndjson") as f:
    data_info = json.loads(f.readline())
    adnotations_classes = data_info["class_names"]
    
    if (not os.path.exists("../data/images")):
            os.mkdir("../data/images")
    if (not os.path.exists("../data/labels")):
            os.mkdir("../data/labels")
    
    for i in range(records_to_read):
        record_data = json.loads(f.readline())
        url = record_data["url"]
        img = requests.get(url).content
        print(f"../data/images/{record_data["file"]}")
        
        with open(f"../data/images/{record_data["file"]}", 'wb') as img_file:
            img_file.write(img)
            
        annotations = record_data["annotations"]["boxes"]
            
        base_name = os.path.splitext(record_data["file"])[0]
        with open(f"../data/labels/{base_name}.txt", "w") as label_file:
            for a in annotations:
                cls_id = int(a[0])
                coords = " ".join(f"{x:.6f}" for x in a[1:])
                label_file.write(f"{cls_id} {coords}\n")

