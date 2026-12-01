import torch
import torch.nn as nn
import torchvision.models as models


# The model
class KittiGridDetector(nn.Module):
    def __init__(self, num_classes=8, freeze_backbone=False):
        super().__init__()
        self.num_classes = num_classes # number of detectable classes
        
        # Feature extractor (ResNet18 (CNN) without avgpool i fc). 
        weights = models.ResNet18_Weights.DEFAULT
        resnet = models.resnet18(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2]) # cutting away avgpool and fc
        
        # Ddisabling learning of the ResNet18 backbone layers. The only trained layers will be the layers of custom detection head.
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False


        # Custom detection head (512 features to 1 + 4 + num_classes)
        
        # Number of out_channels:
        # 1 - probability of any object existing in an area
        # 4 - annotation placement (4 coordinates)
        # num_classes - raw class scores (logits) for each of the 8 KITTI classes
        out_channels = 1 + 4 + num_classes 
        
        # get the number of outputs from ResNet18 backbone (should be 512)
        in_channels = resnet.fc.in_features
        
        self.head = nn.Sequential( # Sequentional - creates a sequence of layers and forwards data between them
            # convolutional layer (in_channels inputs, 256 outputs, kernel_size=3 - checks the field and it's neighbours, padding of zeroes)
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1), 
            # batch normalization (to avg close to 0 and standard deviation close to 1)
            nn.BatchNorm2d(256), 
            # activation function
            nn.ReLU(inplace=True),
            # convolutional layer (256 inputs, out_channels outputs, kernel_size=1 - checks only the one field)
            nn.Conv2d(256, out_channels, kernel_size=1)
        )

    # forward automatically called by PyTorch during the training phase
    def forward(self, x):
        # Put data trough the backbone layers (ResNet18) 
        features = self.backbone(x)          # [Batch_size, 512, 8, 16] for input 256x512
        # then trough the custom head
        out = self.head(features)            # [Batch_size, 13, 8, 16]
        return out.permute(0, 2, 3, 1)       # just a sequence change [Batch_size, 13, 8, 16] -> [Batch_size, 8, 16, 13] 
    

# Loss function
class DetectionLoss(nn.Module):
    def __init__(self, lambda_box=5.0, lambda_noobj=0.5):
        super().__init__()
        self.lambda_box = lambda_box     # error weights for grid cells with detected objects
        self.lambda_noobj = lambda_noobj # error weights for grid cells with no detected objects
        self.bce = nn.BCEWithLogitsLoss(reduction="none")   # binary cross entropy (error of object detection (is/isn't))
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none")  # square adnotation coordinates placement error 
        self.ce = nn.CrossEntropyLoss(reduction="none")     # cross entropy (object classification error)

    def forward(self, preds, targets):
        """
        preds:   [Batch_size, 8, 16, 13] -> [obj_logit, x_off, y_off, w, h, class_logits(8)]
        targets: [Batch_size, 8, 16, 6]  -> [obj_mask(0/1), x_off, y_off, w, h, class_id(0..7)]
        """
        obj_mask = targets[..., 0] == 1.0   # cells with an object
        noobj_mask = targets[..., 0] == 0.0 # empty cells 

        # a loss for object existance (if any detectable object exists at all) 
        obj_loss = self.bce(preds[..., 0], targets[..., 0]) # compare prediction (preds) to the expected value (targets)
        loss_obj = obj_loss[obj_mask].mean() if obj_mask.any() else 0.0 # did model actually found existing objects?
        loss_noobj = obj_loss[noobj_mask].mean() if noobj_mask.any() else 0.0 # didn't model make up some objects?

        # annotation coordinates and classification loss (only for detected objects, from obj_mask)
        if obj_mask.any():
            # annotation coordinates loss
            pred_boxes = torch.sigmoid(preds[..., 1:5]) # extract coords from preds and map with sigmoid to [0.0, 1.0] range
            target_boxes = targets[..., 1:5] # extract the target coordinates 
            loss_box = self.smooth_l1(pred_boxes[obj_mask], target_boxes[obj_mask]).mean() # count the loss for the coordinates

            # classification loss
            pred_cls = preds[..., 5:] # extract class predictions
            target_cls = targets[..., 5].long() # extract class targets and convert to int64 (necessary for cross entropy)
            loss_cls = self.ce(pred_cls[obj_mask], target_cls[obj_mask]).mean() # count the loss for the class prediction
        else:
            # for cells with no detected object there's no annotation and classification error:
            loss_box = 0.0
            loss_cls = 0.0

        # count total loss
        total_loss = (
            self.lambda_box * loss_box
            + loss_obj
            + self.lambda_noobj * loss_noobj
            + loss_cls
        )
        return total_loss