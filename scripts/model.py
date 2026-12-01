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
    
    