"""Single-class RetinaNet screen and readout localisers."""
import torch
from torch import nn
from torchvision.models.detection import RetinaNet_ResNet50_FPN_V2_Weights,retinanet_resnet50_fpn_v2
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.transforms.functional import to_tensor

RESOLUTION={"screen":[640,960],"reading":[320,480]}
COCO_SHA="5905b1c544219215e544dbe319720397bc4e68de61a733a59350d7976645b769"


def make_region(stage,pretrained):
    low,high=RESOLUTION[stage]
    kwargs=dict(min_size=low,max_size=high,score_thresh=.05,nms_thresh=.5,detections_per_img=25,topk_candidates=200)
    if pretrained:
        model=retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1,**kwargs)
        transfer=model.head.classification_head
        head=RetinaNetClassificationHead(256,model.anchor_generator.num_anchors_per_location()[0],1,
                                         norm_layer=lambda size:nn.GroupNorm(32,size))
        head.conv.load_state_dict(transfer.conv.state_dict())
        model.head.classification_head=head
    else:
        model=retinanet_resnet50_fpn_v2(weights=None,weights_backbone=None,num_classes=1,**kwargs)
    model.head.classification_head.conv.add_module("task_dropout",nn.Dropout2d(.10))
    return model


def boxes_from(output,stage):
    return [{"xyxy":box,"score":score,"class":stage} for box,score in zip(output["boxes"].tolist(),output["scores"].tolist())]


class RegionDetector:
    def __init__(self,weights,stage,device="cuda"):
        state=torch.load(weights,map_location="cpu",weights_only=True)
        if state["config"]["stage"]!=stage:
            raise ValueError("Localiser was trained for a different stage")
        self.model=make_region(stage,False)
        self.model.load_state_dict(state["state_dict"])
        self.device=torch.device(device)
        self.model.to(self.device).eval()
        self.stage=stage
        self.threshold=state["validation"]["threshold"]
        self.checkpoint_epoch=state["epoch"]

    @torch.inference_mode()
    def detect(self,im):
        return boxes_from(self.model([to_tensor(im).to(self.device)])[0],self.stage)
