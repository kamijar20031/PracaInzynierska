percent = 0.75

COCO_TEST = f"../test_{percent}.json"
COCO_TRAIN = f"../train_{percent}.json"
COCO_VAL = f"../val_{percent}.json"
IMG_SUBFOLDER = f"../PNG_SPLIT_{percent}"

SIZE = 416
CLASSES = 5

epochs = 100
lr = 0.0005
patience = 10
batch_size = 16
workers = 10
