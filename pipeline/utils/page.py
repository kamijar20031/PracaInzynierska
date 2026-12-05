from PIL import Image, ImageOps
from scipy import ndimage
from zdania.model.modelManager import OCRModelManager
import random
import cv2
from segmenty.UNet.inferenceUtils.others import resizePred
from segmenty.UNet.inferenceUtils.postprocessing import *

def detectTextLines(crop):
    gray = np.array(crop.convert("L"))
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 23, 15).astype(bool)
    # img = Image.fromarray(binary)
    # ran = random.random()
    # img.save(f"temp/{ran}-basic.png")
    binary = ndimage.binary_dilation(binary, structure=np.ones((1, 5), dtype=bool),iterations=2)
    binary = ndimage.binary_erosion(binary, structure=np.ones((3, 1), dtype=bool),iterations=3)
    binary = ndimage.binary_dilation(binary, structure=np.ones((1, 9), dtype=bool),iterations=7)
    binary = ndimage.binary_opening(binary, structure=np.ones((2, 15), dtype=bool))
    blurred = ndimage.gaussian_filter(binary.astype(float), sigma=2)
    binary = blurred > 0.4
    labels, num_lines = ndimage.label(binary)
    dilated_labels = labels.copy()
    
    for i in range(1, num_lines + 1):
        line = labels == i
        pixels = np.count_nonzero(line)
        if pixels<500:
            continue
        dilated = ndimage.binary_dilation(line, structure=np.ones((3, 3)), iterations=3)
        # MUSI BYC DILATED_LABELS==0, BO INACZEJ NADPISZE INNE
        dilated_labels[dilated & (dilated_labels == 0)] = i
    lines = [(x.start,y.start,x.stop,y.stop) for y, x in ndimage.find_objects(dilated_labels)]
    return lines

def sortTextLines(lines):
    i=0
    groups = []
    while i < len(lines):
        start = lines[i]
        group = [start]
        for box in lines[i+1:]:
            coverage = lineOverlap(start, box)
            if coverage>=0.4:
                group.append(box)
                lines.remove(box)
        group.sort(key=lambda box: box[0])
        groups.append(group)
        i+=1
    groups.sort(key=lambda group: group[0][1])
    newLines = []
    [newLines.extend(group) for group in groups]
    return newLines

def lineOverlap(a, b):
    inters = max(0, min(a[3],b[3]) - max(a[1], b[1]))
    h = min(a[3]-a[1], b[3]-b[1])
    return inters/h


class Page:
    
    def mapYProfile(self):
        yProfile = np.zeros(self.image["res"][1], dtype=np.float32)
        for image in self.images:
            x, y, x1, y1 = image
            yProfile[y:y1]=1
        for formula in self.formulas:
            x, y, x1, y1 = formula
            yProfile[y:y1]=1
        for text in self.texts:
            x, y, x1, y1 = text["coords"]
            yProfile[y:y1]=1
        for text in self.titles:
            x, y, x1, y1 = text["coords"]
            yProfile[y:y1]=1
        normalized = np.interp(np.linspace(0,self.image["res"][1] - 1, 1000), np.arange(self.image["res"][1]), yProfile)
        return normalized

    def passData(self, img, predictions):
        self.pred = predictions
        with Image.open(img).convert("RGBA") as im:
            self.image = {"file": img, "res": im.size}
        self.texts = []
        self.titles = []
        self.images = []
        self.formulas = []
    
    def extractElements(self):
        texts, titles, formulas, images = extractElements(self.pred, self.image["res"])
        self.images = images
        self.texts = texts
        self.titles = titles
        self.formulas = formulas

    def predictTextLines(self):
        image = Image.open(self.image["file"]).convert("RGB")
        texts = [*self.texts, *self.titles]
        linesSizes = []
        linesToProcess = []
        textLines = []
        for segment in texts:
            cropped = image.crop(segment["coords"])
            lines = detectTextLines(cropped)
            lines = sortTextLines(lines)
            count = 0
            for (lx1, ly1, lx2, ly2) in lines:
                height = ly2-ly1
                width = lx2-lx1
                if height>8 and width>5 and height*width>1000:
                    line = cropped.crop((lx1, ly1, lx2, ly2))
                    line = ImageOps.expand(line, border=int(height/4), fill="white")
                    linesToProcess.append(line)
                    count+=1
            linesSizes.append(count)
        textBatchSize = 16
        for i in range(0, len(linesToProcess), textBatchSize):
            batched = linesToProcess[i:i+textBatchSize]
            textsTemp = OCRModelManager.getTextFromImages(batched)
            textLines.extend(textsTemp)
            # print(f"{text}")
            # line.save(f"temp/segment-{j}-text-{i}.png")
        count = 0
        for segment, numLines in zip(texts, linesSizes):
            segment["text"] = textLines[count:numLines+count]
            count += numLines


    def processImage(self):
        self.pred = resizePred(self.image["res"], self.pred)
        self.extractElements()
        self.predictTextLines()

