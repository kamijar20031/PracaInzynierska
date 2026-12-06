import uuid
from io import BytesIO
from ebooklib import epub
from PIL import Image
import cv2
import numpy as np
from pipeline.utils.XYCut import *
from anyascii import anyascii
from utils.consts import *

def createImageData(data, filename):
    buffer= BytesIO()
    data.save(buffer, format="PNG")
    image = epub.EpubImage(uid=f"Obraz-{filename}", file_name=f"Images/{filename}", media_type="image/png", content=buffer.getvalue())
    Document.addImage(image)

def addResponsiveImageVersions(data, sizes):
    variants = []
    w,h = data.size
    for width in sizes:
        if w<width:
            break
        copy = data.copy()
        copy.thumbnail((width, h), Image.Resampling.LANCZOS)
        variants.append(copy)
    return variants

# Całość praktycznie do przepisania, zeby Document nie byl statycznym obiektem ani singletonem

class DocPart:
    def __init__(self, data, coords):
        self.data = data
        self.coords = coords
        
    def __str__(self):
        return f"Coords: {self.coords}"


class DocImage(DocPart):
    num=0
    def __init__(self, data, coords):
        super().__init__(data, coords)
        self.type="image"
    def __repr__(self):
        return f"Image: {super().__str__()}"

    def addToPage(self):
        DocImage.num+=1
        minSize = 512
        w, h = self.data.size
        smallest = min(w, minSize)
        base = f"image-{uuid.uuid4().hex}"
        name = f"{base}-{smallest}.png"
        if smallest!=w:
            self.data.thumbnail((smallest, h), Image.Resampling.LANCZOS)
        createImageData(self.data, name)

        return f"<img src='../Images/{name}'  alt='Obraz {DocImage.num}' sizes='100vw'/>"


class DocFormula(DocPart):
    num=1
    def __init__(self, data, coords):
        super().__init__(data, coords)
        self.type="formula"
    def __repr__(self):
        return f"Image: {super().__str__()}"

    def addToPage(self):
        DocFormula.num+=1
        sizes = [512,768,1024]
        w = self.data.size[0]
        variants = addResponsiveImageVersions(self.data, sizes)
        base = f"formula-{uuid.uuid4().hex}"
        for i, variant in enumerate(variants):
            name = f"{base}-{sizes[i]}.png"
            createImageData(variant, name)
        smallest = min(w, sizes[0])
        if smallest==w:
            name = f"{base}-{w}.png"
            createImageData(self.data, name)
        srcset = ""
        if len(variants)!=0:
            srcset = ", ".join([f"../Images/{base}-{width}.png {width}w" for width in sizes[:len(variants)]])
            srcset = f"srcset='{srcset}'"
        return f"<img src='../Images/{base}-{smallest}.png'  alt='Wzór {DocFormula.num}' {srcset} sizes='100vw'/>"




class DocText(DocPart):
    def __init__(self, data, coords):
        super().__init__(data, coords)
        self.type="text"
    def __repr__(self):
        return f"Text: {super().__str__()}"

    def addToPage(self):
        return f"<p>{self.data}</p>"

class DocTitle(DocPart):
    def __init__(self, data, coords, prob, book):
        super().__init__(data, coords)
        self.type="title"
        self.prob=prob
        self.book=book

    def __repr__(self):
        return f"Title: {super().__str__()}"

    def addToPage(self):
        text = self.data.strip()
        if text and text!="":
            if self.prob>0.8:
                Document.compileChapter(text)
                return f"<h1>{text}</h1>"
        return f"<h2>{text}</h2>"

class Document:
    @classmethod
    def init(cls, pages):
        cls.pages = pages
        cls.parts = []
        cls.book = epub.EpubBook()
        cls.title = ""
        cls.chapterName = None
        cls.chapNum = 0
        cls.chapters = []

    @classmethod
    def addImage(cls, image):
        cls.book.add_item(image)

    @classmethod
    def getProfiles(cls, num):
        profiles = []
        num = min(len(cls.pages)-1, num)
        for page in cls.pages[:num]:
            profiles.append(page.mapYProfile())
        return np.mean(profiles, axis=0)

    @classmethod
    def process(cls):
        profile = cls.getProfiles(50)
        profile = (profile>0.5).astype(np.int8)
        edges = np.diff(np.pad(profile, (1,1), constant_values=False))
        headerStart = np.where(edges==1)[0][0]/1000
        headerEnd = np.where(edges==-1)[0][0]/1000
        footerStart = np.where(edges==1)[0][-1]/1000
        footerEnd = np.where(edges==-1)[0][-1]/1000
        if headerEnd>0.1:
            headerStart = 0
            headerEnd = 0
        if footerStart<0.9:
            footerStart = 0
            footerEnd = 0
        firstPage = cls.pages[0]
        title = "NoTitle"
        titles = []
        for segment in firstPage.titles:
            text = " ".join(segment["text"])
            titles.append(text)
        if titles:
            title = "-".join(titles)
        cls.title = anyascii(title)
        img = firstPage.image
        w, h = img.size
        element = DocImage(img, (0,0,w,h))
        buffer= BytesIO()
        img.save(buffer, format="PNG")
        cls.book.set_cover("Images/cover.jpg", buffer.getvalue())
        cls.parts.append(element.addToPage())
        for page in cls.pages[1:]:
            elements = []
            # Moze pozniej mozna dodac jakas bardziej skomplikowana logike łączenia linijek
            for segment in page.texts:
                text = " ".join(segment["text"])
                elements.append(DocText(text, segment["coords"]))
            for segment in page.titles:
                text = " ".join(segment["text"])
                elements.append(DocTitle(text, segment["coords"], segment["prob"], cls.book))
            img = page.image
            for image in page.images:
                crop = img.crop(image)
                elements.append(DocImage(crop, image))
            for formula in page.formulas:
                crop = img.crop(formula)
                elements.append(DocFormula(crop, formula))
            w, h = img.size
            
            temp = elements
            elements = XYCut(elements, w, h,  1)
            for el in elements:
                headerMiddle = (headerStart+headerEnd)/2
                footerMiddle = (footerStart+footerEnd)/2
                middle = (el.coords[1]+el.coords[3])/(2*h)
                headDist = abs(middle-headerMiddle)
                footDist = abs(middle-footerMiddle)
                insideHead = middle>=headerStart and middle<=headerEnd
                insideFoot = middle>=footerStart and middle<=footerEnd
                if (headDist<0.03 or footDist<0.03 or insideHead or insideFoot):
                    continue
                element = el.addToPage()
                cls.parts.append(element)
    
    @classmethod
    def compileChapter(cls, newName=None):
        if cls.chapNum != 0:
            if not cls.parts:
                return
            chapter = epub.EpubHtml(title=cls.chapterName, file_name=f"Text/chapter{cls.chapNum}.xhtml")
            chapter.content = "".join(cls.parts)
            cls.book.add_item(chapter)
            cls.chapters.append(chapter)
            cls.parts = []
        cls.chapNum+=1
        cls.chapterName = newName

    @classmethod
    def createEBook(cls):
        cls.compileChapter()
        cls.book.toc = tuple(cls.chapters)
        cls.book.add_item(epub.EpubNcx())
        cls.book.add_item(epub.EpubNav())
        cls.book.spine = ["nav", *cls.chapters]
        filename = RESULT_FOLDER / f"{cls.title}.epub" 
        epub.write_epub(filename, cls.book)
        return filename