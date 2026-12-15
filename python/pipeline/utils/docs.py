import uuid
from io import BytesIO
from ebooklib import epub
from PIL import Image
import numpy as np
from pipeline.utils.XYCut import XYCut
from anyascii import anyascii
from utils.consts import DocType
from numpy.typing import NDArray
from pipeline.utils.page import Page
from utils.messages import MessageTypes, Message
from typing import Callable
from pipeline.utils.docElement import DocElement
from pathlib import Path


def getPaginationLevels(
        prof: NDArray[np.float16]
        ) -> tuple[float, float, float, float]:
    """
        Predict approximate pagination levels from the vertical profile
    """
    profile: NDArray[np.int8] = (prof > 0.5).astype(np.int8)
    edges: NDArray[np.int8] = np.diff(
                np.pad(profile, (1, 1), constant_values=0)
            ).astype(np.int8)
    headerStart: float = np.where(edges == 1)[0][0] / 1000
    headerEnd: float = np.where(edges == -1)[0][0] / 1000
    footerStart: float = np.where(edges == 1)[0][-1] / 1000
    footerEnd: float = np.where(edges == -1)[0][-1] / 1000
    if headerEnd > 0.1:
        headerStart = 0
        headerEnd = 0
    if footerStart < 0.9:
        footerStart = 0
        footerEnd = 0
    return headerStart, headerEnd, footerStart, footerEnd


def createImageBuffer(data: Image.Image) -> BytesIO:
    """
        Helper used for creating image buffers
    """
    buffer = BytesIO()
    data.save(buffer, format='JPEG')
    return buffer


def getResizedImage(img: Image.Image):
    """
        Helper that resizes images
    """
    minSize = 512
    w, h = img.size
    smallest = min(w, minSize)
    if smallest != w:
        img.thumbnail((smallest, h), Image.Resampling.LANCZOS)


def getPageElements(page: Page) -> list[DocElement]:
    """
        Create DocElements from specific page elements
    """
    elements: list[DocElement] = []
    for segment in page.texts:
        text = " ".join(segment["text"])
        elements.append(DocElement(DocType.TEXT, segment["coords"], text))
    for segment in page.titles:
        text = " ".join(segment["text"])
        elements.append(
            DocElement(
                DocType.TITLE, segment["coords"],
                {"text": text, "prob": segment["prob"]}))
    img = page.image
    for coords in page.images:
        crop = img.crop(coords)
        elements.append(DocElement(DocType.IMAGE, coords, crop))
    for coords in page.formulas:
        crop = img.crop(coords)
        elements.append(DocElement(DocType.FORMULA, coords, crop))
    return elements


def checkForPaginationElements(
        paginationProfile: tuple[float, float, float, float],
        elementCoords: tuple[int, int, int, int],
        h: int) -> bool:
    """
        Check if a specific elements is within the pagination area
    """
    headerStart, headerEnd, footerStart, footerEnd = paginationProfile
    headerMiddle = (headerStart+headerEnd) / 2
    footerMiddle = (footerStart+footerEnd) / 2
    middle = (elementCoords[1] + elementCoords[3]) / (2 * h)
    headDist = abs(middle-headerMiddle)
    footDist = abs(middle-footerMiddle)
    insideHead = middle >= headerStart and middle <= headerEnd
    insideFoot = middle >= footerStart and middle <= footerEnd
    return (headDist < 0.03 or footDist < 0.03 or insideHead or insideFoot)


class EpubParser:
    """
        Class used for processing epub related work
    """
    def __init__(self) -> None:
        self.book = epub.EpubBook()
        self.title: str = ""
        self.parts: list[str] = []
        self.chapters: list[epub.EpubHtml] = []
        self.chapterName: str | None = None
        self.count: dict[str, int] = {"image": 0, "formula": 0}

    def addToPage(self, element: DocElement):
        """
            Document type dispatch that parses content from specific types
        """
        value: None | str = None
        match element.docType:
            case DocType.TITLE:
                value = self.processTitle(element)
            case DocType.TEXT:
                value = self.processText(element)
            case DocType.IMAGE:
                value = self.processImage(element, "image")
            case DocType.FORMULA:
                value = self.processImage(element, "formula")
            case _:
                value = None
        if value is not None:
            self.parts.append(value)

    def passImageToEpub(self, buffer: BytesIO, filename: str):
        """
            Pass the image binary into the epub object
        """
        image = epub.EpubImage(
            uid=f"Obraz-{filename}",
            file_name=f"Images/{filename}",
            media_type="image/jpeg",
            content=buffer.getvalue())
        self.book.add_item(image)

    def compileChapter(self, newName: str | None = None, force: bool = False):
        """
            Process the current chapter and add it to the list.
            Requires the name of the next chapter.
        """
        if force and self.chapterName is None:
            self.chapterName = "No titles"
        if self.chapterName is not None:
            if not self.parts:
                return
            chapter = epub.EpubHtml(
                        title=self.chapterName,
                        file_name=f"Text/chapter{len(self.chapters)+1}.xhtml")
            chapter.content = "".join(self.parts)
            self.book.add_item(chapter)
            self.chapters.append(chapter)
            self.parts = []
        self.chapterName = newName

    def parseFirstPage(self, firstPage: Page):
        """
            Special function that does first-page-specific processing
        """
        title = "NoTitle"
        titles: list[str] = []
        for segment in firstPage.titles:
            text = " ".join(segment["text"])
            titles.append(text)
        if titles:
            title = "-".join(titles)
        self.title = anyascii(title)
        img: Image.Image = firstPage.image
        getResizedImage(img)
        buffer = createImageBuffer(img)
        self.book.set_cover("Images/cover.jpeg", buffer.getvalue())
        self.parts.append(self.processImageMeta("cover.jpeg", "image"))

    def processTitle(self, element: DocElement) -> str:
        """
            Process dispatched title object
        """
        text = element.data["text"].strip()
        if text and text != "":
            if element.data["prob"] > 0.8:
                self.compileChapter(text)
                return f"<h1>{text}</h1>"
            return f"<h2>{text}</h2>"
        return ""

    def processText(self, element: DocElement) -> str:
        """
            Process dispatched text object
        """
        return f"<p>{element.data}</p>"

    def processImageMeta(self, filename: str, name: str) -> str:
        """
            Get image specific markup
        """
        self.count[name] += 1
        return (f"<img src='../Images/{filename}'"
                f"alt='{name} {self.count[name]}'"
                "sizes='100vw'/>")

    def processImage(self, element: DocElement, name: str) -> str:
        """
            Process dispatched image object
        """
        image: Image.Image = element.data
        getResizedImage(image)
        filename = f"image-{uuid.uuid4().hex}.jpeg"
        buffer = createImageBuffer(image)
        self.passImageToEpub(buffer, filename)
        return self.processImageMeta(filename, name)

    def prepareEPUBFile(self, outputPath: Path) -> str:
        """
            Add all chapters into the book, prepare the spine,
            create the book and return a proposed filename
        """
        self.compileChapter(force=True)
        self.book.toc = tuple(self.chapters)
        self.book.add_item(epub.EpubNcx())
        self.book.add_item(epub.EpubNav())
        self.book.spine = ["nav", *self.chapters]
        filename: str = f"{self.title}.epub"
        epub.write_epub(outputPath, self.book)
        return filename


class Document:
    """
        Class that represents the single epub file
    """
    def __init__(self, pages, outputPath: Path) -> None:
        self.pages: list[Page] = pages
        self.parser = EpubParser()
        self.outputPath = outputPath

    def getProfiles(self, num: int) -> NDArray[np.float16]:
        """
            Get mean vertical profile from all the passed pages
        """
        profiles: list[NDArray[np.bool]] = []
        num = min(len(self.pages)-1, num)
        for page in self.pages[:num]:
            profiles.append(page.mapYProfile())
        return np.mean(profiles, axis=0).astype(np.float16)

    def process(self, callback: Callable[[Message], None] | None):
        """
            Process all the elements found in pages and add
            them to the book in reading order with extra processing.
        """
        if len(self.pages) > 2:
            profile = self.getProfiles(50)
            paginationProfile = getPaginationLevels(profile)
        else:
            paginationProfile = (0, 0, 0, 0)
        self.parser.parseFirstPage(self.pages[0])
        for i, page in enumerate(self.pages[1:]):
            elements: list[DocElement] = getPageElements(page)
            img = page.image
            w, h = img.size
            elements = XYCut(elements, w, h,  1)
            for el in elements:
                if (checkForPaginationElements(
                        paginationProfile,
                        el.coords,
                        h)):
                    continue
                self.parser.addToPage(el)
            if callback:
                progress = i/(len(self.pages)-1)
                msg = Message(MessageTypes.ProcessingEpub, progress)
                callback(msg)

    def createEBook(self) -> str:
        """
            Create the ebook file and pass a proposed filename.
        """
        filename = self.parser.prepareEPUBFile(self.outputPath)
        return filename
