import re


def naturalSort(s: str) -> list[int | str]:
    """
        Natural sort used to sort files by their filename in natural order.
        Used only for direct inference of the models.
    """
    a = re.compile('([0-9]+)')
    return [int(text)
            if text.isdigit()
            else text.lower()
            for text in re.split(a, s)]
