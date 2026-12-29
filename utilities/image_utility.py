import io
import os
from typing import Protocol, BinaryIO

import pillow_heif
from PIL import Image

pillow_heif.register_heif_opener()

class File(Protocol):
    filename: str
    stream: BinaryIO

class FileWrapper:
    def __init__(self, buffer, file: File):
        self.stream = buffer
        self.filename = file.filename


def clean_image(file: File):
    """
    Re-save an image without its hidden details (EXIF, which can include location).
    HEIC photos become JPEG, because OpenCV and most browsers cannot open HEIC.

    Returns:
        tuple: the new file, and the extension to store it with

    Raises:
        an error from Pillow if the file is not a readable image
    """
    file.stream.seek(0)
    img = Image.open(file.stream)
    img_format = img.format
    _, ext = os.path.splitext(file.filename or "")
    options = {}

    if img_format == 'HEIF':
        img_format = 'JPEG'
        ext = '.jpg'
        # Without its colour profile, an iPhone photo would show the wrong colours
        options['icc_profile'] = img.info.get('icc_profile')
        if img.mode != 'RGB':  # Converting makes a copy, which a small server feels
            img = img.convert('RGB')
    elif not ext or ext.lower() in ('.heic', '.heif'):
        # Named as HEIC but really another format
        ext = '.jpg' if img_format == 'JPEG' else f'.{img_format.lower()}'

    buffer = io.BytesIO()
    img.save(buffer, format=img_format, quality=95, **options)
    buffer.seek(0)
    return FileWrapper(buffer, file), ext
