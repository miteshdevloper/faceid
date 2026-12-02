"""faceid - a tiny, strong, fully local face recognition stack.

Pipeline:  YuNet (detect + 5 landmarks)  ->  SFace (128-D embedding)  ->  gallery match
"""

from .detect import Face, FaceDetector
from .embed import FaceEmbedder
from .gallery import FaceGallery, Match

__version__ = "1.0.0"
__all__ = ["Face", "FaceDetector", "FaceEmbedder", "FaceGallery", "Match", "__version__"]
