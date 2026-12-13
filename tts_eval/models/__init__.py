# Heavy libraries are imported inside each adapter, so a model that is not
# installed does not stop the others.
from . import cairo_tts, namaa, tiny_voca, voicetut  # noqa: F401
