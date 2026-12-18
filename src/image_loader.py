import shutil
import sys
import subprocess
from pathlib import Path


IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
)

VIDEO_EXTENSIONS = (
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
    ".m4v",
    ".qt",
)

TIFF_EXTENSIONS = (".tif", ".tiff")


def _is_relative_to(path, parent):

    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _iter_media_files(input_dir, recursive=True, excluded_dirs=()):
    """Return supported media below ``input_dir`` in a stable order.

    ``Path.rglob`` is deliberately used here so an input directory containing
    arbitrary levels of date, vehicle, or camera folders is handled without
    requiring a fixed directory layout.  Generated output directories are
    excluded before a file is returned, which also prevents a rerun from
    treating copied images or extracted video frames as new input.
    """

    candidates = input_dir.rglob("*") if recursive else input_dir.iterdir()
    excluded_dirs = tuple(Path(directory).resolve() for directory in excluded_dirs)

    files = []
    for path in candidates:
        if not path.is_file():
            continue

        resolved_path = path.resolve()
        if any(_is_relative_to(resolved_path, directory) for directory in excluded_dirs):
            continue

        if path.suffix.lower() in IMAGE_EXTENSIONS + VIDEO_EXTENSIONS:
            files.append(path)

    return sorted(files, key=lambda path: path.as_posix().lower())


def _get_media_files(input_path, recursive=True, excluded_dirs=()):
    """Return the supported media represented by an input directory or file."""

    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTENSIONS + VIDEO_EXTENSIONS:
            return [input_path]
        return []

    if input_path.is_dir():
        return _iter_media_files(
            input_path,
            recursive=recursive,
            excluded_dirs=excluded_dirs
        )

    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def _copy_image(image_path, input_dir, output_image_dir):

    relative_path = image_path.relative_to(input_dir)
    target_path = output_image_dir / relative_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, target_path)
    return [target_path]


def _normalize_16_bit_tiff(image):
    """Return an 8-bit grayscale image from a 16-bit single-channel TIFF.

    Pillow does not consistently support ``Image.point`` for ``I;16`` images.
    Convert the raw pixel values ourselves instead, preserving contrast in
    infrared TIFFs such as IR1_SUB1ACT3F1.tiff.
    """

    from PIL import Image

    byte_order = {
        "I;16B": "big",
        "I;16L": "little",
        "I;16": sys.byteorder,
    }[image.mode]
    raw_pixels = image.tobytes()
    values = [
        int.from_bytes(raw_pixels[index:index + 2], byte_order)
        for index in range(0, len(raw_pixels), 2)
    ]

    minimum = min(values)
    maximum = max(values)
    if maximum == minimum:
        normalized_pixels = bytes(len(values))
    else:
        scale = 255 / (maximum - minimum)
        normalized_pixels = bytes(
            int((value - minimum) * scale) for value in values
        )

    return Image.frombytes("L", image.size, normalized_pixels)


def _convert_tiff_to_png(image_path, input_dir, output_image_dir):
    """Convert TIFF input to an 8-bit RGB PNG suitable for the vision model."""

    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError(
            "Pillow is required to prepare TIFF images. Install dependencies with "
            "`pip install -r requirements.txt`."
        ) from error

    relative_path = image_path.relative_to(input_dir).with_suffix(".png")
    target_path = output_image_dir / relative_path
    target_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as image:
        # Infrared TIFFs are commonly 16-bit, single-channel images. Normalize
        # their stored value range before converting so their visual contrast is
        # retained in the 8-bit RGB image consumed by the vision model.
        if image.mode in {"I;16", "I;16B", "I;16L"}:
            image = _normalize_16_bit_tiff(image)

        image.convert("RGB").save(target_path, "PNG")

    return [target_path]


def _extract_video_frames(
    video_path,
    input_dir,
    output_image_dir,
    frame_interval_seconds
):

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is required to extract video frames but was not found in PATH."
        )

    relative_parent = video_path.relative_to(input_dir).parent
    video_stem = video_path.stem
    frame_dir = output_image_dir / relative_parent / video_stem
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    output_pattern = frame_dir / "frame_%06d.jpg"

    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps=1/{frame_interval_seconds}",
            str(output_pattern)
        ],
        check=True
    )

    frames = sorted(frame_dir.glob("frame_*.jpg"))

    if not frames:
        raise RuntimeError(f"No frames were extracted from video: {video_path}")

    return frames


def prepare_caption_inputs(
    input_folder,
    output_image_dir,
    recursive=True,
    frame_interval_seconds=30
):

    input_path = Path(input_folder)
    output_dir = Path(output_image_dir)

    if not input_path.is_file() and not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    # The parent gives a stable relative base when the input is a single file.
    input_dir = input_path if input_path.is_dir() else input_path.parent

    output_dir.mkdir(parents=True, exist_ok=True)

    prepared_items = []

    for media_path in _get_media_files(
        input_path,
        recursive=recursive,
        excluded_dirs=(output_dir,)
    ):

        suffix = media_path.suffix.lower()

        if suffix in TIFF_EXTENSIONS:
            prepared_images = _convert_tiff_to_png(
                media_path,
                input_dir,
                output_dir
            )
            source_type = "image"
        elif suffix in IMAGE_EXTENSIONS:
            prepared_images = _copy_image(media_path, input_dir, output_dir)
            source_type = "image"
        else:
            prepared_images = _extract_video_frames(
                media_path,
                input_dir,
                output_dir,
                frame_interval_seconds
            )
            source_type = "video"

        for prepared_image in prepared_images:
            prepared_items.append(
                {
                    "source_path": str(media_path),
                    "prepared_image": str(prepared_image),
                    "source_type": source_type
                }
            )

    return prepared_items
