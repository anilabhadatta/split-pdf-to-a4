
import os
import math
from typing import List, Tuple
import cv2
from PIL import Image
import numpy as np
import logging
from logging import StreamHandler, Formatter, FileHandler

try:
	import fitz  # PyMuPDF
except Exception:
	fitz = None

try:
	from pdf2image import convert_from_path
except Exception:
	convert_from_path = None


# Script contract (inputs/outputs):
# - Input: path to a PDF file
# - Options: dpi (default 300), backend ('fitz' or 'pdf2image')
# - Output: directory `output/<pdf_name>_a4_slices/` with A4-sized PNGs and `combined.pdf`

# A4 size in inches: 8.27 x 11.69
# Default DPI
DEFAULT_DPI = 300


def a4_pixels(dpi: int = DEFAULT_DPI) -> Tuple[int, int]:
	"""Return A4 width and height in pixels for given DPI."""
	return int(8.27 * dpi), int(11.69 * dpi)


# Module logger: console output by default. Per-run file handler is added inside process_pdf.
logger = logging.getLogger(__name__)
if not logger.handlers:
	logger.setLevel(logging.DEBUG)
	ch = StreamHandler()
	ch.setLevel(logging.DEBUG)
	ch.setFormatter(Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
	logger.addHandler(ch)


def pdf_to_images_fitz(pdf_path: str, dpi: int = DEFAULT_DPI) -> List[Image.Image]:
	"""Convert PDF pages to PIL Images using PyMuPDF (fitz).

	Returns a list of RGB PIL Images.
	"""
	if fitz is None:
		raise RuntimeError("PyMuPDF (fitz) is not available in the environment")

	logger.info("Rendering PDF with PyMuPDF (fitz): %s at %d DPI", pdf_path, dpi)

	doc = fitz.open(pdf_path)
	imgs: List[Image.Image] = []
	mat = fitz.Matrix(dpi / 72, dpi / 72)  # scale from 72 DPI to target
	start_page = 1
	end_page = 6
	start_idx = 0 if start_page is None else max(0, start_page - 1)
	end_idx = doc.page_count - 1 if end_page is None else min(doc.page_count - 1, end_page - 1)

	for i in range(start_idx, end_idx + 1):
		page = doc.load_page(i)
		pnum = i + 1
		pix = page.get_pixmap(matrix=mat, alpha=False)
		mode = "RGB"
		img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
		logger.debug("Rendered page %d -> image %dx%d", pnum, pix.width, pix.height)
		imgs.append(img)
	doc.close()
	return imgs


def pdf_to_images_pdf2image(pdf_path: str, dpi: int = DEFAULT_DPI) -> List[Image.Image]:
	"""Convert PDF pages to PIL Images using pdf2image (poppler-backed).

	Returns a list of RGB PIL Images.
	"""
	if convert_from_path is None:
		raise RuntimeError("pdf2image.convert_from_path is not available in the environment")

	logger.info("Rendering PDF with pdf2image: %s at %d DPI", pdf_path, dpi)

	images = convert_from_path(pdf_path, dpi=dpi)
	# ensure RGB and log sizes
	out = []
	for i, img in enumerate(images, start=1):
		img = img.convert("RGB")
		logger.debug("Rendered page %d -> image %s", i, img.size)
		out.append(img)
	return out


def is_row_white(img_arr: np.ndarray, y: int, height: int = 1, tol: int = 250) -> bool:
	"""Check whether a horizontal strip of `height` rows at vertical position y is all white.

	img_arr: HxWx3 uint8
	tol: pixel intensity threshold (0-255) below which we consider non-white
	Returns True if all pixels in the strip are >= tol in all channels (i.e., white-ish).
	"""
	H = img_arr.shape[0]
	y0 = max(0, y)
	y1 = min(H, y + height)
	strip = img_arr[y0:y1]
	# If there are no pixels, treat as white
	if strip.size == 0:
		return True
	# Check minimum across RGB; if min >= tol then white
	return strip.min() >= tol


def split_image_to_a4_slices(img: Image.Image, dpi: int = DEFAULT_DPI, white_band_len: int = 30, min_gap: int = 50) -> List[Image.Image]:
	"""Split a (possibly tall) image into A4-sized vertical slices.

	This function will try to avoid cutting through content by checking for white horizontal strips
	near the cut line. If it finds non-white content at the exact boundary, it will search up and down
	up to half an A4 height for a white strip and place the cut there. If none found, it will cut
	at the exact boundary.

	Returns a list of PIL.Image objects (RGB).
	"""
	# Work with a numpy array for slicing, then convert back to PIL Images.
	np_img = np.array(img)
	a4_w, a4_h = a4_pixels(dpi)
	# create binary mask of non-white content
	gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)
	bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 10)
	bw = 255 - bw  # now non-white content is white (255)
	h = bw.shape[0]

	split_points = []
	last_split = 0
	while last_split + a4_h < h:
		window = bw[last_split:last_split + a4_h, :]
		row_means = np.mean(window, axis=1)
		# rows that are mostly empty (dark in bw since content==255)
		white_rows = np.where(row_means < 10)[0]

		best_band_end = None
		# find a continuous band of white_band_len rows
		for i in range(len(white_rows) - white_band_len + 1):
			if np.all(np.diff(white_rows[i:i + white_band_len]) == 1):
				band_end = white_rows[i + white_band_len - 1]
				# prefer the lowest (closest to bottom of window) band found
				if best_band_end is None or band_end > best_band_end:
					best_band_end = band_end

		if best_band_end is not None and best_band_end > a4_h // 2:
			split = last_split + best_band_end
		else:
			# fallback: cut at exact A4 height
			split = last_split + a4_h

		split_points.append(split)
		last_split = split

	# build PIL image slices from numpy slices
	slices: List[Image.Image] = []
	last = 0
	for split in split_points:
		part = np_img[last:split, :, :]
		slices.append(Image.fromarray(part))
		last = split
	# tail
	if last < np_img.shape[0]:
		part = np_img[last:, :, :]
		slices.append(Image.fromarray(part))

	logger.debug("split_image_to_a4_slices -> created %d slices (a4_h=%d, img_h=%d)", len(slices), a4_h, h)
	return slices
	


def save_images(images: List[Image.Image], out_dir: str, base_name: str = "page") -> List[str]:
	"""Save a list of PIL Images to disk and return their file paths.

	This function writes images to PNG files immediately to avoid keeping large
	image arrays in memory.
	"""
	os.makedirs(out_dir, exist_ok=True)
	paths: List[str] = []
	for i, img in enumerate(images, start=1):
		path = os.path.join(out_dir, f"{base_name}_{i:04d}.png")
		img.save(path, format="PNG")
		logger.info("Saved image: %s", path)
		paths.append(path)
	return paths


def images_to_pdf_from_paths(image_paths: List[str], out_pdf: str):
	"""Load images from disk (PNG/JPEG) and write a combined PDF.

	This avoids keeping all images alive in memory at once by opening them one
	at a time. PIL requires the first image to call save(..., save_all=True).
	"""
	if not image_paths:
		raise ValueError("No image paths provided to create PDF")

	# Open the first image, then append the rest lazily
	first = Image.open(image_paths[0]).convert("RGB")
	rest = []
	for p in image_paths[1:]:
		img = Image.open(p).convert("RGB")
		rest.append(img)
	# Save combined PDF
	first.save(out_pdf, save_all=True, append_images=rest)
	# close images
	first.close()
	for r in rest:
		r.close()
	logger.info("Wrote combined PDF: %s (pages=%d)", out_pdf, len(image_paths))


def process_pdf(pdf_path: str, output_root: str = "output", dpi: int = DEFAULT_DPI,
				backend: str = "fitz") -> str:
	"""Main entry: read PDF, extract images (backend), split to A4 slices, save slices and combined PDF.

	Returns path to combined PDF.
	"""
	if backend not in ("fitz", "pdf2image"):
		raise ValueError("backend must be 'fitz' or 'pdf2image'")

	pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
	out_dir = os.path.join(output_root, f"{pdf_name}_a4_slices")
	os.makedirs(out_dir, exist_ok=True)

	# add a per-run file logger so each run has its own logfile next to outputs
	file_handler = None
	try:
		log_path = os.path.join(out_dir, f"{pdf_name}.log")
		file_handler = FileHandler(log_path)
		file_handler.setLevel(logging.DEBUG)
		file_handler.setFormatter(Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
		logger.addHandler(file_handler)
		logger.info("Starting processing PDF: %s (backend=%s, dpi=%d). Output: %s", pdf_path, backend, dpi, out_dir)

		if backend == "fitz":
			pages = pdf_to_images_fitz(pdf_path, dpi=dpi)
		else:
			pages = pdf_to_images_pdf2image(pdf_path, dpi=dpi)

		saved_paths: List[str] = []
		slice_counter = 0
		for pnum, page_img in enumerate(pages, start=1):
			logger.info("Splitting page %d of %d", pnum, len(pages))
			slices = split_image_to_a4_slices(page_img, dpi=dpi)
			# save each slice immediately to avoid holding all in memory
			for s_idx, s in enumerate(slices, start=1):
				slice_counter += 1
				fname = f"{pdf_name}_{slice_counter:04d}.png"
				path = os.path.join(out_dir, fname)
				s.save(path, format="PNG")
				logger.info("Saved slice: %s (page %d slice %d size=%s)", path, pnum, s_idx, s.size)
				saved_paths.append(path)

		# Save combined PDF from saved image paths
		combined_path = os.path.join(out_dir, f"{pdf_name}_combined.pdf")
		images_to_pdf_from_paths(saved_paths, combined_path)
		logger.info("Finished processing. Combined PDF: %s", combined_path)
		return combined_path
	except Exception:
		logger.exception("Error while processing PDF: %s", pdf_path)
		raise
	finally:
		if file_handler is not None:
			logger.removeHandler(file_handler)



if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Split PDF pages into A4-sized slices and recombine.")
	parser.add_argument("pdf", help="Path to input PDF")
	parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="DPI to render PDF pages (default 300)")
	parser.add_argument("--backend", choices=["fitz", "pdf2image"], default=("fitz" if fitz else "pdf2image"),
						help="Backend to render PDF pages")
	parser.add_argument("--out", default="output", help="Output root directory")
	args = parser.parse_args()

	# set console verbosity from environment or args (simple)
	if args.dpi:
		logger.info("Invoked with DPI=%d, backend=%s", args.dpi, args.backend)

	combined = process_pdf(args.pdf, output_root=args.out, dpi=args.dpi, backend=args.backend)
	print(f"Created: {combined}")


