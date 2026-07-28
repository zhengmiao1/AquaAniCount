This folder contains the FCCL fish counting dataset converted to VOC-like per-image XML files.

- `annotations/`: per-image XML annotations (compatible with `utils/density_map.parse_points_from_xml`)
- `images/`: place corresponding images here (filenames should match the XML stems)
- `images_manifest.txt`: expected image relative paths from the original CVAT export
- `make_splits.py`: generate `train_id.txt` and `test_id.txt` (default ratio 1:4)

