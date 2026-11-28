#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Автоматическое аннотирование изображений с помощью SAM 3 (Segment Anything Model 3)
по текстовому промпту. Результат сохраняется в формате LabelMe (JSON), который
открывается в редакторе https://github.com/wkentaro/labelme.

Примеры:
    python annotate_labelme.py --images photos --output annotations \
        --prompt "cottage house" --label "коттедж"

    # если веса уже скачаны локально:
    python annotate_labelme.py --images photos --checkpoint /path/to/sam3.pt

Требуется:
    pip install sam3 torch torchvision opencv-python numpy pillow
    (или эквивалентный пакет/репозиторий, предоставляющий модуль `sam3`)

Модель facebook/sam3 — gated на HuggingFace: нужен HF_TOKEN (env переменная
HF_TOKEN или `huggingface-cli login`).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(images_dir: Path, recursive: bool = True):
    if images_dir.is_file():
        return [images_dir]
    pattern = "**/*" if recursive else "*"
    files = [
        p for p in sorted(images_dir.glob(pattern))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    return files


def mask_to_polygons(mask: np.ndarray, min_area_px: int = 40):
    """Конвертация бинарной маски в список полигонов LabelMe ([[[x,y],...], ...])."""
    m = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < min_area_px:
            continue
        # немного упрощаем контур, чтобы не раздувать JSON
        eps = 0.0005 * cv2.arcLength(c, True)
        c = cv2.approxPolyDP(c, eps, True)
        poly = c.reshape(-1, 2).astype(float)
        if len(poly) >= 3:
            polys.append(poly.tolist())
    return polys


def build_labelme_shape(polygon, label, score, group_id=None, shape_type="polygon"):
    return {
        "label": label,
        "points": polygon,
        "group_id": group_id,
        "description": "",
        "shape_type": shape_type,
        "flags": {},
        "mask": None,
        "score": round(float(score), 4) if score is not None else None,
    }


def save_labelme_json(path: Path, image_path: Path, image_np, shapes: list,
                      image_data_b64: bool = False):
    h, w = image_np.shape[:2]
    data = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path.name if not path.parent == image_path.parent
        else os.path.relpath(image_path, path.parent).replace(os.sep, "/"),
        "imageData": None,
        "imageHeight": int(h),
        "imageWidth": int(w),
    }
    if image_data_b64:
        ok, buf = cv2.imencode(".jpg", image_np)
        if ok:
            import base64
            data["imageData"] = "data:image/jpeg;base64," + \
                base64.b64encode(buf.tobytes()).decode("utf-8")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_sam3_model(args):
    """Сборка модели SAM 3 через официальный пакет `sam3`."""
    try:
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
    except ImportError as e:
        sys.exit(
            "Не найден пакет `sam3`. Установите его:\n"
            "  pip install sam3   (или из исходников: "
            "pip install git+https://github.com/facebookresearch/sam3.git)\n"
            f"Исходная ошибка: {e}"
        )

    bpe_path = args.bpe
    if bpe_path and not Path(bpe_path).exists():
        print(f"[warn] BPE файл не найден: {bpe_path}, используем путь по умолчанию")
        bpe_path = None

    # Обход бага sam3: PositionEmbeddingSine жёстко создаёт тензоры на "cuda"
    # при предвычислении позиционных кодировок. На CPU-машине отключаем precompute.
    if args.device == "cpu":
        import sam3.model.position_encoding as _pe
        _orig_init = _pe.PositionEmbeddingSine.__init__

        def _safe_init(self, *a, **kw):
            kw["precompute_resolution"] = None
            _orig_init(self, *a, **kw)

        _pe.PositionEmbeddingSine.__init__ = _safe_init

    print(f"Загрузка SAM 3 (device={args.device}) ...")
    t0 = time.time()
    model = build_sam3_image_model(
        bpe_path=bpe_path,
        device=args.device,
        eval_mode=True,
        checkpoint_path=args.checkpoint,  # None -> автозагрузка facebook/sam3 с HF
        load_from_HF=(args.checkpoint is None),
    )
    processor = Sam3Processor(model, device=args.device,
                              confidence_threshold=args.threshold)
    print(f"Модель загружена за {time.time() - t0:.1f} c")
    return processor


def run(processor, images, args):
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total_masks = 0

    for i, img_path in enumerate(images, 1):
        image_np = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_np is None:
            print(f"[{i}/{len(images)}] ПРОПУСК (не читается): {img_path}")
            continue
        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)

        t0 = time.time()
        state = processor.set_image(image_rgb)          # кодирование изображения
        state = processor.set_text_prompt(args.prompt, state)  # поиск по промпту

        masks = state.get("masks", [])
        boxes = state.get("boxes", [])
        scores = state.get("scores", [])
        masks_np = masks.squeeze(1).cpu().numpy() if len(masks) else []
        boxes_np = boxes.cpu().numpy() if len(boxes) else []
        scores_np = scores.cpu().numpy() if len(scores) else []

        shapes = []
        for j in range(len(masks_np)):
            score = float(scores_np[j]) if j < len(scores_np) else None
            if args.masks_as_polys:
                for poly in mask_to_polygons(masks_np[j], args.min_area):
                    shapes.append(build_labelme_shape(poly, args.label, score))
            else:
                x0, y0, x1, y1 = boxes_np[j]
                pts = [[float(x0), float(y0)], [float(x1), float(y1)]]
                shapes.append(build_labelme_shape(pts, args.label, score,
                                                  shape_type="rectangle"))

        # опционально: экспорт масок как отдельного alpha-канала в mask-полигонах
        if args.export_mask_dir and len(masks_np):
            md = Path(args.export_mask_dir)
            md.mkdir(parents=True, exist_ok=True)
            canvas = np.zeros(masks_np[0].shape, dtype=np.uint8)
            for m in masks_np:
                canvas[m > 0.5] = 255
            cv2.imwrite(str(md / (img_path.stem + "_mask.png")), canvas)

        out_json = out_dir / (img_path.stem + ".json")
        save_labelme_json(out_json, img_path, image_np, shapes,
                          image_data_b64=args.embed_image)
        n_total_masks += len(shapes)
        print(f"[{i}/{len(images)}] {img_path.name}: найдено объектов: "
              f"{len(shapes)} ({time.time() - t0:.1f} c) -> {out_json}")

    print(f"\nГотово. Изображений: {len(images)}, всего фигур: {n_total_masks}. "
          f"Результат в: {out_dir.resolve()}")
    print("Открыть в LabelMe:  labelme --input " + str(out_dir))


def main():
    ap = argparse.ArgumentParser(
        description="Автоаннотирование изображений моделью SAM 3 по текстовому "
                    "промпту с сохранением в формате LabelMe.")
    ap.add_argument("--images", default="photos",
                    help="Папка с фотографиями или один файл (по умолчанию: photos)")
    ap.add_argument("--output", default="annotations",
                    help="Папка для JSON-аннотаций LabelMe (по умолчанию: annotations)")
    ap.add_argument("--prompt", default="cottage house",
                    help="Текстовый промпт для SAM 3 (на английском работает лучше), "
                         "например: 'cottage house'")
    ap.add_argument("--label", default="коттедж",
                    help="Метка (class name) для создаваемых фигур LabelMe")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Порог уверенности модели (по умолчанию: 0.5)")
    ap.add_argument("--device", default=("cuda" if _has_cuda() else "cpu"),
                    help="Устройство: cuda / cpu")
    ap.add_argument("--checkpoint", default=None,
                    help="Путь к локальному sam3.pt (иначе автозагрузка с HuggingFace; "
                         "нужен токен HF_TOKEN)")
    ap.add_argument("--bpe", default=str(Path(__file__).parent / "assets" /
                                         "bpe_simple_vocab_16e6.txt.gz"),
                    help="Путь к bpe_simple_vocab_16e6.txt.gz")
    ap.add_argument("--masks-as-polys", action="store_true", default=True,
                    help="Сохранять сегментные маски как полигоны (по умолчанию)")
    ap.add_argument("--boxes-only", dest="masks_as_polys", action="store_false",
                    help="Сохранять только ограничивающие прямоугольники (быстрее)")
    ap.add_argument("--min-area", type=int, default=40,
                    help="Минимальная площадь полигона в пикселях (фильтрация шума)")
    ap.add_argument("--embed-image", action="store_true",
                    help="Встроить изображение в JSON как base64 (по умолчанию путь к файлу)")
    ap.add_argument("--export-mask-dir", default=None,
                    help="Дополнительно сохранить объединённые маски PNG в папку")
    args = ap.parse_args()

    images = collect_images(Path(args.images))
    if not images:
        sys.exit(f"В '{args.images}' не найдены изображения "
                 f"(расширения: {', '.join(sorted(IMAGE_EXTS))})")
    print(f"Найдено изображений: {len(images)}")

    processor = load_sam3_model(args)
    run(processor, images, args)


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
