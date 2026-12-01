"""ASL alphabet demo: hand crop -> foreground -> RGB model -> letter scores."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def load_class_names(path, output_size):
    """Read labels in the exact order used by the model during training."""
    names = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Class names must be a JSON list of unique, nonempty strings.")
    if len(names) != output_size:
        raise ValueError(
            f"Model has {output_size} outputs, but the label file has {len(names)} labels. "
            "Use the class order exported from training."
        )
    if not any(len(name) == 1 and "A" <= name <= "Z" for name in names):
        raise ValueError("The label file must contain uppercase ASL letter labels.")
    return names


def crop_hand(image_bgr, detector):
    hands, _ = detector.findHands(image_bgr.copy(), draw=False)
    if not hands:
        raise ValueError("Không phát hiện được bàn tay. Hãy thử ảnh rõ hơn.")
    x, y, width, height = hands[0]["bbox"]
    if width <= 0 or height <= 0:
        raise ValueError("Vùng bàn tay không hợp lệ.")
    padding = int((width + height) / 2 * 0.25)
    crop = image_bgr[
        max(0, y - padding):min(image_bgr.shape[0], y + height + padding),
        max(0, x - padding):min(image_bgr.shape[1], x + width + padding),
    ]
    if crop.size == 0:
        raise ValueError("Vùng cắt bàn tay nằm ngoài ảnh.")
    return crop


def make_black_background(image_bgr, session):
    from rembg import remove

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    foreground = np.asarray(remove(Image.fromarray(rgb).convert("RGBA"), session=session))
    mask = foreground[:, :, 3] > 40
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("Không tách được bàn tay khỏi nền. Hãy thử ảnh khác.")
    black = np.zeros_like(foreground[:, :, :3])
    black[mask] = foreground[:, :, :3][mask]
    cropped = black[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR)


def prepare_model_input(image_rgb, target_height, target_width):
    height, width = image_rgb.shape[:2]
    if not height or not width or target_height <= 0 or target_width <= 0:
        raise ValueError("Image and model dimensions must be positive.")
    scale = min(target_width / width, target_height / height)
    resized_width = min(target_width, max(1, int(width * scale)))
    resized_height = min(target_height, max(1, int(height * scale)))
    resized = cv2.resize(image_rgb, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    left = (target_width - resized_width) // 2
    top = (target_height - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas, canvas.astype(np.float32)[None, ...] / 255.0


def rank_letters(probabilities, class_names):
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(class_names),):
        raise ValueError("Prediction shape does not match the class labels.")
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.isclose(probabilities.sum(), 1, atol=1e-3)
    ):
        raise ValueError("Model must return class probabilities (for example, softmax outputs).")
    indices = [i for i, name in enumerate(class_names) if len(name) == 1 and "A" <= name <= "Z"]
    if not indices:
        raise ValueError("No ASL letter labels were configured.")
    top = sorted(indices, key=lambda i: float(probabilities[i]), reverse=True)[:5]
    return {class_names[i]: float(probabilities[i]) for i in top}


def build_demo(model_path=None, class_names_path=None, show_grayscale=False):
    import gradio as gr

    model_path = Path(model_path) if model_path else ROOT / "models" / "asl_model.h5"
    labels_path = Path(class_names_path) if class_names_path else ROOT / "config" / "class_names.json"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Missing model: {model_path}. Add your trained RGB model or pass --model PATH. "
            "See README.md for setup."
        )

    from tensorflow.keras.models import load_model
    from cvzone.HandTrackingModule import HandDetector
    from rembg import new_session

    model = load_model(model_path, compile=False)
    shape = model.input_shape
    output_shape = model.output_shape
    if (
        isinstance(shape, list) or len(shape) != 4 or shape[-1] != 3
        or not isinstance(shape[1], int) or not isinstance(shape[2], int)
    ):
        raise ValueError("This demo requires one RGB input with shape (batch, height, width, 3).")
    if isinstance(output_shape, list) or len(output_shape) != 2:
        raise ValueError("This demo requires one classification output (batch, classes).")
    class_names = load_class_names(labels_path, output_shape[-1])
    detector = HandDetector(maxHands=1)
    session = new_session("u2net")

    def predict_asl(input_image):
        try:
            if input_image is None:
                raise ValueError("Hãy tải ảnh bàn tay lên trước khi dự đoán.")
            rgb = np.asarray(input_image.convert("RGB"))
            cropped = crop_hand(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), detector)
            foreground = make_black_background(cropped, session)
            foreground_rgb = cv2.cvtColor(foreground, cv2.COLOR_BGR2RGB)
            canvas, batch = prepare_model_input(foreground_rgb, shape[1], shape[2])
            top5 = rank_letters(model.predict(batch, verbose=0)[0], class_names)
            label = next(iter(top5))
            result = f"Predicted letter: {label} | Model score: {top5[label] * 100:.2f}%"
            images = [cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB), foreground_rgb, canvas]
            if show_grayscale:
                images.append(cv2.cvtColor(cv2.resize(canvas, (28, 28)), cv2.COLOR_RGB2GRAY))
            return (*images, result, top5)
        except ValueError as error:
            raise gr.Error(str(error)) from error

    outputs = [
        gr.Image(label="Ảnh sau khi cắt bàn tay"),
        gr.Image(label="Bàn tay trên nền đen"),
        gr.Image(label=f"Ảnh đầu vào mô hình: RGB {shape[2]}×{shape[1]}"),
    ]
    if show_grayscale:
        outputs.append(gr.Image(label="Minh họa grayscale 28×28 (không dùng để dự đoán)"))
    outputs.extend([gr.Textbox(label="Chữ cái dự đoán"), gr.Label(num_top_classes=5, label="Top 5 chữ cái")])
    return gr.Interface(
        fn=predict_asl,
        inputs=gr.Image(type="pil", label="Tải ảnh bàn tay"),
        outputs=outputs,
        title="ASL Sign Language Recognition",
        description=(
            "Nhận dạng chữ cái ASL từ ảnh tĩnh. Cắt bàn tay → tách nền → RGB → dự đoán. "
            "Điểm số giữ nguyên từ mô hình; top 5 chỉ hiển thị các nhãn chữ cái."
        ),
        concurrency_limit=1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Path to a trained .h5 or .keras model")
    parser.add_argument("--class-names", type=Path, help="JSON labels in model output order")
    parser.add_argument("--show-grayscale", action="store_true", help="Show an illustrative 28x28 preview")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio sharing URL")
    args = parser.parse_args()
    try:
        demo = build_demo(args.model, args.class_names, args.show_grayscale)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
