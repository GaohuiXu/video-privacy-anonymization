"""Frozen detection, segmentation, pose, face verification, body ReID, and DINOv2 model wrappers.

All model weights are loaded exclusively from `$WEIGHTS_DIR` (resolved via `pipeline.paths`).
"""
import os

import cv2
import numpy as np
import torch

from pipeline.paths import WEIGHTS, YOLO11X_PT


class Detector:
    """Person detector (YOLO11x; swap for Apache-2.0 detector such as RT-DETR / D-FINE before commercial release)."""

    def __init__(self, device=None):
        """Leave device=None to honor external CUDA_VISIBLE_DEVICES without ultralytics overriding it."""
        from ultralytics import YOLO
        self.model = YOLO(YOLO11X_PT)
        self.device = device

    def __call__(self, paths, batch: int = 16):
        out = []
        for i in range(0, len(paths), batch):
            for r in self.model.predict(
                paths[i:i + batch], imgsz=640, conf=0.001, iou=0.7, classes=[0],
                max_det=300, device=self.device, verbose=False,
            ):
                xyxy = r.boxes.xyxy.cpu().numpy()
                score = r.boxes.conf.cpu().numpy()
                out.append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], score])
        return out


class PoseEstimator:
    """Frozen ViTPose-B (17 COCO keypoints) used for standardized pose AP evaluation."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        path = os.path.join(WEIGHTS, "vitpose-base-simple")
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = VitPoseForPoseEstimation.from_pretrained(path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, image_rgb, boxes_xywh):
        if len(boxes_xywh) == 0:
            return []
        boxes = [np.asarray(boxes_xywh, np.float32)]
        inputs = self.processor(image_rgb, boxes=boxes, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        people = self.processor.post_process_pose_estimation(outputs, boxes=boxes)[0]
        return [np.c_[p["keypoints"].cpu().numpy(), p["scores"].cpu().numpy()] for p in people]


class DepthEstimator:
    """Monocular depth estimator (optional legacy evaluation utility)."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        path = os.path.join(WEIGHTS, "depth-anything-v2-small")
        self.processor = AutoImageProcessor.from_pretrained(path)
        self.model = AutoModelForDepthEstimation.from_pretrained(path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, image_rgb):
        h, w = image_rgb.shape[:2]
        inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        depth = self.processor.post_process_depth_estimation(outputs, target_sizes=[(h, w)])[0]["predicted_depth"]
        return depth.float().cpu().numpy()


ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    np.float32,
)


def similarity_transform(src, dst):
    """Umeyama least-squares similarity transform returning a 2x3 affine matrix."""
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    U, S, Vt = np.linalg.svd(dst_c.T @ src_c / len(src))
    d = np.array([1.0, -1.0 if np.linalg.det(U) * np.linalg.det(Vt) < 0 else 1.0])
    R = U @ np.diag(d) @ Vt
    scale = (S * d).sum() / src_c.var(0).sum()
    t = dst_mean - scale * R @ src_mean
    return np.c_[scale * R, t].astype(np.float32)


class FaceModels:
    """SCRFD-10G face detector + ArcFace-R50 512-D face embedding extractor (ONNX Runtime CPU)."""

    def __init__(self):
        import onnxruntime as ort
        d = os.path.join(WEIGHTS, "insightface", "buffalo_l")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", 8))
        self.det = ort.InferenceSession(os.path.join(d, "det_10g.onnx"), opts, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(os.path.join(d, "w600k_r50.onnx"), opts, providers=["CPUExecutionProvider"])

    def detect(self, img_bgr, score_thresh: float = 0.5, nms_iou: float = 0.4, size: int = 640):
        h, w = img_bgr.shape[:2]
        scale = size / max(h, w)
        nh, nw = int(h * scale), int(w * scale)
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.det.run(None, {self.det.get_inputs()[0].name: blob})

        boxes, scores, kps = [], [], []
        for i, stride in enumerate((8, 16, 32)):
            s, dist, kdist = outs[i][:, 0], outs[i + 3] * stride, outs[i + 6] * stride
            n = size // stride
            centers = np.stack(np.mgrid[:n, :n][::-1], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            centers = np.repeat(centers, 2, axis=0)
            keep = s >= score_thresh
            c = centers[keep]
            boxes.append(np.c_[c - dist[keep, :2], c + dist[keep, 2:]])
            kps.append(c[:, None, :] + kdist[keep].reshape(-1, 5, 2))
            scores.append(s[keep])
        boxes, scores, kps = np.concatenate(boxes) / scale, np.concatenate(scores), np.concatenate(kps) / scale
        if len(boxes) == 0:
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        xywh = np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]
        keep = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), score_thresh, nms_iou)).reshape(-1)
        return np.c_[boxes[keep], scores[keep]], kps[keep]

    def embed(self, img_bgr, kps_list):
        crops = [
            cv2.warpAffine(img_bgr, similarity_transform(k, ARCFACE_DST), (112, 112), borderValue=0)
            for k in kps_list
        ]
        blob = cv2.dnn.blobFromImages(crops, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        feats = np.concatenate([self.rec.run(None, {self.rec.get_inputs()[0].name: b[None]})[0] for b in blob])
        return feats / np.linalg.norm(feats, axis=1, keepdims=True)


class DinoFeatures:
    """Frozen DINOv2-Base CLS embeddings (768-D) for distribution realism and semantic similarity."""

    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    def __init__(self, device: str = "cuda"):
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(os.path.join(WEIGHTS, "dinov2-base")).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img_bgr, boxes_xywh):
        h, w = img_bgr.shape[:2]
        crops = []
        for x, y, bw, bh in boxes_xywh:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(np.ceil(x + bw))), min(h, int(np.ceil(y + bh)))
            c = img_bgr[y0:y1, x0:x1]
            side = max(c.shape[:2])
            pad_y, pad_x = side - c.shape[0], side - c.shape[1]
            c = cv2.copyMakeBorder(
                c, pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2,
                cv2.BORDER_CONSTANT, value=(128, 128, 128),
            )
            c = cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1] / 255.0
            crops.append((c - self.MEAN) / self.STD)
        batch = torch.from_numpy(np.stack(crops).transpose(0, 3, 1, 2)).float().to(self.device)
        return self.model(pixel_values=batch).pooler_output.cpu().numpy()


class BodyReID:
    """OSNet-x1.0 (MSMT17) 512-D L2-normalized person appearance embeddings."""

    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    def __init__(self, device: str = "cuda"):
        from pipeline.third_party.osnet import osnet_x1_0
        self.model = osnet_x1_0(num_classes=1041, pretrained=False)
        self.model.load_state_dict(
            torch.load(os.path.join(WEIGHTS, "osnet", "osnet_x1_0_msmt17.pth"), map_location="cpu", weights_only=True)
        )
        self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img_bgr, boxes_xywh):
        h, w = img_bgr.shape[:2]
        crops = []
        for x, y, bw, bh in boxes_xywh:
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(np.ceil(x + bw))), min(h, int(np.ceil(y + bh)))
            c = cv2.resize(img_bgr[y0:y1, x0:x1], (128, 256))[:, :, ::-1] / 255.0
            crops.append((c - self.MEAN) / self.STD)
        batch = torch.from_numpy(np.stack(crops).transpose(0, 3, 1, 2)).float().to(self.device)
        return torch.nn.functional.normalize(self.model(batch), dim=1).cpu().numpy()


class Segmenter:
    """SAM 2.1 Hiera-Small per-frame person mask segmenter."""

    def __init__(self, device: str = "cuda"):
        from transformers import Sam2Model, Sam2Processor
        path = os.path.join(WEIGHTS, "sam2.1-hiera-small")
        self.processor = Sam2Processor.from_pretrained(path)
        self.model = Sam2Model.from_pretrained(path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img_bgr, boxes_xywh):
        h, w = img_bgr.shape[:2]
        if len(boxes_xywh) == 0:
            return np.zeros((0, h, w), bool)
        boxes = [[[float(x), float(y), float(x + bw), float(y + bh)] for x, y, bw, bh in boxes_xywh]]
        inputs = self.processor(images=img_bgr[:, :, ::-1].copy(), input_boxes=boxes, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
        return masks[:, 0].numpy().astype(bool)
