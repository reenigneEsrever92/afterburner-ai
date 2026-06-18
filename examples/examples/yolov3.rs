//! YOLOv3 / YOLOv3-Tiny Object Detection — GPU-accelerated inference.
//!
//! Weights are loaded from the standard Darknet `.weights` binary file via
//! `afterburner-weights`. On first run the weights are downloaded from the
//! official source (pjreddie.com) into `models/` and cached there for later
//! runs (uses `curl`, required on the host). The network is defined as a
//! hand-written layer table (the `.cfg` files are reference data only). Both
//! the full 3-scale YOLOv3 and the 2-scale YOLOv3-Tiny share one code path,
//! selected with `--model`.

use afterburner_rustgpu::prelude::*;
use afterburner_weights::WeightsFile;
use clap::Parser;
use image::{Rgb, RgbImage};
use std::path::Path;
use std::time::Instant;

/// The 80 COCO class names, in order of their class index.
static COCO_CLASSES: &[&str] = &[
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

// ── Hand-written layer tables ────────────────────────────────────────────────

enum Layer {
    /// Conv: filters, kernel_size, stride, bn, activation
    Conv(usize, usize, usize, bool, &'static str),
    /// Maxpool: size, stride
    Maxpool(usize, usize),
    /// Shortcut: from (negative = relative to current index)
    Shortcut(isize),
    /// Route: indices (negative = relative)
    Route(&'static [isize]),
    /// Yolo: mask indices into the global anchors
    Yolo(&'static [usize]),
    /// Upsample: stride
    Upsample(usize),
}

/// YOLOv3-Tiny architecture (24 layers excluding [net]).
/// 6 anchors: [10,14, 23,27, 37,58, 81,82, 135,169, 344,319]
static TINY_LAYERS: &[Layer] = &[
    // ── Backbone ──
    Layer::Conv(16, 3, 1, true, "leaky"),   // 0
    Layer::Maxpool(2, 2),                   // 1
    Layer::Conv(32, 3, 1, true, "leaky"),   // 2
    Layer::Maxpool(2, 2),                   // 3
    Layer::Conv(64, 3, 1, true, "leaky"),   // 4
    Layer::Maxpool(2, 2),                   // 5
    Layer::Conv(128, 3, 1, true, "leaky"),  // 6
    Layer::Maxpool(2, 2),                   // 7
    Layer::Conv(256, 3, 1, true, "leaky"),  // 8
    Layer::Maxpool(2, 2),                   // 9
    Layer::Conv(512, 3, 1, true, "leaky"),  // 10
    Layer::Maxpool(2, 1),                   // 11  (stride 1, preserves spatial)
    Layer::Conv(1024, 3, 1, true, "leaky"), // 12
    // ── Detection head 1 (large scale, stride 32) ──
    Layer::Conv(256, 1, 1, true, "leaky"),   // 13
    Layer::Conv(512, 3, 1, true, "leaky"),   // 14
    Layer::Conv(255, 1, 1, false, "linear"), // 15
    Layer::Yolo(&[3, 4, 5]),                 // 16
    // ── Upsample path to medium scale ──
    Layer::Route(&[-4]),                   // 17  → layer 13 (256 conv)
    Layer::Conv(128, 1, 1, true, "leaky"), // 18
    Layer::Upsample(2),                    // 19
    Layer::Route(&[-1, 8]),                // 20  → upsample + layer 8 (256 conv)
    // ── Detection head 2 (medium scale, stride 16) ──
    Layer::Conv(256, 3, 1, true, "leaky"),   // 21
    Layer::Conv(255, 1, 1, false, "linear"), // 22
    Layer::Yolo(&[0, 1, 2]),                 // 23
];

/// Full YOLOv3 architecture (Darknet-53 backbone + 3-scale head, 107 layers
/// excluding [net]). Transcribed from `yolov3.cfg`: stride-2 `Conv` downsampling
/// (no `Maxpool`), residual `Shortcut` blocks, and three `Yolo` heads with masks
/// `{6,7,8}` / `{3,4,5}` / `{0,1,2}` over 9 anchors.
static FULL_LAYERS: &[Layer] = &[
    // ── Darknet-53 backbone ──
    Layer::Conv(32, 3, 1, true, "leaky"),   // 0
    Layer::Conv(64, 3, 2, true, "leaky"),   // 1   downsample
    Layer::Conv(32, 1, 1, true, "leaky"),   // 2
    Layer::Conv(64, 3, 1, true, "leaky"),   // 3
    Layer::Shortcut(-3),                    // 4
    Layer::Conv(128, 3, 2, true, "leaky"),  // 5   downsample
    Layer::Conv(64, 1, 1, true, "leaky"),   // 6
    Layer::Conv(128, 3, 1, true, "leaky"),  // 7
    Layer::Shortcut(-3),                    // 8
    Layer::Conv(64, 1, 1, true, "leaky"),   // 9
    Layer::Conv(128, 3, 1, true, "leaky"),  // 10
    Layer::Shortcut(-3),                    // 11
    Layer::Conv(256, 3, 2, true, "leaky"),  // 12  downsample
    Layer::Conv(128, 1, 1, true, "leaky"),  // 13
    Layer::Conv(256, 3, 1, true, "leaky"),  // 14
    Layer::Shortcut(-3),                    // 15
    Layer::Conv(128, 1, 1, true, "leaky"),  // 16
    Layer::Conv(256, 3, 1, true, "leaky"),  // 17
    Layer::Shortcut(-3),                    // 18
    Layer::Conv(128, 1, 1, true, "leaky"),  // 19
    Layer::Conv(256, 3, 1, true, "leaky"),  // 20
    Layer::Shortcut(-3),                    // 21
    Layer::Conv(128, 1, 1, true, "leaky"),  // 22
    Layer::Conv(256, 3, 1, true, "leaky"),  // 23
    Layer::Shortcut(-3),                    // 24
    Layer::Conv(128, 1, 1, true, "leaky"),  // 25
    Layer::Conv(256, 3, 1, true, "leaky"),  // 26
    Layer::Shortcut(-3),                    // 27
    Layer::Conv(128, 1, 1, true, "leaky"),  // 28
    Layer::Conv(256, 3, 1, true, "leaky"),  // 29
    Layer::Shortcut(-3),                    // 30
    Layer::Conv(128, 1, 1, true, "leaky"),  // 31
    Layer::Conv(256, 3, 1, true, "leaky"),  // 32
    Layer::Shortcut(-3),                    // 33
    Layer::Conv(128, 1, 1, true, "leaky"),  // 34
    Layer::Conv(256, 3, 1, true, "leaky"),  // 35
    Layer::Shortcut(-3),                    // 36
    Layer::Conv(512, 3, 2, true, "leaky"),  // 37  downsample
    Layer::Conv(256, 1, 1, true, "leaky"),  // 38
    Layer::Conv(512, 3, 1, true, "leaky"),  // 39
    Layer::Shortcut(-3),                    // 40
    Layer::Conv(256, 1, 1, true, "leaky"),  // 41
    Layer::Conv(512, 3, 1, true, "leaky"),  // 42
    Layer::Shortcut(-3),                    // 43
    Layer::Conv(256, 1, 1, true, "leaky"),  // 44
    Layer::Conv(512, 3, 1, true, "leaky"),  // 45
    Layer::Shortcut(-3),                    // 46
    Layer::Conv(256, 1, 1, true, "leaky"),  // 47
    Layer::Conv(512, 3, 1, true, "leaky"),  // 48
    Layer::Shortcut(-3),                    // 49
    Layer::Conv(256, 1, 1, true, "leaky"),  // 50
    Layer::Conv(512, 3, 1, true, "leaky"),  // 51
    Layer::Shortcut(-3),                    // 52
    Layer::Conv(256, 1, 1, true, "leaky"),  // 53
    Layer::Conv(512, 3, 1, true, "leaky"),  // 54
    Layer::Shortcut(-3),                    // 55
    Layer::Conv(256, 1, 1, true, "leaky"),  // 56
    Layer::Conv(512, 3, 1, true, "leaky"),  // 57
    Layer::Shortcut(-3),                    // 58
    Layer::Conv(256, 1, 1, true, "leaky"),  // 59
    Layer::Conv(512, 3, 1, true, "leaky"),  // 60
    Layer::Shortcut(-3),                    // 61
    Layer::Conv(1024, 3, 2, true, "leaky"), // 62  downsample
    Layer::Conv(512, 1, 1, true, "leaky"),  // 63
    Layer::Conv(1024, 3, 1, true, "leaky"), // 64
    Layer::Shortcut(-3),                    // 65
    Layer::Conv(512, 1, 1, true, "leaky"),  // 66
    Layer::Conv(1024, 3, 1, true, "leaky"), // 67
    Layer::Shortcut(-3),                    // 68
    Layer::Conv(512, 1, 1, true, "leaky"),  // 69
    Layer::Conv(1024, 3, 1, true, "leaky"), // 70
    Layer::Shortcut(-3),                    // 71
    Layer::Conv(512, 1, 1, true, "leaky"),  // 72
    Layer::Conv(1024, 3, 1, true, "leaky"), // 73
    Layer::Shortcut(-3),                    // 74
    // ── Detection head 1 (stride 32) ──
    Layer::Conv(512, 1, 1, true, "leaky"),   // 75
    Layer::Conv(1024, 3, 1, true, "leaky"),  // 76
    Layer::Conv(512, 1, 1, true, "leaky"),   // 77
    Layer::Conv(1024, 3, 1, true, "leaky"),  // 78
    Layer::Conv(512, 1, 1, true, "leaky"),   // 79
    Layer::Conv(1024, 3, 1, true, "leaky"),  // 80
    Layer::Conv(255, 1, 1, false, "linear"), // 81
    Layer::Yolo(&[6, 7, 8]),                 // 82
    Layer::Route(&[-4]),                     // 83  → layer 79
    Layer::Conv(256, 1, 1, true, "leaky"),   // 84
    Layer::Upsample(2),                      // 85
    Layer::Route(&[-1, 61]),                 // 86  → upsample + layer 61
    // ── Detection head 2 (stride 16) ──
    Layer::Conv(256, 1, 1, true, "leaky"),   // 87
    Layer::Conv(512, 3, 1, true, "leaky"),   // 88
    Layer::Conv(256, 1, 1, true, "leaky"),   // 89
    Layer::Conv(512, 3, 1, true, "leaky"),   // 90
    Layer::Conv(256, 1, 1, true, "leaky"),   // 91
    Layer::Conv(512, 3, 1, true, "leaky"),   // 92
    Layer::Conv(255, 1, 1, false, "linear"), // 93
    Layer::Yolo(&[3, 4, 5]),                 // 94
    Layer::Route(&[-4]),                     // 95  → layer 91
    Layer::Conv(128, 1, 1, true, "leaky"),   // 96
    Layer::Upsample(2),                      // 97
    Layer::Route(&[-1, 36]),                 // 98  → upsample + layer 36
    // ── Detection head 3 (stride 8) ──
    Layer::Conv(128, 1, 1, true, "leaky"),   // 99
    Layer::Conv(256, 3, 1, true, "leaky"),   // 100
    Layer::Conv(128, 1, 1, true, "leaky"),   // 101
    Layer::Conv(256, 3, 1, true, "leaky"),   // 102
    Layer::Conv(128, 1, 1, true, "leaky"),   // 103
    Layer::Conv(256, 3, 1, true, "leaky"),   // 104
    Layer::Conv(255, 1, 1, false, "linear"), // 105
    Layer::Yolo(&[0, 1, 2]),                 // 106
];

/// YOLOv3-Tiny anchors (6 pairs).
static TINY_ANCHORS: &[[f32; 2]] = &[
    [10.0, 14.0],
    [23.0, 27.0],
    [37.0, 58.0],
    [81.0, 82.0],
    [135.0, 169.0],
    [344.0, 319.0],
];

/// Full YOLOv3 anchors (9 pairs).
static FULL_ANCHORS: &[[f32; 2]] = &[
    [10.0, 13.0],
    [16.0, 30.0],
    [33.0, 23.0],
    [30.0, 61.0],
    [62.0, 45.0],
    [59.0, 119.0],
    [116.0, 90.0],
    [156.0, 198.0],
    [373.0, 326.0],
];

/// Binds a name, weights path/URL, layer table, and anchor table for one model.
struct ModelCfg {
    name: &'static str,
    weights_path: &'static str,
    weights_url: &'static str,
    layers: &'static [Layer],
    anchors: &'static [[f32; 2]],
}

static TINY_CFG: ModelCfg = ModelCfg {
    name: "yolov3-tiny",
    weights_path: "models/yolov3/yolov3-tiny.weights",
    weights_url: "https://pjreddie.com/media/files/yolov3-tiny.weights",
    layers: TINY_LAYERS,
    anchors: TINY_ANCHORS,
};

static FULL_CFG: ModelCfg = ModelCfg {
    name: "yolov3",
    weights_path: "models/yolov3/yolov3.weights",
    weights_url: "https://pjreddie.com/media/files/yolov3.weights",
    layers: FULL_LAYERS,
    anchors: FULL_ANCHORS,
};

// ── Weight Loading ───────────────────────────────────────────────────────────

struct WeightReader {
    data: Vec<f32>,
    pos: usize,
}

impl WeightReader {
    fn from_file(path: &str) -> Self {
        let wf = WeightsFile::open(path).expect("Failed to open weights");
        let data = wf.read_all().expect("Failed to read weights");
        Self { data, pos: 0 }
    }

    fn read_n(&mut self, n: usize) -> Vec<f32> {
        let slice = self.data[self.pos..self.pos + n].to_vec();
        self.pos += n;
        slice
    }
}

// ── BN Fusion ────────────────────────────────────────────────────────────────

fn fuse_bn(
    weight: &[f32],
    out_ch: usize,
    in_ch: usize,
    kh: usize,
    kw: usize,
    bn_bias: &[f32],
    bn_weight: &[f32],
    bn_mean: &[f32],
    bn_var: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let eps = 1e-6f32;
    let spatial = kh * kw;
    let mut fused_bias = Vec::with_capacity(out_ch);
    for c in 0..out_ch {
        let inv_std = 1.0 / (bn_var[c].sqrt() + eps);
        fused_bias.push(bn_bias[c] - bn_weight[c] * bn_mean[c] * inv_std);
    }
    let mut fused_w = Vec::with_capacity(out_ch * in_ch * spatial);
    for oc in 0..out_ch {
        let scale = bn_weight[oc] / (bn_var[oc].sqrt() + eps);
        let base = oc * in_ch * spatial;
        for i in 0..(in_ch * spatial) {
            fused_w.push(weight[base + i] * scale);
        }
    }
    (fused_w, fused_bias)
}

// ── Convolution Helpers ──────────────────────────────────────────────────────

fn conv_forward(
    input: &Tensor<RustGpu, 4, f32>,
    weight: &Tensor<RustGpu, 4, f32>,
    bias: &Tensor<RustGpu, 4, f32>,
    stride: usize,
    pad: usize,
    activation: &str,
) -> AbResult<Tensor<RustGpu, 4, f32>> {
    let x = input.conv_2d(
        weight,
        Conv2DParams {
            stride: Shape([stride, stride]),
            padding: Shape([pad, pad]),
        },
    )?;
    let x = x.add(bias)?;
    match activation {
        "leaky" => x.leaky_relu(0.1),
        _ => Ok(x),
    }
}

fn maxpool_forward(
    input: &Tensor<RustGpu, 4, f32>,
    size: usize,
    stride: usize,
) -> AbResult<Tensor<RustGpu, 4, f32>> {
    // Darknet-style single-sided padding
    let pad = size - 1;
    let params = MaxPool2DParams {
        kernel: Shape([size, size]),
        stride: Shape([stride, stride]),
        padding: Shape([pad, pad]),
    };
    input.max_pool_2d(params)
}

// ── Decoding ─────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct BBox {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    confidence: f32,
    class_id: usize,
}

impl BBox {
    /// Map a box normalized to the padded (letterboxed) input back to pixel
    /// coordinates on the original image geometry.
    fn to_original_pixel_coords(
        &self,
        scale: f32,
        left: u32,
        top: u32,
        padded: usize,
    ) -> Option<[u32; 4]> {
        let pw = padded as f32;
        let x1 = ((self.x * pw - left as f32) / scale).round().max(0.0) as u32;
        let y1 = ((self.y * pw - top as f32) / scale).round().max(0.0) as u32;
        let x2 = (((self.x + self.w) * pw - left as f32) / scale)
            .round()
            .max(0.0) as u32;
        let y2 = (((self.y + self.h) * pw - top as f32) / scale)
            .round()
            .max(0.0) as u32;
        if x2 > x1 && y2 > y1 {
            Some([x1, y1, x2 - x1, y2 - y1])
        } else {
            None
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct YoloHead {
    pred: Tensor<RustGpu, 4, f32>,
    anchors: [[f32; 2]; 3],
    stride: usize,
}

/// Decode a single YOLO detection head's raw prediction tensor (flat `f32` data
/// in the `[anchor][5 + nc][gh * gw]` layout) into normalized boxes.
fn decode_head(
    data: &[f32],
    gw: usize,
    gh: usize,
    anchors: &[[f32; 2]; 3],
    stride: usize,
    iw: usize,
    ih: usize,
) -> Vec<BBox> {
    let nc = 80;
    let spatial_size = gh * gw;
    let mut boxes = Vec::new();
    for ay in 0..gh {
        for ax in 0..gw {
            let sp = ay * gw + ax;
            for a in 0..3 {
                let cb = a * (5 + nc);
                let get = |v: usize| data[(cb + v) * spatial_size + sp];
                let cx = sigmoid(get(0));
                let cy = sigmoid(get(1));
                let bw = get(2).exp();
                let bh = get(3).exp();
                let conf = sigmoid(get(4));
                if conf > 0.5 {
                    let stride = stride as f32;
                    let aw = anchors[a][0];
                    let ah = anchors[a][1];
                    let bx = (ax as f32 + cx) * stride / iw as f32;
                    let by = (ay as f32 + cy) * stride / ih as f32;
                    let bw2 = bw * aw / iw as f32;
                    let bh2 = bh * ah / ih as f32;
                    let mut best_c = 0;
                    let mut best_s = 0.0f32;
                    for c in 0..nc {
                        let cs = sigmoid(get(5 + c));
                        if cs > best_s {
                            best_s = cs;
                            best_c = c;
                        }
                    }
                    let score = conf * best_s;
                    if score > 0.1 {
                        boxes.push(BBox {
                            x: bx - bw2 / 2.0,
                            y: by - bh2 / 2.0,
                            w: bw2,
                            h: bh2,
                            confidence: score,
                            class_id: best_c,
                        });
                    }
                }
            }
        }
    }
    boxes
}

fn decode_yolo_outputs(heads: &[YoloHead], iw: usize, ih: usize) -> Vec<BBox> {
    let mut boxes = Vec::new();
    for head in heads {
        let data = head.pred.to_vec();
        let s = head.pred.shape().as_slice();
        let gh = s[2];
        let gw = s[3];
        boxes.extend(decode_head(
            &data,
            gw,
            gh,
            &head.anchors,
            head.stride,
            iw,
            ih,
        ));
    }
    boxes
}

fn apply_nms(dets: &[BBox], iou_t: f32) -> Vec<BBox> {
    if dets.is_empty() {
        return vec![];
    }
    let mut sorted: Vec<(usize, &BBox)> = dets.iter().enumerate().collect();
    sorted.sort_by(|a, b| b.1.confidence.partial_cmp(&a.1.confidence).unwrap());
    let mut keep = Vec::new();
    let mut suppressed = vec![false; sorted.len()];
    for i in 0..sorted.len() {
        if suppressed[i] {
            continue;
        }
        keep.push(sorted[i].1.clone());
        for j in i + 1..sorted.len() {
            if suppressed[j] || sorted[i].1.class_id != sorted[j].1.class_id {
                continue;
            }
            let a = sorted[i].1;
            let b = sorted[j].1;
            let ax1 = a.x;
            let ay1 = a.y;
            let ax2 = a.x + a.w;
            let ay2 = a.y + a.h;
            let bx1 = b.x;
            let by1 = b.y;
            let bx2 = b.x + b.w;
            let by2 = b.y + b.h;
            let ix1 = ax1.max(bx1);
            let iy1 = ay1.max(by1);
            let ix2 = ax2.min(bx2);
            let iy2 = ay2.min(by2);
            if ix2 <= ix1 || iy2 <= iy1 {
                continue;
            }
            let iou = (ix2 - ix1) * (iy2 - iy1)
                / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1)
                    - (ix2 - ix1) * (iy2 - iy1));
            if iou > iou_t {
                suppressed[j] = true;
            }
        }
    }
    keep
}

// ── Preprocessing ────────────────────────────────────────────────────────────

/// Aspect-preserving letterbox resize to `target_w`×`target_h`, centered on a
/// gray (128) background. Returns the padded image plus the scale factor and
/// top/left padding offsets.
fn letterbox(img: &RgbImage, target_w: u32, target_h: u32) -> (RgbImage, f32, u32, u32) {
    let (w, h) = (img.width() as f32, img.height() as f32);
    let scale = (target_w as f32 / w).min(target_h as f32 / h);
    let new_w = (w * scale).round() as u32;
    let new_h = (h * scale).round() as u32;
    let resized = image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Triangle);
    let mut padded = RgbImage::from_pixel(target_w, target_h, Rgb([128, 128, 128]));
    let left = (target_w - new_w) / 2;
    let top = (target_h - new_h) / 2;
    for y in 0..new_h {
        for x in 0..new_w {
            let p = resized.get_pixel(x, y);
            padded.put_pixel(left + x, top + y, *p);
        }
    }
    (padded, scale, left, top)
}

fn draw_box(img: &mut RgbImage, bp: &[u32; 4], color: Rgb<u8>) {
    let &[x, y, w, h] = bp;
    let t = 2u32;
    let (iw, ih) = (img.width(), img.height());
    let x1 = x.min(iw - 1);
    let y1 = y.min(ih - 1);
    let x2 = (x + w).min(iw);
    let y2 = (y + h).min(ih);
    for dy in 0..t {
        let yy = y1.saturating_add(dy).min(ih - 1);
        for xx in x1..x2.min(iw) {
            img.put_pixel(xx, yy, color);
        }
    }
    for dy in 0..t {
        let yy = y2.saturating_sub(dy + 1).min(ih - 1);
        for xx in x1..x2.min(iw) {
            img.put_pixel(xx, yy, color);
        }
    }
    for dx in 0..t {
        let xx = x1.saturating_add(dx).min(iw - 1);
        for yy in y1..y2.min(ih) {
            img.put_pixel(xx, yy, color);
        }
    }
    for dx in 0..t {
        let xx = x2.saturating_sub(dx + 1).min(iw - 1);
        for yy in y1..y2.min(ih) {
            img.put_pixel(xx, yy, color);
        }
    }
}

// ── First-run download ───────────────────────────────────────────────────────

/// Download `url` to `dest` via `curl` (required on the host). HTTP/1.1 to
/// avoid an HTTP/2 stream-close issue with some CDNs; the file is staged as
/// `<dest>.part` so an interrupted download never leaves a truncated file
/// behind that later runs would mistake for a complete one.
fn download(url: &str, dest: &str) {
    let part = format!("{dest}.part");
    let _ = std::fs::remove_file(&part); // drop any stale partial download
    eprintln!("Downloading {url} -> {dest} ...");
    let status = std::process::Command::new("curl")
        .args(["-sSL", "--http1.1", "-o", &part, url])
        .status()
        .expect("failed to run `curl` (is it installed?)");
    if !status.success() {
        panic!("download failed: {url}");
    }
    std::fs::rename(&part, dest).expect("failed to finalize download");
}

/// Ensure the weights file is present, downloading it on first run.
fn ensure_weights(url: &str, dest: &str) {
    let present = std::fs::metadata(dest)
        .map(|m| m.len() > 0)
        .unwrap_or(false);
    if present {
        return;
    }
    if let Some(dir) = Path::new(dest).parent() {
        std::fs::create_dir_all(dir).expect("failed to create model dir");
    }
    download(url, dest);
}

// ── Main ─────────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(name = "yolov3", about = "YOLOv3 / YOLOv3-Tiny object detection")]
struct Args {
    /// Which model to run: `tiny` (default) or `full`.
    #[arg(long, default_value = "tiny")]
    model: String,

    /// Input image file to run detection on.
    #[arg(long, default_value = "assets/cars-on-highway-social.jpg")]
    input: String,

    /// Output image file to write the annotated result to.
    #[arg(long, default_value = "assets/cars-on-highway-detected.jpg")]
    output: String,
}

fn main() -> AbResult<()> {
    init();

    let args = Args::parse();
    let cfg: &ModelCfg = match args.model.as_str() {
        "full" => &FULL_CFG,
        "tiny" => &TINY_CFG,
        other => {
            eprintln!("unknown model '{other}'; expected `tiny` or `full`");
            std::process::exit(1);
        }
    };
    println!("Model: {}", cfg.name);

    // --- Ensure weights are present (downloads on first run) ---
    ensure_weights(cfg.weights_url, cfg.weights_path);

    // --- Load weights ---
    let preload_start = Instant::now();
    let mut wr = WeightReader::from_file(cfg.weights_path);

    // --- Preload all conv weights (one pass, no GPU) ---
    struct ConvParams {
        w: Tensor<RustGpu, 4, f32>,
        b: Tensor<RustGpu, 4, f32>,
        stride: usize,
        pad: usize,
        activation: &'static str,
    }

    let mut conv_bank: Vec<ConvParams> = Vec::new();
    let mut in_ch: usize = 3;
    let (mut cur_h, mut cur_w) = (416usize, 416usize);
    let mut channel_hist: Vec<usize> = Vec::new();
    let mut spatial_hist: Vec<(usize, usize)> = Vec::new();
    channel_hist.push(3);
    spatial_hist.push((416, 416));

    println!("--- Preloading weights ---");
    for layer in cfg.layers {
        match layer {
            Layer::Conv(filters, size, stride, bn, activation) => {
                let padding = size / 2;
                let out_h = (cur_h + 2 * padding - size) / stride + 1;
                let out_w = (cur_w + 2 * padding - size) / stride + 1;
                let spatial = out_h * out_w;
                let (w, bias_vec) = if *bn {
                    let bn_bias = wr.read_n(*filters);
                    let bn_weight = wr.read_n(*filters);
                    let bn_mean = wr.read_n(*filters);
                    let bn_var = wr.read_n(*filters);
                    let w_raw = wr.read_n(filters * in_ch * size * size);
                    let (fused_w, fused_b) = fuse_bn(
                        &w_raw, *filters, in_ch, *size, *size, &bn_bias, &bn_weight, &bn_mean,
                        &bn_var,
                    );
                    (fused_w, fused_b)
                } else {
                    let bias = wr.read_n(*filters);
                    let w_raw = wr.read_n(filters * in_ch * size * size);
                    (w_raw, bias)
                };
                let mut b_broadcast = Vec::with_capacity(*filters * spatial);
                for ch in 0..*filters {
                    let val = bias_vec[ch];
                    for _ in 0..spatial {
                        b_broadcast.push(val);
                    }
                }
                let w_tensor = RustGpu::new_tensor(Shape([*filters, in_ch, *size, *size]), w);
                let b_tensor = RustGpu::new_tensor(Shape([1, *filters, out_h, out_w]), b_broadcast);
                conv_bank.push(ConvParams {
                    w: w_tensor,
                    b: b_tensor,
                    stride: *stride,
                    pad: padding,
                    activation,
                });
                in_ch = *filters;
                cur_h = out_h;
                cur_w = out_w;
            }
            Layer::Maxpool(size, stride) => {
                // Darknet-style single-sided padding: pad = size - 1
                let pad = size - 1;
                cur_h = (cur_h + pad - size) / stride + 1;
                cur_w = (cur_w + pad - size) / stride + 1;
            }
            Layer::Route(indices) => {
                let ci = channel_hist.len();
                let resolved: Vec<usize> = indices
                    .iter()
                    .map(|&i| resolve_route_index(i, ci))
                    .collect();
                in_ch = resolved.iter().map(|&ri| channel_hist[ri]).sum();
                (cur_h, cur_w) = spatial_hist[resolved[0]];
            }
            Layer::Upsample(stride) => {
                cur_h *= stride;
                cur_w *= stride;
            }
            _ => {}
        }
        channel_hist.push(in_ch);
        spatial_hist.push((cur_h, cur_w));
    }
    println!("Preloaded {} conv weight sets", conv_bank.len());
    println!("  preload took: {:?}", preload_start.elapsed());

    // --- Load image ---
    let preprocess_start = Instant::now();
    let img = image::ImageReader::open(&args.input)
        .expect("Failed to open image")
        .decode()
        .expect("Failed to decode image")
        .to_rgb8();
    println!("Original: {}x{}", img.width(), img.height());

    let input_w = 416usize;
    let input_h = 416usize;
    let (resized, scale, left, top) = letterbox(&img, input_w as u32, input_h as u32);
    println!(
        "Letterboxed to {}x{} (scale {:.3}, offset {},{})",
        resized.width(),
        resized.height(),
        scale,
        left,
        top
    );

    // NCHW planar: all R, then all G, then all B
    let rgb_data: Vec<f32> = {
        let pixels: Vec<_> = resized.pixels().collect();
        let n = pixels.len();
        let mut data = Vec::with_capacity(3 * n);
        for ch in 0..3 {
            for p in &pixels {
                data.push(p[ch] as f32 / 255.0);
            }
        }
        data
    };
    let input = RustGpu::new_tensor(Shape([1, 3, input_h, input_w]), rgb_data);
    println!("  preprocess took: {:?}", preprocess_start.elapsed());

    // --- Forward pass ---
    println!("\n--- Forward Pass ---");
    let forward_start = Instant::now();
    let mut outputs: Vec<Tensor<RustGpu, 4, f32>> = Vec::new();
    outputs.push(input);
    let mut yolo_heads: Vec<YoloHead> = Vec::new();
    let mut ci = 0;
    for (_li, layer) in cfg.layers.iter().enumerate() {
        match layer {
            Layer::Conv(..) => {
                let cp = &conv_bank[ci];
                ci += 1;
                let prev = outputs.last().unwrap();
                let out = conv_forward(prev, &cp.w, &cp.b, cp.stride, cp.pad, cp.activation)?;
                outputs.push(out);
            }
            Layer::Maxpool(size, stride) => {
                let out = maxpool_forward(outputs.last().unwrap(), *size, *stride)?;
                outputs.push(out);
            }
            Layer::Shortcut(from) => {
                let current_idx = outputs.len();
                let from_idx = if *from < 0 {
                    (current_idx as isize + from) as usize
                } else {
                    *from as usize
                };
                let out = outputs.last().unwrap().add(&outputs[from_idx])?;
                outputs.push(out);
            }
            Layer::Route(indices) => {
                let current_idx = outputs.len();
                let resolved: Vec<usize> = indices
                    .iter()
                    .map(|&i| resolve_route_index(i, current_idx))
                    .collect();
                let result = if resolved.len() == 1 {
                    outputs[resolved[0]].clone()
                } else {
                    let mut r = outputs[resolved[0]].concatenate(&outputs[resolved[1]], 1)?;
                    for &ri in &resolved[2..] {
                        r = r.concatenate(&outputs[ri], 1)?;
                    }
                    r
                };
                outputs.push(result);
            }
            Layer::Yolo(mask) => {
                let pred = outputs.last().unwrap().clone();
                let pred_shape = pred.shape().as_slice();
                let stride = input_w / pred_shape[3];
                let mut head_anchors = [[0.0f32; 2]; 3];
                for (i, &mi) in mask.iter().enumerate() {
                    head_anchors[i] = cfg.anchors[mi];
                }
                yolo_heads.push(YoloHead {
                    pred,
                    anchors: head_anchors,
                    stride,
                });
                outputs.push(outputs.last().unwrap().clone());
            }
            Layer::Upsample(stride) => {
                let out = outputs.last().unwrap().upsample(*stride)?;
                outputs.push(out);
            }
        }
    }

    println!("  forward submit took: {:?}", forward_start.elapsed());
    println!("  (GPU work completes lazily during decode's readback below)");

    // --- Decode ---
    println!("\n--- Post-processing ---");
    let decode_start = Instant::now();
    let detections = decode_yolo_outputs(&yolo_heads, input_w, input_h);
    let decode_elapsed = decode_start.elapsed();
    println!(
        "  decode (incl. GPU sync/readback) took: {:?}",
        decode_elapsed
    );
    println!("Raw detections: {}", detections.len());
    let nms_start = Instant::now();
    let final_dets = apply_nms(&detections, 0.4);
    println!("  NMS took: {:?}", nms_start.elapsed());
    println!("After NMS: {}", final_dets.len());

    // --- Draw boxes on the original image ---
    println!("\n--- Drawing boxes ---");
    let draw_start = Instant::now();
    let mut result_img: RgbImage = img;
    let colors = [
        Rgb([255, 0, 0]),
        Rgb([0, 255, 0]),
        Rgb([0, 0, 255]),
        Rgb([255, 255, 0]),
        Rgb([255, 0, 255]),
        Rgb([0, 255, 255]),
    ];
    for (i, det) in final_dets.iter().enumerate() {
        if let Some(bp) = det.to_original_pixel_coords(scale, left, top, input_w) {
            draw_box(&mut result_img, &bp, colors[i % colors.len()]);
        }
    }
    result_img
        .save(&args.output)
        .map_err(|_| Error::ShapeMissmatch)?;
    println!("  draw + save took: {:?}", draw_start.elapsed());
    println!("Saved: {}", args.output);

    for (i, d) in final_dets.iter().enumerate() {
        let name = COCO_CLASSES.get(d.class_id).copied().unwrap_or("unknown");
        let box_str = d
            .to_original_pixel_coords(scale, left, top, input_w)
            .map(|[x, y, w, h]| format!("({x},{y},{w},{h})"))
            .unwrap_or_else(|| "(-,-,-,-)".to_string());
        println!(
            "  #{} {:<12} conf={:.3} box={}",
            i + 1,
            name,
            d.confidence,
            box_str
        );
    }

    Ok(())
}

/// Resolve a Darknet route/shortcut layer index into an index into the
/// `outputs` / history vectors, where index 0 is the input and index `k >= 1`
/// is the output of layer `k - 1`.
///
/// Negative indices are relative to the current position (`current_len` is the
/// number of entries so far, i.e. input + processed layers). Positive indices
/// are Darknet's 0-based layer numbering, so layer `i` lives at history index
/// `i + 1`.
fn resolve_route_index(i: isize, current_len: usize) -> usize {
    if i < 0 {
        (current_len as isize + i) as usize
    } else {
        (i + 1) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fuse_bn() {
        // out_ch=1, in_ch=1, 1x1 kernel: bn_bias=1, bn_weight=1, mean=0, var=1.
        let (w, b) = fuse_bn(&[2.0], 1, 1, 1, 1, &[1.0], &[1.0], &[0.0], &[1.0]);
        assert_eq!(w.len(), 1);
        assert_eq!(b.len(), 1);
        assert!((b[0] - 1.0).abs() < 1e-5);
        assert!((w[0] - 2.0).abs() < 1e-4);
    }

    #[test]
    fn test_letterbox_aspect_ratio_and_padding() {
        // 100x200 (portrait) into 416x416: scale = min(416/100, 416/200) = 2.08.
        let img = RgbImage::from_pixel(100, 200, Rgb([0, 0, 0]));
        let (lb, scale, left, top) = letterbox(&img, 416, 416);
        assert_eq!(lb.width(), 416);
        assert_eq!(lb.height(), 416);
        assert!((scale - 2.08).abs() < 1e-3);
        assert_eq!(left, 104);
        assert_eq!(top, 0);
        // Padding regions are gray.
        assert_eq!(lb.get_pixel(0, 0), &Rgb([128, 128, 128]));
        assert_eq!(lb.get_pixel(415, 0), &Rgb([128, 128, 128]));
    }

    #[test]
    fn test_decode_head_synthetic() {
        // gw=gh=1, spatial_size=1. data layout: 3 anchors × 85 channels.
        let mut data = vec![0.0f32; 255];
        // Anchor 0: cx/cy raw 0 → 0.5; bw/bh raw 0 → 1.0; conf raw 2 → >0.5.
        data[0] = 0.0;
        data[1] = 0.0;
        data[2] = 0.0;
        data[3] = 0.0;
        data[4] = 2.0; // conf
        data[7] = 2.0; // class 2 logit high
                       // Suppress the other anchors.
        data[89] = -10.0; // anchor 1 conf
        data[174] = -10.0; // anchor 2 conf

        let anchors = [[10.0, 13.0], [16.0, 30.0], [33.0, 23.0]];
        let boxes = decode_head(&data, 1, 1, &anchors, 32, 416, 416);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].class_id, 2);
        assert!(boxes[0].confidence > 0.1);
    }

    #[test]
    fn test_apply_nms_suppresses_lower_confidence_duplicate() {
        let b1 = BBox {
            x: 0.0,
            y: 0.0,
            w: 0.5,
            h: 0.5,
            confidence: 0.9,
            class_id: 0,
        };
        let b2 = BBox {
            x: 0.1,
            y: 0.1,
            w: 0.5,
            h: 0.5,
            confidence: 0.8,
            class_id: 0,
        };
        let kept = apply_nms(&[b1.clone(), b2.clone()], 0.4);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].confidence, 0.9);
    }

    #[test]
    fn test_route_index_resolution() {
        // current_len = number of entries (input + processed layers).
        // A negative -1 at current_len=5 → index 4 (previous layer).
        assert_eq!(resolve_route_index(-1, 5), 4);
        // A positive layer index 8 → history index 9 (input is index 0).
        assert_eq!(resolve_route_index(8, 5), 9);
    }
}
