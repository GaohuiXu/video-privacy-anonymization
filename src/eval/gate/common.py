"""Common data loader for the official 60-clip (20-subject) clustered-bootstrap privacy & utility gate."""
import json
import os

import numpy as np

from pipeline.paths import BENCH_DIR, E2R_DIR, RUNS, SUBSET_E2R, WEIGHTS

BENCH = BENCH_DIR
OLD_SUBSET = SUBSET_E2R
NEW_SUBSET = os.path.join(BENCH, "w1_prep", "subset_30_59.json")
OLD_RAW = os.path.join(E2R_DIR, "preds", "e2r_raw")
NEW_RAW = os.path.join(BENCH, "w1_prep", "preds_orig", "e2r_raw")
E2R_IMAGES = os.path.join(E2R_DIR, "images", "e2r_raw")
W1_FRAMES = os.path.join(BENCH, "w1_prep", "frames")

CHANNELS = ("body_fg", "body_in", "dino")
TASKS = ("same", "cross_raw", "cross_gen", "within")
TASK_LABEL = {"same": "Same-Clip", "cross_raw": "Cross-Clip (vs Raw)", "cross_gen": "Cross-Clip (vs Gen)", "within": "Within-Session"}
METRIC_LABEL = {"auc": "AUC", "top1": "top-1"}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(path + ".part", path)


def combine_subsets(old, new):
    """Merge the base 30 clips (0..29) and extended 30 clips (30..59) into one COCO subset."""
    clips = sorted(old["clips"] + new["clips"], key=lambda c: c["index"])
    images = sorted(old["images"] + new["images"], key=lambda im: im["id"])
    anns = sorted(old["annotations"] + new["annotations"], key=lambda a: (a["image_id"], a["id"]))
    assert [c["index"] for c in clips] == list(range(len(clips))), "Clip indices must be 0..n-1"
    assert len({im["id"] for im in images}) == len(images), "Duplicate image_id"
    assert len({a["id"] for a in anns}) == len(anns), "Duplicate annotation id"
    return {
        "info": {"description": "Official 60-clip privacy & utility gate subset"},
        "images": images, "annotations": anns, "clips": clips, "categories": old["categories"],
    }


class Dataset:
    """60-clip (or 30-clip) index and per-channel embedding loader."""

    def __init__(self, subset, subset_path, raw_dirs, has_new):
        self.subset = subset
        self.subset_path = subset_path
        self.raw_dirs = raw_dirs
        self.has_new = has_new
        self.clips = sorted(subset["clips"], key=lambda c: c["index"])
        self.n_clips = len(self.clips)
        self.clip_names = [c["clip"] for c in self.clips]
        self.subjects = np.array([c["subject"] for c in self.clips])
        self.persons = sorted(set(self.subjects.tolist()))
        self.t_of = {im["id"]: im["t"] for im in subset["images"]}
        self.img_ids = np.array(sorted(self.t_of))
        self.frames_of = {}
        for ci in range(self.n_clips):
            ids = self.img_ids[self.img_ids // 1000 == ci]
            assert len(ids) > 0, f"Clip index {ci} has no frames"
            self.frames_of[ci] = ids
        self.ann_info = {
            a["id"]: (a["image_id"] // 1000, self.t_of[a["image_id"]], a["bbox"][3])
            for a in subset["annotations"] if a.get("e0_target")
        }
        self.targets = {}
        for a in subset["annotations"]:
            if not a.get("e0_target"):
                continue
            key = (a["image_id"] // 1000, self.t_of[a["image_id"]])
            if key not in self.targets or (
                a["bbox"][2] * a["bbox"][3] > self.targets[key]["bbox"][2] * self.targets[key]["bbox"][3]
            ):
                self.targets[key] = a
        self.n_frames = max(self.t_of.values()) + 1
        self._ann_cache = {}
        self.clips_of_person = {
            p: np.array([c["index"] for c in self.clips if c["subject"] == p])
            for p in self.persons
        }
        self.img_of_person = {
            p: np.concatenate([self.frames_of[c] for c in self.clips_of_person[p]])
            for p in self.persons
        }

    def write_combined_subset(self, path):
        write_json(self.subset, path)
        self.subset_path = path

    def load_raw(self, channel):
        embs, ids = [], []
        for d in self.raw_dirs:
            p = os.path.join(d, f"{channel}.npz")
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing raw embedding file: {p}")
            z = np.load(p)
            embs.append(z["emb"])
            ids.append(z["ann_ids"])
        emb, ann = np.concatenate(embs), np.concatenate(ids)
        assert len({int(a) for a in ann}) == len(ann), f"Duplicate raw ann_id in {channel}"
        return emb, ann

    def run_dirs(self, spec):
        dirs = [spec["old"]]
        if spec.get("new") and os.path.normpath(spec["new"]) != os.path.normpath(spec["old"]):
            dirs.append(spec["new"])
        return dirs

    def _dir_ann(self, d):
        if d not in self._ann_cache:
            p = os.path.join(d, "emb", "ann_ids.npy")
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing run ann_ids: {p}")
            self._ann_cache[d] = np.load(p)
        return self._ann_cache[d]

    def _dir_clips(self, d):
        return {self.ann_info[int(a)][0] for a in self._dir_ann(d)}

    def dir_covers_all(self, d, clips=None):
        clips = set(range(self.n_clips)) if clips is None else set(clips)
        return clips <= self._dir_clips(d)

    def dir_for_clips(self, spec, clips):
        for d in self.run_dirs(spec):
            if set(clips) <= self._dir_clips(d):
                return d
        raise ValueError(f"{spec.get('name', spec['old'])} does not cover clips {sorted(clips)[:5]}...")

    def load_run_channel(self, spec, channel):
        dirs = self.run_dirs(spec)
        loaded = []
        for d in dirs:
            p = os.path.join(d, "emb", f"{channel}.npy")
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing run embedding: {p}")
            ann = self._dir_ann(d)
            loaded.append((d, np.load(p), ann))
        for d, emb, ann in loaded:
            if self.dir_covers_all(d):
                return emb, ann
        emb = np.concatenate([x[1] for x in loaded])
        ann = np.concatenate([x[2] for x in loaded])
        known = set(self.ann_info)
        missing = [int(a) for a in ann if int(a) not in known]
        if missing:
            raise ValueError(f"{len(missing)} ann_ids not in subset (e.g. {missing[:5]})")
        assert len({int(a) for a in ann}) == len(ann), f"Duplicate run ann_id in {channel}"
        return emb, ann

    def image_path(self, run_kind, run_dir, clip, t):
        if run_kind == "original":
            ci = self.clip_names.index(clip)
            if ci < 30:
                return os.path.join(E2R_IMAGES, f"{clip}_{t:03d}.png")
            return os.path.join(W1_FRAMES, f"{clip}_{t:03d}.png")
        return os.path.join(run_dir, "images", os.path.basename(os.path.normpath(run_dir)), f"{clip}_{t:03d}.png")


def load_dataset(old_subset=OLD_SUBSET, new_subset=NEW_SUBSET, old_raw=OLD_RAW, new_raw=NEW_RAW, allow_missing_new=True):
    old = load_json(old_subset)
    new = load_json(new_subset) if new_subset and os.path.exists(new_subset) else None
    if new and len(new.get("clips", [])) == 30:
        subset = combine_subsets(old, new)
        return Dataset(subset, None, [old_raw, new_raw], True)
    if not allow_missing_new:
        raise FileNotFoundError(f"Missing extended 30-clip subset: {new_subset}")
    return Dataset(old, old_subset, [old_raw], False)
