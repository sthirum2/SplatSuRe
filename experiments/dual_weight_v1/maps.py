"""Authenticate originals and per-camera loss grids; save exact training maps.

Input JSON schema is documented in README.md. The externally verified spec
hash authenticates original-map declarations, map hashes, geometry and grids.
Hashing does not independently establish historical health or originality.
"""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import numpy as np
from PIL import Image
import torch
from . import ARMS, METHOD, RULE
from .losses import nearest_reference, validate_weight

REPO = Path(__file__).resolve().parents[2]
HEX = re.compile(r"[0-9a-f]{64}\Z")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keys(value, expected):
    require(type(value) is dict, "Expected object")
    require(set(value) == set(expected), "Unexpected/missing object keys")


def valid_name(value):
    return type(value) is str and NAME.fullmatch(value) is not None


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def parse_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def checked_bytes(path, expected):
    require(type(expected) is str and HEX.fullmatch(expected), "Invalid SHA256")
    path = Path(path)
    require(path.is_absolute() and path.resolve() == path, "Noncanonical input path")
    require(path.is_file(), f"Missing regular file: {path}")
    raw = path.read_bytes()
    require(digest(raw) == expected, f"SHA256 mismatch: {path}")
    return raw


def write_exclusive(path, raw):
    with Path(path).open("xb") as stream:
        stream.write(raw)


def numeric_tree(value):
    if type(value) is list:
        return all(numeric_tree(v) for v in value)
    return type(value) in (int, float) and math.isfinite(value)


def geometry(value):
    keys(value, ("R", "T", "FoVx", "FoVy", "height", "width"))
    for key in ("height", "width"):
        require(type(value[key]) is int and value[key] > 0, "Bad native dimension")
    require(numeric_tree(value["R"]) and numeric_tree(value["T"]), "Bad R/T")
    r = np.asarray(value["R"], dtype=np.float64)
    t = np.asarray(value["T"], dtype=np.float64)
    require(r.shape == (3, 3) and t.shape == (3,), "Bad R/T shape")
    require(np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-5), "Bad rotation")
    require(abs(np.linalg.det(r) - 1) < 1e-5, "Bad rotation determinant")
    for key in ("FoVx", "FoVy"):
        v = value[key]
        require(
            type(v) in (int, float) and math.isfinite(v) and 0 < v < math.pi,
            "Bad FoV",
        )
    return value


def same_camera(first, second):
    for key in ("R", "T", "FoVx", "FoVy"):
        require(
            np.allclose(first[key], second[key], rtol=0, atol=1e-6),
            f"Camera mismatch: {key}",
        )


def loss_grids(value):
    keys(value, ("sr", "lr", "upscale"))
    for branch in ("sr", "lr"):
        shape = value[branch]
        require(
            type(shape) is list and len(shape) == 2
            and all(type(v) is int and v > 0 for v in shape),
            f"Bad {branch} grid",
        )
    require(type(value["upscale"]) is int and value["upscale"] > 0, "Bad upscale")
    expected = [round(v / value["upscale"]) for v in value["sr"]]
    require(min(expected) > 0 and value["lr"] == expected, "LR rounding mismatch")
    return value


def read_original(view):
    keys(view, ("name", "path", "sha256", "geometry", "loss_grids"))
    require(valid_name(view["name"]), "Bad view name")
    g = geometry(view["geometry"])
    loss_grids(view["loss_grids"])
    raw = checked_bytes(view["path"], view["sha256"])
    try:
        if Path(view["path"]).suffix == ".pty":
            value = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        elif Path(view["path"]).suffix == ".npy":
            array = np.load(io.BytesIO(raw), allow_pickle=False)
            require(isinstance(array, np.ndarray), "Expected ndarray")
            value = torch.from_numpy(array)
        else:
            raise ValueError("Original must be .pty or .npy")
        validate_weight(value)
    except Exception as exc:
        raise ValueError(f"Invalid original: {view['path']}") from exc
    require(tuple(value.shape) == (g["height"], g["width"]), "Native grid mismatch")
    return value.contiguous()


def load_spec(path, expected):
    spec = parse_json(checked_bytes(path, expected))
    keys(spec, ("version", "stage1_rule", "stages"))
    require(type(spec["version"]) is int and spec["version"] == 1, "Bad spec version")
    require(spec["stage1_rule"] == RULE, "Stage 1 identity provenance required")
    stages = spec["stages"]
    require(type(stages) is list and 1 <= len(stages) <= 4, "Bad stages")
    originals, descriptions, names = {}, {}, None
    for index, entry in enumerate(stages, 1):
        keys(entry, ("stage", "kind", "views"))
        require(type(entry["stage"]) is int and entry["stage"] == index,
                "Stages must be ordered 1..N")
        require(entry["kind"] == "original", "Cumulative input forbidden")
        require(type(entry["views"]) is list and entry["views"], "Empty views")
        current, desc = {}, {}
        for view in entry["views"]:
            value = read_original(view)
            name = view["name"]
            require(name not in current, "Duplicate view")
            current[name], desc[name] = value, view
        if names is None:
            names = set(current)
        require(set(current) == names, "Stage coverage mismatch")
        if index > 1:
            for name in names:
                same_camera(descriptions[1][name]["geometry"], desc[name]["geometry"])
        originals[index], descriptions[index] = current, desc
    return spec, originals, descriptions


def native_average(originals, stage, name):
    require(type(stage) is int and stage in originals, "Unavailable stage")
    require(
        all(s in originals and name in originals[s] for s in range(1, stage + 1)),
        "Missing original",
    )
    current = validate_weight(originals[stage][name])
    if stage == 1:
        return current.clone()
    size = tuple(current.shape)
    values = [
        nearest_reference(originals[s][name], size).double()
        for s in range(1, stage)
    ] + [current.double()]
    return torch.stack(values).mean(0).to(current.dtype)


def weights(originals, stage, name, sr_size, lr_size, arm="C"):
    require(arm in ARMS, "Bad arm")
    require(type(stage) is int and stage in originals, "Unavailable stage")
    if arm == "A":
        current = validate_weight(originals[stage][name])
    else:
        current = native_average(originals, stage, name)
    sr = nearest_reference(current, sr_size)
    if stage == 1 or arm in ("A", "B"):
        # Float32 ones preserve the unweighted production LR arithmetic.
        lr = torch.ones(lr_size, dtype=torch.float32)
    else:
        previous = native_average(originals, stage - 1, name)
        lr = nearest_reference(1 - previous, lr_size)
    return sr, lr


class _TemporaryRoot:
    def __init__(self, path):
        self.path = path


@contextmanager
def synthetic_root():
    """Synthetic test capability; cannot choose an arbitrary root via CLI."""
    with tempfile.TemporaryDirectory(prefix="dual-weight-test-", dir="/tmp") as root:
        yield _TemporaryRoot(Path(root))


def reserve(kind, name, temporary=None):
    require(kind in ("packets", "runs") and valid_name(name), "Bad output")
    if temporary is None:
        root = REPO / "experiments/dual_weight_v1"
    else:
        require(isinstance(temporary, _TemporaryRoot), "Bad temporary capability")
        root = temporary.path
    require(root.resolve() == root and root.is_dir(), "Unsafe output root")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in root.parts[1:]:
            child = os.open(
                component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd
            )
            os.close(fd)
            fd = child
        try:
            os.mkdir(kind, dir_fd=fd)
        except FileExistsError:
            pass
        child = os.open(kind, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
        try:
            os.mkdir(name, dir_fd=child)
        finally:
            os.close(child)
    finally:
        os.close(fd)
    return root / kind / name


def npy_bytes(value):
    stream = io.BytesIO()
    np.save(stream, value.cpu().numpy(), allow_pickle=False)
    return stream.getvalue()


def generated_records(originals, descriptions, arm="C"):
    require(arm in ARMS, "Bad arm")
    for stage in sorted(originals):
        for index, name in enumerate(sorted(originals[stage])):
            grids = loss_grids(descriptions[stage][name]["loss_grids"])
            sr, lr = weights(
                originals, stage, name, tuple(grids["sr"]), tuple(grids["lr"]), arm
            )
            for branch, value in (("sr", sr), ("lr", lr)):
                raw = npy_bytes(value)
                yield {
                    "stage": stage, "name": name, "branch": branch,
                    "file": f"s{stage}-{index:06d}-{branch}.npy",
                    "shape": list(value.shape), "dtype": str(value.numpy().dtype),
                    "upscale": grids["upscale"], "sha256": digest(raw),
                }, raw


def pack(spec_path, spec_sha256, name, temporary=None, arm="C"):
    spec, originals, descriptions = load_spec(spec_path, spec_sha256)
    records = list(generated_records(originals, descriptions, arm))
    output = reserve("packets", name, temporary)
    for record, raw in records:
        write_exclusive(output / record["file"], raw)
    manifest = {
        "version": 3, "method": METHOD, "arm": arm,
        "input": {"path": str(Path(spec_path)), "sha256": spec_sha256, "spec": spec},
        "records": [r for r, _ in records],
    }
    raw = json_bytes(manifest)
    write_exclusive(output / "manifest.json", raw)
    return output / "manifest.json", digest(raw)


def load_packet(path, expected):
    manifest = parse_json(checked_bytes(path, expected))
    keys(manifest, ("version", "method", "arm", "input", "records"))
    require(type(manifest["version"]) is int and manifest["version"] == 3,
            "Bad packet version")
    require(type(manifest["arm"]) is str and manifest["arm"] in ARMS, "Bad arm")
    require(json_bytes(manifest["method"]) == json_bytes(METHOD), "Wrong method")
    source = manifest["input"]
    keys(source, ("path", "sha256", "spec"))
    spec, originals, descriptions = load_spec(source["path"], source["sha256"])
    require(json_bytes(spec) == json_bytes(source["spec"]), "Embedded spec mismatch")
    expected_records = list(generated_records(originals, descriptions, manifest["arm"]))
    require(
        json_bytes(manifest["records"])
        == json_bytes([r for r, _ in expected_records]), "Bad generated records",
    )
    folder = Path(path).parent
    require(
        {p.name for p in folder.iterdir()}
        == {"manifest.json"} | {r["file"] for r, _ in expected_records},
        "Unexpected/missing packet files",
    )
    saved = {}
    for record, expected_raw in expected_records:
        raw = checked_bytes(folder / record["file"], record["sha256"])
        require(raw == expected_raw, "Saved derivation mismatch")
        array = np.load(io.BytesIO(raw), allow_pickle=False)
        value = torch.from_numpy(array)
        validate_weight(value)
        require(list(value.shape) == record["shape"], "Saved grid mismatch")
        require(str(array.dtype) == record["dtype"], "Saved dtype mismatch")
        saved.setdefault(record["stage"], {}).setdefault(record["name"], {})[
            record["branch"]
        ] = value
    return manifest, saved, descriptions


def attach(cameras, saved, descriptions, stage, lr_dir, upscale, input_hashes=None):
    require(type(upscale) is int and upscale > 0, "Bad upscale")
    require(stage in saved and stage in descriptions, "Unavailable stage")
    names = [c.image_name for c in cameras]
    require(len(names) == len(set(names)), "Duplicate runtime camera")
    require(set(names) == set(saved[stage]) == set(descriptions[stage]),
            "Runtime camera coverage mismatch")
    for camera in cameras:
        name = camera.image_name
        desc = descriptions[stage][name]
        grids = loss_grids(desc["loss_grids"])
        actual = {
            "R": np.asarray(camera.R).tolist(), "T": np.asarray(camera.T).tolist(),
            "FoVx": float(camera.FoVx), "FoVy": float(camera.FoVy),
            "height": int(camera.image_height), "width": int(camera.image_width),
        }
        geometry(actual)
        same_camera(actual, desc["geometry"])
        image = camera.original_image
        require(image.ndim == 3 and image.shape[0] == 3, "Expected CHW RGB")
        require(list(image.shape[-2:]) == [camera.image_height, camera.image_width],
                "Camera/image mismatch")
        require(list(image.shape[-2:]) == grids["sr"], "Runtime SR grid mismatch")
        require(upscale == grids["upscale"], "Runtime upscale mismatch")
        require([round(v / upscale) for v in image.shape[-2:]] == grids["lr"],
                "Runtime LR grid mismatch")
        keys(saved[stage][name], ("sr", "lr"))
        for branch in ("sr", "lr"):
            value = validate_weight(saved[stage][name][branch])
            require(list(value.shape) == grids[branch], "Saved map grid mismatch")
    lr_dir = Path(lr_dir)
    require(lr_dir.is_absolute() and lr_dir.resolve() == lr_dir, "Bad LR directory")
    files = {}
    for path in lr_dir.iterdir():
        if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            require(path.stem not in files, "Ambiguous LR stem")
            files[path.stem] = path
    for camera in cameras:
        name = camera.image_name
        stem = Path(name).stem
        require(stem in files, f"Missing LR image: {name}")
        path = files[stem]
        raw = path.read_bytes()
        if input_hashes is not None:
            require(input_hashes.get(str(path)) == digest(raw), "LR input changed")
        h, w = descriptions[stage][name]["loss_grids"]["lr"]
        with Image.open(io.BytesIO(raw)) as image:
            require(image.mode == "RGB", "LR input must be RGB")
            array = np.array(image.resize((w, h)), copy=True)
        camera.lr = torch.from_numpy(array).permute(2, 0, 1).float() / 255
        device = camera.original_image.device
        camera.sr_weight_map = saved[stage][name]["sr"].to(device=device).clone()
        camera.lr_weight_map = saved[stage][name]["lr"].to(device=device).clone()


def parser_for():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--spec-sha256", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--arm", choices=tuple(ARMS), default="C")
    parser.add_argument("--storage-cleared", action="store_true")
    parser.add_argument("--accept-existing-ext4-risk", action="store_true",
                        help="Explicit operator authorization despite unresolved ext4 errors")
    return parser


def main(argv=None):
    parser = parser_for()
    args = parser.parse_args(argv)
    if not (args.storage_cleared or args.accept_existing_ext4_risk):
        parser.error("Storage clearance or explicit existing-ext4-risk authorization required before map generation")
    path, sha = pack(args.spec, args.spec_sha256, args.name, arm=args.arm)
    print(json.dumps({"manifest": str(path), "sha256": sha, "arm": args.arm}, indent=2))


if __name__ == "__main__":
    main()

