"""Authenticated in-memory production integration; production files untouched."""
import argparse
import ast
import difflib
import json
import math
from pathlib import Path
import platform
import torch
from arguments import ModelParams, OptimizationParams, PipelineParams
from . import ARMS, METHOD, SCIENCE
from .losses import dual_loss
from .maps import (
    REPO, attach, digest, json_bytes, load_packet, require, reserve,
    valid_name, write_exclusive,
)

TRAIN_SHA = "76524e3e28d3344d2a24421f531a7e6880f8817028cfbc1f4304dfd28def375e"
LOSS_SHA = "a4aac67e93532c9f0c6384990f9d2c5ef7e4497624ea2acd89e39395c1e69217"


def production_source():
    raw = (REPO / "src/train.py").read_bytes()
    require(digest(raw) == TRAIN_SHA, "Production trainer changed")
    require(digest((REPO / "utils/loss_utils.py").read_bytes()) == LOSS_SHA,
            "Production loss changed")
    return raw.decode()


def original_parser_tree(source):
    expected = ast.dump(ast.parse('__name__ == "__main__"', mode="eval").body)
    mains = [
        n for n in ast.parse(source).body
        if isinstance(n, ast.If) and ast.dump(n.test) == expected
    ]
    require(len(mains) == 1, "Unexpected production main")
    nodes, found = [], False
    for node in mains[0].body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "args" for t in node.targets
        ):
            found = True
            break
        nodes.append(node)
    require(found and nodes, "Missing parser boundary")
    return ast.Module(body=nodes, type_ignores=[])


def parser_for(source=None):
    source = production_source() if source is None else source
    namespace = {
        "ArgumentParser": argparse.ArgumentParser, "ModelParams": ModelParams,
        "OptimizationParams": OptimizationParams, "PipelineParams": PipelineParams,
    }
    exec(compile(original_parser_tree(source), "<production-parser>", "exec"), namespace)
    parser = namespace["parser"]
    parser.allow_abbrev = False
    parser.add_argument("--stage", type=int, choices=(1, 2, 3, 4), required=True)
    parser.add_argument("--arm", choices=tuple(ARMS), default="C")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--bundle-sha256", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--storage-cleared", action="store_true")
    parser.add_argument("--accept-existing-ext4-risk", action="store_true",
                        help="Explicit operator authorization despite unresolved ext4 errors")
    parser.add_argument("--validate-only", action="store_true")
    return parser, namespace["lp"], namespace["op"], namespace["pp"]


def parse(argv=None):
    parser, lp, op, pp = parser_for()
    args = parser.parse_args(argv)
    for key in ("gamma", "lambda_dssim"):
        value = getattr(args, key)
        if not math.isfinite(value) or not 0 <= value <= 1:
            parser.error(f"--{key} must be finite in [0,1]")
    if args.ssim_window_size < 1 or args.ssim_window_size % 2 == 0:
        parser.error("--ssim_window_size must be positive and odd")
    if not math.isfinite(args.ssim_window_sigma) or args.ssim_window_sigma <= 0:
        parser.error("--ssim_window_sigma must be finite and positive")
    if args.upscale < 1 or args.iterations < 1:
        parser.error("--upscale and --iterations must be positive")
    if not valid_name(args.run_name) or not args.source_path:
        parser.error("Valid --run-name and --source_path are required")
    if args.model_path:
        parser.error("Use --run-name; arbitrary model output paths forbidden")
    if args.normalize_sr_weights or args.no_sr or args.full_sr:
        parser.error("Normalized reductions and weight overrides excluded")
    if args.weight_maps_path is not None or args.start_checkpoint is not None:
        parser.error("Use authenticated --bundle; resume excluded")
    # Preflight also scans/decodes input files, so requires clearance.
    if not (args.storage_cleared or args.accept_existing_ext4_risk):
        parser.error("Storage clearance or explicit existing-ext4-risk authorization required, including preflight")
    return args, lp, op, pp


def replace_region(source, start, end, replacement):
    require(source.count(start) == 1, f"Unexpected boundary: {start!r}")
    a = source.index(start)
    b = source.index(end, a)
    return source[:a] + replacement + source[b:]


def transformed_source(source):
    source = replace_region(
        source, "    # Load LR images\n", "    if checkpoint:\n",
        "    _dual_attach(scene.getTrainCameras(), upscale)\n\n",
    )
    source = replace_region(
        source,
        "    for cam in scene.getTrainCameras():\n"
        "        if args.weight_maps_path is not None:\n",
        "    viewpoint_stack = scene.getTrainCameras().copy()\n", "",
    )
    start = "        sr_weight = getattr(viewpoint_cam, 'sr_weight_map', None)\n"
    end = "        # Depth regularization\n"
    require(source.count(start) == 1, "Unexpected loss boundary")
    a, b = source.index(start), source.index(end, source.index(start))
    preserved = "".join(
        "    " + line if line.strip() else line
        for line in source[a:b].splitlines(keepends=True)
    )
    experimental = """        else:
            loss, terms = _dual_loss(
                image, gt_sr, render_lr, viewpoint_cam.lr.cuda(),
                viewpoint_cam.sr_weight_map, viewpoint_cam.lr_weight_map,
                gamma=args.gamma, lambda_dssim=opt.lambda_dssim,
                window_size=args.ssim_window_size,
                window_sigma=args.ssim_window_sigma,
            )
            Ll1_sr, Ll1_lr, ssim_val_sr, ssim_val_lr = terms
            Ll1 = args.gamma * Ll1_sr + (1 - args.gamma) * Ll1_lr
            ssim_value = args.gamma * ssim_val_sr + (1 - args.gamma) * ssim_val_lr

"""
    source = (
        source[:a] + '        if args.stage == 1 or args.arm in ("A", "B"):\n'
        + preserved + experimental + source[b:]
    )
    compile(source, "<dual-weight-production>", "exec")
    return source


def exact_diff(original, changed):
    return "".join(difflib.unified_diff(
        original.splitlines(keepends=True), changed.splitlines(keepends=True),
        fromfile="src/train.py", tofile="experiments/dual_weight_v1/trainer.snapshot.py",
    ))


def snapshot(roots):
    result = {}
    for root in roots:
        root = Path(root).absolute()
        require(root.exists() and root.resolve() == root, f"Unsafe/missing input: {root}")
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in files:
            require(not path.is_symlink(), f"Symlink input: {path}")
            if path.is_file():
                result[str(path)] = digest(path.read_bytes())
    require(result, "Empty snapshot")
    return result


def input_roots(args):
    source = Path(args.source_path).resolve()
    require((source / "sparse").is_dir(), "COLMAP scene required")
    require(
        (source / "sparse/0/points3D.ply").is_file(),
        "Existing points3D.ply required; input conversion forbidden",
    )
    args.source_path = str(source)
    args.lr_dir = str(Path(args.lr_dir).resolve())
    images = Path(args.images)
    if not images.is_absolute():
        images = source / images
    roots = [source / "sparse", images, Path(args.lr_dir)]
    if args.depths:
        depths = Path(args.depths)
        roots.append(depths if depths.is_absolute() else source / depths)
    return roots


def run_loop(namespace, args, lp, op, pp):
    namespace["args"] = args
    args.save_iterations = sorted(set(args.save_iterations + [args.iterations]))
    namespace["safe_state"](args.quiet)  # Production seeds Python/NumPy/Torch to 0.
    if not args.disable_viewer:
        namespace["network_gui"].init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    dataset = lp.extract(args)
    dataset.img_ext = args.img_ext
    namespace["training"](
        dataset, op.extract(args), pp.extract(args),
        args.test_iterations, args.save_iterations, args.checkpoint_iterations,
        args.start_checkpoint, args.debug_from, args.upscale,
        skip_test=args.skip_test, lr_dir=args.lr_dir,
    )


def main(argv=None):
    args, lp, op, pp = parse(argv)
    original = production_source()
    changed = transformed_source(original)
    manifest, saved, descriptions = load_packet(args.bundle, args.bundle_sha256)
    require(manifest["arm"] == args.arm, "Packet/CLI arm mismatch")
    require(args.stage in saved, "Requested stage unavailable")
    roots = input_roots(args)
    hashes = snapshot(roots)
    diff = exact_diff(original, changed)
    protocol = {
        "version": 3, "method": METHOD, "scientific_provenance": SCIENCE,
        "storage_authorization": ("operator explicitly accepts unresolved ext4 risk"
                                  if args.accept_existing_ext4_risk else "operator asserts storage clearance"),
        "arguments": vars(args).copy(),
        "seed": 0, "initialization": "unchanged production create_from_pcd; no resume",
        "bundle_sha256": args.bundle_sha256, "input_manifest": manifest["input"],
        "map_records": manifest["records"],
        "authenticated_loss_grids": {
            str(stage): {name: view["loss_grids"] for name, view in sorted(views.items())}
            for stage, views in sorted(descriptions.items())
        },
        "input_hashes": hashes, "production_sha256": TRAIN_SHA,
        "production_losses_sha256": LOSS_SHA,
        "transformed_sha256": digest(changed.encode()),
        "package_hashes": {
            p.name: digest(p.read_bytes())
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "python": platform.python_version(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    if args.validate_only:
        # No GPU imports or run-directory writes. Actual runtime camera matching
        # still occurs in attach(); this is not a GPU/Scene dry run.
        print(json.dumps(protocol, indent=2, allow_nan=False))
        print(diff)
        return
    candidate = REPO / "experiments/dual_weight_v1/runs" / args.run_name
    for root in roots:
        root = root.resolve()
        require(
            root != candidate and root not in candidate.parents
            and candidate not in root.parents, "Input/output overlap",
        )
    output = reserve("runs", args.run_name)
    args.model_path = str(output / "model")
    protocol["arguments"] = vars(args).copy()
    write_exclusive(output / "protocol.json", json_bytes(protocol))
    write_exclusive(output / "production.diff", diff.encode())
    write_exclusive(output / "trainer.snapshot.py", changed.encode())

    def authenticated_attach(cameras, upscale):
        require(snapshot(roots) == hashes, "Inputs changed during Scene construction")
        attach(cameras, saved, descriptions, args.stage, args.lr_dir, upscale, hashes)

    namespace = {
        "__name__": "dual_weight_production", "__file__": str(REPO / "src/train.py"),
        "_dual_attach": authenticated_attach, "_dual_loss": dual_loss,
    }
    exec(compile(changed, namespace["__file__"], "exec"), namespace)
    run_loop(namespace, args, lp, op, pp)
    require(snapshot(roots) == hashes, "Inputs changed during training")
    write_exclusive(output / "completed.json", json_bytes({"completed": True}))


if __name__ == "__main__":
    main()

