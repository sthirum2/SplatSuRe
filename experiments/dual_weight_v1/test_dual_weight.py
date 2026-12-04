"""CPU-only regression tests; run only after administrator storage clearance."""
import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from utils.loss_utils import ssim, weighted_ssim
from . import METHOD, RULE
from .losses import components, dual_loss, nearest_reference
from .maps import (
    attach, digest, json_bytes, load_packet, load_spec, native_average, pack,
    parse_json, parser_for as map_parser, reserve, synthetic_root, weights,
    write_exclusive,
)
from .train import (
    exact_diff, parse, parser_for, production_source, run_loop, transformed_source,
)


def resize(value, size):
    return F.interpolate(value[None, None], size, mode="nearest")[0, 0]


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.rand(3, 9, 13, requires_grad=True)
        self.y = torch.rand_like(self.x)
        self.z = torch.rand(3, 5, 7)
        self.sw, self.lw = torch.rand(9, 13), torch.rand(5, 7)

    def down(self):
        return F.interpolate(
            self.x[None], (5, 7), mode="bicubic", antialias=True,
            align_corners=False,
        )[0]

    def equivalent(self, first, second):
        torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)
        a = torch.autograd.grad(first, self.x, retain_graph=True)[0]
        b = torch.autograd.grad(second, self.x, retain_graph=True)[0]
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)

    def test_production_loss_gradient_equivalence(self):
        down = self.down()
        for weight in (torch.zeros_like(self.sw), torch.ones_like(self.sw), self.sw):
            for dtype in (torch.float32, torch.float64):
                w = weight.to(dtype)
                l1 = (
                    0.4 * (torch.abs(self.x - self.y) * w[None]).mean()
                    + 0.6 * torch.abs(down - self.z).mean()
                )
                similarity = (
                    0.4 * weighted_ssim(self.x, self.y, w)
                    + 0.6 * ssim(down, self.z)
                )
                old = 0.8 * l1 + 0.2 * (1 - similarity)
                new, _ = dual_loss(
                    self.x, self.y, down, self.z, w, torch.ones_like(self.lw)
                )
                self.equivalent(old, new)

    def test_all_one_loss_gradient_equivalence(self):
        down = self.down()
        old = 0.8 * (
            0.4 * torch.abs(self.x - self.y).mean()
            + 0.6 * torch.abs(down - self.z).mean()
        ) + 0.2 * (1 - (
            0.4 * ssim(self.x, self.y) + 0.6 * ssim(down, self.z)
        ))
        new, _ = dual_loss(
            self.x, self.y, down, self.z,
            torch.ones_like(self.sw), torch.ones_like(self.lw),
        )
        self.equivalent(old, new)

    def test_each_branch_zero_one_spatial_components(self):
        for image, target, base in (
            (self.x, self.y, self.sw), (self.down(), self.z, self.lw)
        ):
            for weight in (torch.zeros_like(base), torch.ones_like(base), base):
                l1, similarity = components(image, target, weight)
                self.equivalent(
                    l1, (torch.abs(image - target) * weight[None]).mean()
                )
                self.equivalent(similarity, weighted_ssim(image, target, weight))

    def test_zero_weight_offset_and_gradient(self):
        loss, _ = dual_loss(
            self.x, self.y, self.down(), self.z,
            torch.zeros_like(self.sw), torch.zeros_like(self.lw),
        )
        torch.testing.assert_close(loss, torch.tensor(0.2))
        self.assertEqual(torch.autograd.grad(loss, self.x)[0].abs().sum().item(), 0)

    def test_branch_isolation(self):
        lr = torch.rand(3, 5, 7, requires_grad=True)
        for sr_on in (False, True):
            sw = torch.ones_like(self.sw) if sr_on else torch.zeros_like(self.sw)
            lw = torch.zeros_like(self.lw) if sr_on else torch.ones_like(self.lw)
            loss, _ = dual_loss(self.x, self.y, lr, self.z, sw, lw)
            gs, gl = torch.autograd.grad(loss, (self.x, lr))
            self.assertEqual(gs.abs().sum().item() == 0, not sr_on)
            self.assertEqual(gl.abs().sum().item() == 0, sr_on)

    def test_actual_bicubic_gradient_to_sr_render(self):
        loss, _ = dual_loss(
            self.x, self.y, self.down(), self.z,
            torch.zeros_like(self.sw), self.lw,
        )
        g = torch.autograd.grad(loss, self.x)[0]
        self.assertTrue(torch.isfinite(g).all().item())
        self.assertGreater(g.abs().sum().item(), 0)

    def test_nearest_parity_odd_grids(self):
        for source in ((2, 3), (5, 7), (9, 13)):
            value = torch.linspace(0, 1, source[0] * source[1]).reshape(source)
            for target in ((1, 1), (3, 5), (4, 6), (7, 11), (13, 19)):
                torch.testing.assert_close(
                    nearest_reference(value, target), resize(value, target),
                    atol=0, rtol=0,
                )

    def test_invalid_weights_and_loss_grids(self):
        for bad in (
            torch.full((2, 3), float("nan")), torch.full((2, 3), -0.1),
            torch.full((2, 3), 1.1), torch.ones(2, 3, dtype=torch.int64),
        ):
            with self.assertRaises(ValueError):
                nearest_reference(bad, (5, 7))
        with self.assertRaises(ValueError):
            components(self.x, self.y, torch.ones(2, 3))
        with self.assertRaises(ValueError):
            components(self.x, self.y, self.sw, window_size=2)


class MapTests(unittest.TestCase):
    def setUp(self):
        self.context = synthetic_root()
        self.cap = self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)
        self.root = self.cap.path
        self.geo = {
            "R": np.eye(3).tolist(), "T": [0., 0., 0.],
            "FoVx": 1., "FoVy": .7, "height": 68, "width": 122,
        }
        self.spec = {"version": 1, "stage1_rule": RULE, "stages": []}
        # Synthetic SR sizes; Stage 2 reproduces the user-supplied Museum LR
        # size. No claim that the synthetic Stage 2 SR size is real Museum data.
        sr_sizes = ((137, 245), (289, 493), (31, 47), (43, 65))
        for stage, native in enumerate(((68, 122), (5, 7), (7, 9), (9, 11)), 1):
            dtype = np.float64 if stage == 2 else np.float32
            array = np.linspace(.02 * stage, .70 + .04 * stage,
                                native[0] * native[1], dtype=dtype).reshape(native)
            path = self.root / f"original-{stage}.npy"
            stream = io.BytesIO()
            np.save(stream, array, allow_pickle=False)
            raw = stream.getvalue()
            write_exclusive(path, raw)
            sr = list(sr_sizes[stage - 1])
            self.spec["stages"].append({
                "stage": stage, "kind": "original", "views": [{
                    "name": "view.jpg", "path": str(path), "sha256": digest(raw),
                    "geometry": dict(self.geo, height=native[0], width=native[1]),
                    "loss_grids": {
                        "sr": sr, "lr": [round(v / 2) for v in sr], "upscale": 2,
                    },
                }],
            })
        self.spec_path = self.root / "input.json"
        self.save_spec()
        self.lr_dir = self.root / "lr"
        self.lr_dir.mkdir()
        Image.fromarray(np.full((6, 8, 3), 100, dtype=np.uint8)).save(
            self.lr_dir / "view.png"
        )

    def save_spec(self):
        raw = json_bytes(self.spec)
        self.spec_path.write_bytes(raw)
        self.spec_sha = digest(raw)

    def packet(self, name="packet", arm="C"):
        return pack(self.spec_path, self.spec_sha, name, self.cap, arm)

    def camera(self, stage=2):
        h, w = self.spec["stages"][stage - 1]["views"][0]["loss_grids"]["sr"]
        return SimpleNamespace(
            image_name="view.jpg", image_height=h, image_width=w,
            original_image=torch.zeros(3, h, w), R=np.eye(3), T=np.zeros(3),
            FoVx=1., FoVy=.7,
        )

    def test_saved_tensors_are_attached_exactly_all_stages_and_arms(self):
        for arm in ("A", "B", "C"):
            path, sha = self.packet(name=arm, arm=arm)
            manifest, saved, descriptions = load_packet(path, sha)
            self.assertEqual(manifest["method"], METHOD)
            self.assertEqual(manifest["arm"], arm)
            with patch(
                "experiments.dual_weight_v1.maps.weights",
                side_effect=AssertionError("attach recomputed maps"),
            ), patch(
                "experiments.dual_weight_v1.maps.native_average",
                side_effect=AssertionError("attach recomputed averages"),
            ):
                for stage in range(1, 5):
                    camera = self.camera(stage)
                    attach([camera], saved, descriptions, stage, self.lr_dir, 2)
                    grids = descriptions[stage]["view.jpg"]["loss_grids"]
                    self.assertEqual(list(camera.lr.shape[-2:]), grids["lr"])
                    for branch, attached in (
                        ("sr", camera.sr_weight_map), ("lr", camera.lr_weight_map)
                    ):
                        record = next(r for r in manifest["records"]
                                      if r["stage"] == stage and r["branch"] == branch)
                        disk = torch.from_numpy(np.load(
                            path.parent / record["file"], allow_pickle=False
                        ))
                        self.assertEqual(record["shape"], grids[branch])
                        self.assertEqual(attached.dtype, disk.dtype)
                        self.assertTrue(torch.equal(attached, disk))
                        self.assertTrue(torch.equal(attached, saved[stage]["view.jpg"][branch]))
                        self.assertNotEqual(
                            attached.data_ptr(), saved[stage]["view.jpg"][branch].data_ptr()
                        )
            self.assertEqual(tuple(saved[2]["view.jpg"]["lr"].shape), (144, 246))
            self.assertEqual(saved[2]["view.jpg"]["sr"].dtype, torch.float64)

    def test_native_averages_and_saved_complements(self):
        _, originals, _ = load_spec(self.spec_path, self.spec_sha)
        path, sha = self.packet()
        _, saved, desc = load_packet(path, sha)

        def reference(stage):
            current = originals[stage]["view.jpg"]
            if stage == 1:
                return current.clone()
            values = [
                resize(originals[s]["view.jpg"], tuple(current.shape)).double()
                for s in range(1, stage)
            ] + [current.double()]
            return torch.stack(values).mean(0).to(current.dtype)

        for stage in range(1, 5):
            torch.testing.assert_close(
                native_average(originals, stage, "view.jpg"), reference(stage),
                atol=0, rtol=0,
            )
            grids = desc[stage]["view.jpg"]["loss_grids"]
            self.assertTrue(torch.equal(
                saved[stage]["view.jpg"]["sr"],
                resize(reference(stage), tuple(grids["sr"])),
            ))
            expected_lr = (
                torch.ones(grids["lr"]) if stage == 1 else
                resize(1 - reference(stage - 1), tuple(grids["lr"]))
            )
            self.assertTrue(torch.equal(saved[stage]["view.jpg"]["lr"], expected_lr))

    def test_a_b_c_comparison_only_changes_declared_weights(self):
        _, originals, _ = load_spec(self.spec_path, self.spec_sha)
        sr_size, lr_size = (13, 19), (7, 11)
        a_sr, a_lr = weights(originals, 2, "view.jpg", sr_size, lr_size, "A")
        b_sr, b_lr = weights(originals, 2, "view.jpg", sr_size, lr_size, "B")
        c_sr, c_lr = weights(originals, 2, "view.jpg", sr_size, lr_size, "C")
        self.assertTrue(torch.equal(a_sr, resize(originals[2]["view.jpg"], sr_size)))
        self.assertTrue(torch.equal(b_sr, c_sr))
        self.assertTrue(torch.equal(a_lr, torch.ones(lr_size)))
        self.assertTrue(torch.equal(a_lr, b_lr))
        self.assertTrue(torch.equal(c_lr, resize(1 - originals[1]["view.jpg"], lr_size)))

    def test_native_order_not_direct_loss_grid_mean(self):
        originals = {
            1: {"v": torch.tensor([[0., 1.]])}, 2: {"v": torch.zeros(1, 3)},
            3: {"v": torch.zeros(1, 5)},
        }
        sr, _ = weights(originals, 2, "v", (1, 4), (1, 2))
        self.assertTrue(torch.equal(sr, torch.tensor([[0., 0., 0., .5]])))
        direct = (resize(originals[1]["v"], (1, 4))
                  + resize(originals[2]["v"], (1, 4))) / 2
        self.assertFalse(torch.equal(sr, direct))
        _, lr = weights(originals, 3, "v", (1, 5), (1, 4))
        self.assertTrue(torch.equal(lr, torch.tensor([[1., 1., 1., .5]])))
        self.assertFalse(torch.equal(lr, 1 - direct))

    def test_nonrecursive_average_and_dtype(self):
        originals = {
            1: {"v": torch.zeros(2, 3)}, 2: {"v": torch.ones(2, 3)},
            3: {"v": torch.ones(2, 3)},
            4: {"v": torch.ones(2, 3, dtype=torch.float64)},
        }
        third = native_average(originals, 3, "v")
        fourth = native_average(originals, 4, "v")
        torch.testing.assert_close(third, torch.full((2, 3), 2 / 3))
        torch.testing.assert_close(fourth, torch.full((2, 3), .75, dtype=torch.float64))
        self.assertEqual(third.dtype, torch.float32)
        self.assertEqual(fourth.dtype, torch.float64)
        self.assertFalse(torch.equal(third, torch.full((2, 3), .75)))

    def test_float64_accumulation_then_cast(self):
        originals = {
            1: {"v": torch.ones(2, 3)},
            2: {"v": torch.full((2, 3), 2**-24)},
            3: {"v": torch.full((2, 3), 2**-24)},
        }
        expected = torch.stack([originals[s]["v"].double() for s in (1, 2, 3)]).mean(0).float()
        self.assertTrue(torch.equal(native_average(originals, 3, "v"), expected))

    def test_stage1_identity(self):
        _, originals, _ = load_spec(self.spec_path, self.spec_sha)
        original = originals[1]["view.jpg"]
        for arm in ("A", "B", "C"):
            sr, lr = weights(originals, 1, "view.jpg", tuple(original.shape), (2, 3), arm)
            self.assertTrue(torch.equal(sr, original))
            self.assertTrue(torch.equal(lr, torch.ones_like(lr)))

    def test_runtime_geometry_grid_upscale_and_coverage_rejection(self):
        path, sha = self.packet()
        _, saved, desc = load_packet(path, sha)
        bad_pose = self.camera()
        bad_pose.T[0] = .01
        bad_grid = self.camera()
        h, w = bad_grid.original_image.shape[-2:]
        bad_grid.image_height = h + 1
        bad_grid.original_image = torch.zeros(3, h + 1, w)
        for cameras, upscale in (
            ([bad_pose], 2), ([bad_grid], 2), ([self.camera()], 3),
            ([], 2), ([self.camera(), self.camera()], 2),
        ):
            with self.assertRaises(ValueError):
                attach(cameras, saved, desc, 2, self.lr_dir, upscale)

    def test_hash_rejection(self):
        path, sha = self.packet()
        with self.assertRaises(ValueError):
            load_packet(path, "0" * 64)
        manifest = json.loads(path.read_text())
        target = path.parent / manifest["records"][0]["file"]
        target.write_bytes(target.read_bytes() + b"corrupt")
        with self.assertRaises(ValueError):
            load_packet(path, sha)
        original = Path(self.spec["stages"][0]["views"][0]["path"])
        original.write_bytes(original.read_bytes() + b"corrupt")
        with self.assertRaises(ValueError):
            load_spec(self.spec_path, self.spec_sha)

    def test_missing_saved_map_and_extra_file_rejection(self):
        path, sha = self.packet()
        manifest = json.loads(path.read_text())
        target = path.parent / manifest["records"][0]["file"]
        raw = target.read_bytes()
        target.unlink()
        with self.assertRaises(ValueError):
            load_packet(path, sha)
        target.write_bytes(raw)
        (path.parent / "unexpected").write_bytes(b"extra")
        with self.assertRaises(ValueError):
            load_packet(path, sha)

    def test_record_grid_and_json_type_tampering_rejected(self):
        path, _ = self.packet()
        base = json.loads(path.read_text())
        for change in (
            lambda m: m["records"][0].update(stage=True),
            lambda m: m["records"][0].update(shape=[68, 122]),
            lambda m: m.update(version=2),
        ):
            manifest = copy.deepcopy(base)
            change(manifest)
            raw = json_bytes(manifest)
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                load_packet(path, digest(raw))

    def test_strict_provenance_and_schema(self):
        base = copy.deepcopy(self.spec)
        changes = [
            lambda s: s.update(extra=1), lambda s: s.update(version=True),
            lambda s: s.update(stage1_rule="invent-ones"),
            lambda s: s["stages"][1].update(kind="cumulative"),
            lambda s: s["stages"][1].update(stage=3),
            lambda s: s["stages"][1].update(views=[]),
            lambda s: s["stages"][0]["views"][0].update(sha256="bad"),
            lambda s: s["stages"][0]["views"][0]["geometry"].update(height=4),
            lambda s: s["stages"][1]["views"][0]["geometry"].update(T=[1, 0, 0]),
            lambda s: s["stages"][0]["views"].append(
                copy.deepcopy(s["stages"][0]["views"][0])
            ),
            lambda s: s["stages"][1]["views"][0]["loss_grids"].update(lr=[68, 122]),
            lambda s: s["stages"][1]["views"][0]["loss_grids"].update(upscale=True),
            lambda s: s["stages"][1]["views"][0]["loss_grids"].update(extra=1),
            lambda s: s["stages"][1]["views"][0].pop("loss_grids"),
        ]
        for change in changes:
            self.spec = copy.deepcopy(base)
            change(self.spec)
            self.save_spec()
            with self.assertRaises(ValueError):
                load_spec(self.spec_path, self.spec_sha)

    def test_duplicate_keys_and_malformed_json(self):
        for raw in (
            b'{"a":1,"a":2}', b'{"x":{"a":1,"a":2}}',
            b'{"a":NaN}', b'{"a":Infinity}', b'{"a":',
        ):
            with self.assertRaises(ValueError):
                parse_json(raw)

    def test_safe_exclusive_outputs(self):
        self.packet()
        with self.assertRaises(FileExistsError):
            self.packet()
        for name in ("../escape", "/tmp/escape", ".", "..", "bad/name"):
            with self.assertRaises(ValueError):
                reserve("runs", name, self.cap)
        with self.assertRaises(ValueError):
            reserve("runs", "test", self.root)
        (self.root / "packets/link").symlink_to(self.lr_dir, target_is_directory=True)
        with self.assertRaises(FileExistsError):
            reserve("packets", "link", self.cap)

    def test_lr_missing_ambiguous_and_changed_rejection(self):
        path, sha = self.packet()
        _, saved, desc = load_packet(path, sha)
        with self.assertRaises(ValueError):
            attach([self.camera()], saved, desc, 2, self.lr_dir, 2, {})
        image = self.lr_dir / "view.png"
        raw = image.read_bytes()
        image.unlink()
        with self.assertRaises(ValueError):
            attach([self.camera()], saved, desc, 2, self.lr_dir, 2)
        image.write_bytes(raw)
        Image.new("RGB", (8, 6)).save(self.lr_dir / "view.jpg")
        with self.assertRaises(ValueError):
            attach([self.camera()], saved, desc, 2, self.lr_dir, 2)


class IntegrationTests(unittest.TestCase):
    def argv(self, arm="C"):
        return [
            "--stage", "2", "--arm", arm,
            "--bundle", "/tmp/example/manifest.json",
            "--bundle-sha256", "0" * 64, "--run-name", "stage2",
            "-s", "/tmp/source", "--images", "stage2_sr", "--lr_dir", "/tmp/lr",
            "--upscale", "2", "--gamma", ".4", "--lambda_dssim", ".2",
            "--ssim_window_size", "11", "--ssim_window_sigma", "1.5",
            "--iterations", "30000", "--save_iterations", "7000", "30000",
            "--checkpoint_iterations", "7000", "30000",
            "--eval", "--skip_test", "--disable_viewer", "--validate-only",
            "--storage-cleared",
        ]

    def test_complete_cli_and_entrypoint_wiring_all_arms(self):
        for arm in ("A", "B", "C"):
            args, lp, op, pp = parse(self.argv(arm))
            calls = {}
            namespace = {
                "safe_state": lambda quiet: calls.update(quiet=quiet),
                "training": lambda *a, **kw: calls.update(pos=a, kw=kw),
            }
            run_loop(namespace, args, lp, op, pp)
            self.assertEqual(args.arm, arm)
            self.assertIs(namespace["args"], args)
            self.assertEqual(calls["pos"][0].images, "stage2_sr")
            self.assertEqual(calls["pos"][1].lambda_dssim, .2)
            self.assertEqual(calls["pos"][4], [7000, 30000])
            self.assertEqual(calls["pos"][8], 2)
            self.assertEqual(calls["kw"], {"skip_test": True, "lr_dir": "/tmp/lr"})

    def test_production_cli_options_retained(self):
        parser, _, _, _ = parser_for()
        for option in (
            "-s", "-m", "-r", "--images", "--depths", "--optimizer_type",
            "--position_lr_init", "--depth_l1_weight_init", "--normalize_sr_weights",
            "--render_debug", "--img_ext", "--ip", "--port", "--debug_from",
            "--detect_anomaly", "--test_iterations", "--save_iterations", "--quiet",
            "--checkpoint_iterations", "--start_checkpoint", "--weight_maps_path",
            "--lr_dir", "--gamma", "--ssim_window_size", "--ssim_window_sigma",
            "--upscale", "--no_sr", "--full_sr", "--skip_test", "--disable_viewer",
        ):
            self.assertIn(option, parser._option_string_actions)
        args = map_parser().parse_args([
            "--spec", "/tmp/spec.json", "--spec-sha256", "0" * 64,
            "--name", "maps", "--arm", "B", "--storage-cleared",
        ])
        self.assertEqual(args.arm, "B")

    def test_invalid_cli_and_missing_clearance(self):
        for extra in (
            ["--normalize_sr_weights"], ["--full_sr"], ["-m", "/tmp/arbitrary"],
            ["--run-name", "../escape"], ["--start_checkpoint", "/tmp/checkpoint"],
            ["--gamma", "nan"], ["--ssim_window_size", "2"], ["--upscale", "0"],
            ["--unknown-option"],
        ):
            with self.assertRaises(SystemExit):
                parse(self.argv() + extra)
        with self.assertRaises(SystemExit):
            parse([v for v in self.argv() if v != "--storage-cleared"])
        risk_args, _, _, _ = parse(
            [v for v in self.argv() if v != "--storage-cleared"]
            + ["--accept-existing-ext4-risk"]
        )
        self.assertFalse(risk_args.storage_cleared)
        self.assertTrue(risk_args.accept_existing_ext4_risk)

    def test_exact_production_diff_boundaries(self):
        original = production_source()
        changed = transformed_source(original)
        compile(changed, "<test-transformed>", "exec")
        suffix = "        # Depth regularization\n"
        self.assertEqual(original[original.index(suffix):], changed[changed.index(suffix):])
        self.assertEqual(
            original[:original.index("    # Load LR images\n")],
            changed[:changed.index("    _dual_attach(")],
        )
        start = "        sr_weight = getattr(viewpoint_cam, 'sr_weight_map', None)\n"
        a, b = original.index(start), original.index(suffix)
        preserved = "".join(
            "    " + line if line.strip() else line
            for line in original[a:b].splitlines(keepends=True)
        )
        self.assertIn(
            '        if args.stage == 1 or args.arm in ("A", "B"):\n' + preserved,
            changed,
        )
        downsample = (
            "        render_lr = torch.nn.functional.interpolate("
            "image.unsqueeze(0), (lr_h, lr_w), mode='bicubic', "
            "antialias=True, align_corners=False).squeeze(0)\n"
        )
        self.assertIn(downsample, original)
        self.assertIn(downsample, changed)
        self.assertIn("_dual_loss", exact_diff(original, changed))
        with self.assertRaises(ValueError):
            transformed_source(original.replace("    # Load LR images\n", "    # changed\n"))


if __name__ == "__main__":
    unittest.main()

