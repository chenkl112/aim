#!/usr/bin/env python3
"""Solve stationary 7x7 / 20 mm poses with sp_vision_25's IPPE + Tsai method.

All input image points and intrinsics refer to raw, unrotated camera frames.
Only candidate files are produced; the live configuration is never modified.
Optional image-coordinate normalization and LM PnP refinement are explicitly
marked extensions and use separate reports and candidate filenames.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np

from circle_grid import object_points
from handeye_solve import angle, check_motion, mean_rotation, replace_camera_field, rotation


UPSTREAM = 'https://github.com/chenkl112/sp_vision_25'
METHOD = 'SOLVEPNP_IPPE + CALIB_HAND_EYE_TSAI'
MEASURED_TRANSLATION_M = (0.17, 0.08, 0.008)
CANDIDATES = ('sp25_raw.candidate.toml', 'sp25_rot180.candidate.toml')
REFINED_CANDIDATES = ('sp25_refined_raw.candidate.toml', 'sp25_refined_rot180.candidate.toml')
ASSUMPTIONS = [
    'The board and base remain fixed; yaw/pitch axes intersect at a fixed gimbal origin. '
    'Every t_gimbal2world is zero, as in the upstream solver.',
    'R_gimbal2imubody is a supplied, fixed input. Its physical axes and quaternion '
    'direction are not independently verified by hand-eye residuals.',
    'Quaternion order is wxyz and its rotation maps IMU body to absolute coordinates.',
    'All stored centers retain the same physical board-point identities across poses. '
    'Images are not redetected or reordered by this solver.',
    'IPPE selects the same single PnP solution as the upstream implementation; '
    'planar pose ambiguity still requires adequate tilted observations.',
    'A numerical validation pass does not independently validate mechanical assumptions '
    'or establish aiming accuracy.',
]


def method_description(image_rotation=0, refine_pnp=False):
    steps = []
    if image_rotation == 180:
        steps.append('ROTATE_IMAGE_180 (pixels + K + D)')
    steps.append('SOLVEPNP_IPPE')
    if refine_pnp:
        steps.append('solvePnPRefineLM')
    steps.append('CALIB_HAND_EYE_TSAI')
    return ' + '.join(steps)


def proper_rotation(value, name):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5, rtol=0)
            or abs(np.linalg.det(matrix) - 1) > 1e-5):
        raise ValueError(name + ' must be a finite proper rotation')
    return matrix


def read_mount(source):
    section = re.search(r'(?ms)^\[camera\]\s*\n(.*?)(?=^\[|\Z)', source)
    match = None if section is None else re.search(
        r'(?ms)^R_gimbal2imubody\s*=\s*(\[.*?\])', section.group(1))
    if match is None:
        raise ValueError('Missing camera.R_gimbal2imubody in source.toml')
    values = ast.literal_eval(re.sub(r'#[^\n]*', '', match.group(1)))
    return proper_rotation(np.asarray(values, float).reshape(3, 3), 'R_gimbal2imubody')


def camera_parameters(intrinsics):
    if (intrinsics.get('grid_columns'), intrinsics.get('grid_rows'),
            intrinsics.get('circle_center_spacing_mm')) != (7, 7, 20):
        raise ValueError('Expected 7x7 symmetric circles with 20 mm center spacing')
    K = np.asarray(intrinsics['camera_matrix'], float).reshape(3, 3)
    D = np.asarray(intrinsics['distortion_coefficients'], float).reshape(-1)
    width, height = int(intrinsics['image_width']), int(intrinsics['image_height'])
    if (not np.isfinite(K).all() or not np.isfinite(D).all()
            or not np.allclose(K[2], [0, 0, 1]) or K[0, 0] <= 0 or K[1, 1] <= 0
            or width <= 0 or height <= 0):
        raise ValueError('Invalid camera intrinsics or image dimensions')
    if D.size not in (4, 5, 8):
        raise ValueError('180-degree candidate supports standard 4, 5 or 8 distortion coefficients')
    return K, D, width, height


def fit_handeye(Qg, B, positions_mm, indices, method=cv2.CALIB_HAND_EYE_TSAI):
    """Fit camera -> gimbal; input and returned translations are millimeters."""
    indices = np.asarray(indices, dtype=int)
    selected = [Qg[i] for i in indices]
    motion = check_motion(selected)
    # 固定转动中心模型同时估计相机偏移和标定板世界位置，须有完整秩。
    design = np.vstack([np.column_stack((q, -np.eye(3))) for q in selected])
    singular = np.linalg.svd(design, compute_uv=False)
    rank = int(np.linalg.matrix_rank(design))
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else float('inf')
    if rank != 6 or condition > 100:
        raise ValueError('Fixed-pivot translation is unobservable or poorly conditioned')
    R, t_mm = cv2.calibrateHandEye(
        selected, [np.zeros((3, 1)) for _ in indices],
        [B[i] for i in indices], [positions_mm[i].reshape(3, 1) for i in indices],
        method=method)
    R = proper_rotation(R, 'Hand-eye rotation')
    t_mm = np.asarray(t_mm, float).reshape(3)
    if not np.isfinite(t_mm).all():
        raise ValueError('Hand-eye translation is nonfinite')
    return R, t_mm, {'motion_singular_values_rad': motion,
                     'translation_design_rank': rank, 'translation_condition': condition}


def pose_errors(Qg, B, positions_mm, R, t_mm, reference_indices):
    """Use only reference_indices to estimate the fixed board's world pose."""
    world_rotations = [q @ R @ b for q, b in zip(Qg, B)]
    world_positions = np.asarray([q @ (R @ p + t_mm)
                                  for q, p in zip(Qg, positions_mm)]) / 1000
    board_R = mean_rotation([world_rotations[i] for i in reference_indices])
    board_position = np.mean(world_positions[reference_indices], axis=0)
    errors_r = np.asarray([angle(board_R.T @ r) for r in world_rotations])
    errors_p = np.linalg.norm(world_positions - board_position, axis=1)
    return errors_r, errors_p, board_R, board_position


def error_summary(errors_r, errors_p, indices):
    indices = np.asarray(indices, dtype=int)
    return {'indices': indices.tolist(),
            'rotation_rms_deg': float(np.sqrt(np.mean(errors_r[indices] ** 2))),
            'rotation_max_deg': float(np.max(errors_r[indices])),
            'position_rms_m': float(np.sqrt(np.mean(errors_p[indices] ** 2))),
            'position_max_m': float(np.max(errors_p[indices]))}


def within_limits(summary, rotation_limit, position_limit):
    # 不丢弃离群点：每个已采集姿态都必须满足指定的最大误差。
    return (summary['rotation_max_deg'] <= rotation_limit
            and summary['position_max_m'] <= position_limit)


def evaluate(Q, B, positions_mm, mount, max_rotation_deg=1.0, max_position_m=0.03,
             measured_translation_m=MEASURED_TRANSLATION_M, camera_frame='raw_camera'):
    """Evaluate known PnP poses, then refit all samples using Tsai.

    Q contains IMU-body-to-absolute rotations. B maps board to camera_frame;
    positions_mm contains the board origins in that same camera frame, in mm.
    Returned camera rotations also refer to camera_frame. solve_samples converts
    all reported camera rotations back to raw camera coordinates when needed.
    The deterministic split holds out indices 0, 5, 10, ... before any fit.
    """
    if (not np.isfinite([max_rotation_deg, max_position_m]).all()
            or max_rotation_deg <= 0 or max_position_m <= 0):
        raise ValueError('Validation thresholds must be finite and positive')
    mount = proper_rotation(mount, 'R_gimbal2imubody')
    Q = np.asarray(Q, dtype=float)
    B = np.asarray(B, dtype=float)
    positions_mm = np.asarray(positions_mm, dtype=float)
    count = len(Q)
    if count < 15:
        raise ValueError('At least 15 stationary paired poses are required; 20-30 recommended')
    if Q.shape != (count, 3, 3) or B.shape != Q.shape or positions_mm.shape != (count, 3):
        raise ValueError('Pose arrays must have matching N x 3 x 3 rotations and N x 3 translations')
    if not np.isfinite(positions_mm).all():
        raise ValueError('Nonfinite board translations')
    for i in range(count):
        proper_rotation(Q[i], 'Q[%d]' % i)
        proper_rotation(B[i], 'B[%d]' % i)
    measured = np.asarray(measured_translation_m, float)
    if measured.shape != (3,) or not np.isfinite(measured).all():
        raise ValueError('Measured translation must contain three finite meter values')

    Qg = np.asarray([mount.T @ q @ mount for q in Q])
    all_indices = np.arange(count)
    held_out = all_indices[::5]
    training = all_indices[all_indices % 5 != 0]
    R_train, t_train, train_geometry = fit_handeye(Qg, B, positions_mm, training)
    er, ep, board_R, board_p = pose_errors(Qg, B, positions_mm, R_train, t_train, training)
    train_summary = error_summary(er, ep, training)
    test_summary = error_summary(er, ep, held_out)
    validation_passed = (within_limits(train_summary, max_rotation_deg, max_position_m)
                         and within_limits(test_summary, max_rotation_deg, max_position_m))
    report = {
        'method': METHOD, 'poses': count, 'assumptions': ASSUMPTIONS,
        'camera_frame': camera_frame,
        'recommended_pose_count': 20,
        'R_gimbal2imubody_fixed': mount.tolist(),
        'physical_gimbal_frame_independently_verified': False,
        'translation_method': 'Tsai hand-eye; all t_gimbal2world = 0; mm converted to m',
        'thresholds': {'max_rotation_deg': max_rotation_deg, 'max_position_m': max_position_m,
                       'policy': 'every training, held-out and final-fit pose must pass; no outlier removal'},
        'validation': {
            'passed': bool(validation_passed), 'training': train_summary, 'held_out': test_summary,
            'camera_frame': camera_frame,
            'R_camera2gimbal': R_train.tolist(), 't_camera2gimbal_m': (t_train / 1000).tolist(),
            'rotation_errors_deg': er.tolist(), 'position_errors_m': ep.tolist(),
            'reference_board_R_world': board_R.tolist(), 'reference_board_position_world_m': board_p.tolist(),
            **train_geometry,
        },
    }

    # 留出误差仍来自上面的训练集拟合；下面全量拟合不用于重算留出分数。
    R_final, t_final_mm, final_geometry = fit_handeye(Qg, B, positions_mm, all_indices)
    er, ep, board_R, board_p = pose_errors(
        Qg, B, positions_mm, R_final, t_final_mm, all_indices)
    final_summary = error_summary(er, ep, all_indices)
    t_final = t_final_mm / 1000
    report.update({
        'R_camera2gimbal': R_final.tolist(), 't_camera2gimbal': t_final.tolist(),
        'final_fit': {'summary': final_summary, 'rotation_errors_deg': er.tolist(),
                      'position_errors_m': ep.tolist(), 'board_R_world': board_R.tolist(),
                      'board_position_world_m': board_p.tolist(), **final_geometry},
        'passed': bool(validation_passed and within_limits(
            final_summary, max_rotation_deg, max_position_m)),
        'measured_translation_comparison': {
            'historical_measured_t_camera2gimbal_m': measured.tolist(),
            'tsai_minus_measured_m': (t_final - measured).tolist(),
            'difference_norm_m': float(np.linalg.norm(t_final - measured)),
            'used_for_fit_or_candidate': False,
            'note': 'Historical user measurement in the stated gimbal frame; '
                    'frame convention and fixed-pivot geometry require independent verification.',
        },
    })
    try:
        R_park, t_park_mm, _ = fit_handeye(
            Qg, B, positions_mm, all_indices, cv2.CALIB_HAND_EYE_PARK)
        report['park_crosscheck'] = {
            'status': 'computed', 'used_for_fit_or_pass_decision': False,
            'camera_frame': camera_frame,
            'rotation_difference_deg': float(angle(R_final.T @ R_park)),
            'translation_difference_m': float(np.linalg.norm(t_final_mm - t_park_mm) / 1000),
            'R_camera2gimbal': R_park.tolist(), 't_camera2gimbal_m': (t_park_mm / 1000).tolist(),
        }
    except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
        report['park_crosscheck'] = {'status': 'failed', 'error': str(error),
                                    'used_for_fit_or_pass_decision': False}
    return report


def solve_samples(samples, intrinsics, mount, max_rotation_deg=1.0, max_position_m=0.03,
                  max_reprojection_px=1.0, measured_translation_m=MEASURED_TRANSLATION_M,
                  *, image_rotation=0, refine_pnp=False):
    """Solve stored raw points; optionally normalize the camera frame and refine PnP.

    image_rotation transforms pixel coordinates, intrinsics and distortion
    together. Point identities and the supplied IMU mounting matrix never change.
    All primary R_camera2gimbal outputs retain raw-camera input semantics.
    """
    K, D, width, height = camera_parameters(intrinsics)
    if image_rotation not in (0, 180):
        raise ValueError('Image rotation must be 0 or 180 degrees')
    if not np.isfinite(max_reprojection_px) or max_reprojection_px <= 0:
        raise ValueError('Reprojection threshold must be finite and positive')
    if not isinstance(samples, list) or len(samples) < 15:
        raise ValueError('At least 15 stationary paired poses are required; 20-30 recommended')
    solver_frame = 'raw_camera' if image_rotation == 0 else 'raw_camera_rotated_180'
    raw_to_solver = np.eye(3) if image_rotation == 0 else np.diag([-1., -1., 1.])
    if image_rotation == 180:
        K, D, _, _ = rotate_camera_180(K, D, np.eye(3), np.zeros(3), width, height)
    points_mm = object_points()
    Q, B, positions, reprojection = [], [], [], []
    initial_reprojection = []
    for i, sample in enumerate(samples):
        label = sample.get('image', 'sample %d' % i)
        centers = np.asarray(sample['centers_xy'], np.float32).reshape(49, 1, 2)
        if (not np.isfinite(centers).all() or np.any(centers < 0)
                or np.any(centers[:, 0, :] > [width - 1, height - 1])):
            raise ValueError('Invalid raw circle centers: ' + label)
        if image_rotation == 180:
            centers = np.asarray([width - 1, height - 1], np.float32) - centers
        ok, rv, tv = cv2.solvePnP(points_mm, centers, K, D, flags=cv2.SOLVEPNP_IPPE)
        if not ok or not np.isfinite(rv).all() or not np.isfinite(tv).all():
            raise ValueError('IPPE failed: ' + label)
        initial_projected, _ = cv2.projectPoints(points_mm, rv, tv, K, D)
        initial_reprojection.append(float(np.sqrt(np.mean(
            np.sum((initial_projected - centers) ** 2, axis=2)))))
        if refine_pnp:
            rv, tv = cv2.solvePnPRefineLM(points_mm, centers, K, D, rv, tv)
            if not np.isfinite(rv).all() or not np.isfinite(tv).all():
                raise ValueError('LM-refined PnP pose is nonfinite: ' + label)
        board_R = cv2.Rodrigues(rv)[0]
        if np.min((points_mm @ board_R.T + tv.reshape(3))[:, 2]) <= 0:
            raise ValueError('IPPE placed board points behind camera: ' + label)
        projected, _ = cv2.projectPoints(points_mm, rv, tv, K, D)
        rms = float(np.sqrt(np.mean(np.sum((projected - centers) ** 2, axis=2))))
        reprojection.append(rms)
        if not np.isfinite(rms) or rms > max_reprojection_px:
            stage = 'IPPE + LM' if refine_pnp else 'IPPE'
            raise ValueError('%s reprojection exceeds %.3f px: %s (%.3f px)'
                             % (stage, max_reprojection_px, label, rms))
        Q.append(rotation(sample['q_wxyz']))
        B.append(board_R)
        positions.append(tv.reshape(3))
    result = evaluate(Q, B, positions, mount, max_rotation_deg, max_position_m,
                      measured_translation_m, camera_frame=solver_frame)
    # X_solver maps rotated camera coordinates to gimbal. Since p_solver=S p_raw,
    # X_raw=X_solver S. Translation and board-world coordinates are unchanged.
    for block in (result, result['validation'], result['park_crosscheck']):
        if 'R_camera2gimbal' not in block:
            continue
        solver_R = np.asarray(block['R_camera2gimbal'], float)
        block['R_solver_camera2gimbal'] = solver_R.tolist()
        block['solver_camera_frame'] = solver_frame
        block['R_camera2gimbal'] = (solver_R @ raw_to_solver).tolist()
        block['camera_frame'] = 'raw_camera'
        block['translation_frame'] = 'supplied_gimbal'
    extended = bool(image_rotation or refine_pnp)
    result['method'] = method_description(image_rotation, refine_pnp)
    result['strict_upstream_method'] = not extended
    result['solver_options'] = {'image_rotation_deg': image_rotation,
                                'refine_pnp_lm': bool(refine_pnp)}
    result['coordinate_convention'] = {
        'stored_centers': 'raw unrotated image pixels',
        'solver_camera_frame': solver_frame,
        'R_camera2gimbal': 'raw camera -> supplied gimbal frame',
        'R_solver_camera2gimbal': 'solver_camera_frame -> supplied gimbal frame',
        'translation': 'camera optical center in supplied gimbal frame; meters',
        'R_raw_camera2solver_camera': raw_to_solver.tolist(),
        'board_world_poses': 'world frame derived from the supplied R_gimbal2imubody',
    }
    if extended:
        result['assumptions'] = ASSUMPTIONS + [
            'This is an explicitly selected extension of the upstream method. '
            'Image coordinates may be rotated together with K and D before fitting; '
            'optional solvePnPRefineLM minimizes per-view reprojection error from the IPPE initial pose. '
            'The supplied IMU mounting matrix, point ordering and validation limits are unchanged.']
    result['reprojection_rms_px'] = reprojection
    result['ippe_initial_reprojection_rms_px'] = initial_reprojection
    result['max_reprojection_px'] = max_reprojection_px
    result['input_images'] = [s.get('image') for s in samples]
    result['pnp_translation_units'] = 'mm'
    return result


def rotate_camera_180(K, D, R, t, width, height):
    """Return intrinsics/extrinsics for an actual 180-degree rotated input image.

    A preview-only rotation requires no parameter conversion. Translation remains
    the camera optical center expressed in gimbal coordinates.
    """
    K = np.asarray(K, float).reshape(3, 3).copy()
    D = np.asarray(D, float).reshape(-1).copy()
    if D.size not in (4, 5, 8):
        raise ValueError('Unsupported distortion model for 180-degree conversion')
    K[0, 2] = width - 1 - K[0, 2]
    K[1, 2] = height - 1 - K[1, 2]
    D[2:4] *= -1
    return K, D, np.asarray(R, float) @ np.diag([-1., -1., 1.]), np.asarray(t, float).copy()


def candidate_text(source, K, D, R, t, width, height, rotation_deg, method=METHOD):
    fields = {'R_camera2gimbal': np.asarray(R).ravel().tolist(),
              't_camera2gimbal': np.asarray(t).ravel().tolist(),
              'camera_matrix': np.asarray(K).ravel().tolist(),
              'distort_coeffs': np.asarray(D).ravel().tolist(), 'width': width, 'height': height}
    for key, value in fields.items():
        source = replace_camera_field(source, key, json.dumps(value))
    return ('# Generated by sp25_solve.py; review candidate only.\n'
            + '# Solver: ' + method + '\n'
            + '# Required runtime image rotation from raw: %d degrees.\n' % rotation_deg
            + '# A preview-only rotation does not change the runtime image convention.\n'
            + '# Translation assumes a fixed common yaw/pitch center; supplied IMU axes are unverified.\n'
            + source)


def atomic_text(path, text):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def main(args):
    folder = Path(args.dataset)
    if not folder.is_dir():
        raise SystemExit('Dataset directory does not exist: ' + str(folder))
    image_rotation = getattr(args, 'image_rotation', 0)
    refine_pnp = getattr(args, 'refine_pnp', False)
    extended = bool(image_rotation or refine_pnp)
    candidates = REFINED_CANDIDATES if extended else CANDIDATES
    method = method_description(image_rotation, refine_pnp)
    # Keep earlier results recoverable, but never leave stale candidates beside a failed report.
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for name in candidates:
        existing = folder / name
        if existing.exists():
            existing.rename(existing.with_name(existing.name + '.' + stamp + '.previous'))
    report = {'method': method, 'strict_upstream_method': not extended,
              'upstream': UPSTREAM, 'created_utc': stamp,
              'passed': False, 'assumptions': ASSUMPTIONS, 'candidate_files': []}
    destination = folder / ('sp25_refined_result.json' if extended else 'sp25_result.json')
    try:
        intrinsics = json.loads((folder / 'intrinsics.json').read_text())
        samples = json.loads((folder / 'samples.json').read_text())
        report['input_sample_count'] = len(samples)
        exclusions = folder / 'excluded_samples.json'
        if exclusions.exists():
            excluded = json.loads(exclusions.read_text())
            if extended and excluded:
                raise ValueError('Extension mode requires all input samples; nonempty exclusions are not allowed')
            excluded_images = {entry['image'] for entry in excluded}
            report['excluded_samples'] = excluded
            samples = [sample for sample in samples
                       if sample.get('image') not in excluded_images]
        report['all_input_samples_used'] = len(samples) == report['input_sample_count']
        session = json.loads((folder / 'session.json').read_text())
        source_bytes = (folder / 'source.toml').read_bytes()
        source = source_bytes.decode()
        report['session'] = session
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        report['source_config_sha256'] = source_hash
        if session.get('source_config_sha256', source_hash) != source_hash:
            raise ValueError('source.toml differs from the snapshot recorded by capture')
        coordinates = session.get('image_coordinates', '')
        if coordinates and not str(coordinates).lower().startswith('raw'):
            raise ValueError('Stored centers must use raw, unrotated image coordinates')
        report['input_image_coordinates'] = coordinates or 'raw unrotated (capture-tool convention)'
        report.update(solve_samples(
            samples, intrinsics, read_mount(source), args.max_rotation_deg,
            args.max_position_m, args.max_reprojection_px, args.measured_translation_m,
            image_rotation=image_rotation, refine_pnp=refine_pnp))
        if report['passed']:
            K, D, width, height = camera_parameters(intrinsics)
            R, t = np.asarray(report['R_camera2gimbal']), np.asarray(report['t_camera2gimbal'])
            rotated = rotate_camera_180(K, D, R, t, width, height)
            # Build both texts before writing either candidate.
            raw_text = candidate_text(source, K, D, R, t, width, height, 0, method)
            rotated_text = candidate_text(source, *rotated, width, height, 180, method)
            atomic_text(folder / candidates[0], raw_text)
            atomic_text(folder / candidates[1], rotated_text)
            report['candidate_files'] = [
                {'path': str(folder / candidates[0]), 'runtime_rotation_from_raw_deg': 0},
                {'path': str(folder / candidates[1]), 'runtime_rotation_from_raw_deg': 180}]
    except (ValueError, KeyError, TypeError, OSError, cv2.error, np.linalg.LinAlgError) as error:
        report.update(passed=False, error=str(error), candidate_files=[])
        # Partial output failures must not leave an apparently usable candidate.
        for name in candidates:
            path = folder / name
            if path.exists():
                path.rename(path.with_name(path.name + '.' + stamp + '.incomplete'))
    atomic_text(destination, json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('SP25 %s: %s' % ('PASS' if report['passed'] else 'FAIL', destination))
    if 'validation' in report:
        test = report['validation']['held_out']
        print('Held out: rotation RMS %.4f deg; position RMS %.4f m'
              % (test['rotation_rms_deg'], test['position_rms_m']))
        print('Tsai minus historical measured translation: %.4f m (Euclidean distance)'
              % report['measured_translation_comparison']['difference_norm_m'])
    if not report['passed']:
        print(report.get('error', 'Pose validation failed; no candidate configuration written.'))
        return 1
    for candidate in report['candidate_files']:
        print('CANDIDATE=' + candidate['path'])
    print('Candidates only; physical IMU axes and fixed-pivot geometry still require independent verification.')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('--image-rotation', type=int, choices=(0, 180), default=0,
                        help='Rotate pixels, K and D together before PnP; output rotations still use raw camera coordinates')
    parser.add_argument('--refine-pnp', action='store_true',
                        help='Explicit upstream extension: refine each IPPE pose with solvePnPRefineLM')
    parser.add_argument('--max-rotation-deg', type=float, default=1.0)
    parser.add_argument('--max-position-m', type=float, default=0.03)
    parser.add_argument('--max-reprojection-px', type=float, default=1.0)
    parser.add_argument('--measured-translation-m', type=float, nargs=3,
                        default=MEASURED_TRANSLATION_M, metavar=('X', 'Y', 'Z'),
                        help='Historical measurement for comparison only; never used in the fit')
    raise SystemExit(main(parser.parse_args()))
