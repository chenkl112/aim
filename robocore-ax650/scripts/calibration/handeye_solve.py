#!/usr/bin/env python3
"""Solve camera-to-gimbal rotation and optionally fixed-pivot translation."""
import argparse
import ast
import json
from pathlib import Path
import re
import cv2
import numpy as np
from circle_grid import object_points


def rotation(q):
    q = np.asarray(q, float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-6:
        raise ValueError('Invalid wxyz quaternion')
    w, x, y, z = q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def mean_rotation(matrices):
    u, _, vt = np.linalg.svd(np.sum(matrices, axis=0))
    return u @ np.diag([1,1,np.linalg.det(u @ vt)]) @ vt


def angle(matrix):
    return np.degrees(np.arccos(np.clip((np.trace(matrix)-1)/2, -1, 1)))


def check_motion(rotations):
    vectors = np.asarray([cv2.Rodrigues(rotations[0].T @ r)[0].ravel() for r in rotations])
    singular = np.linalg.svd(vectors, compute_uv=False)
    if (np.linalg.norm(vectors, axis=1).max() < np.radians(10) or
            singular[1] < np.radians(2)*np.sqrt(len(rotations)) or
            singular[1] < .1*singular[0]):
        raise ValueError('Insufficient yaw AND pitch diversity; single-axis motion cannot calibrate this transform')
    return singular.tolist()


def fit_rotation(Q, B, positions, train, limit_deg):
    check_motion([Q[i] for i in train])
    rng = np.random.default_rng(20261128)
    subsets = [train] + [rng.choice(train, min(8,len(train)),replace=False) for _ in range(24)]
    best = None
    for indices in subsets:
        try:
            X, _ = cv2.calibrateHandEye([Q[i] for i in indices], [np.zeros(3) for _ in indices],
                                        [B[i] for i in indices], [positions[i] for i in indices],
                                        method=cv2.CALIB_HAND_EYE_PARK)
            if not np.isfinite(X).all() or np.linalg.det(X) < .999:
                continue
            W = mean_rotation([Q[i] @ X @ B[i] for i in indices])
            errors = np.asarray([angle(W.T @ Q[i] @ X @ B[i]) for i in train])
            score = np.median(errors)
            if best is None or score < best[0]:
                best = (score, X, W, errors)
        except (cv2.error, np.linalg.LinAlgError):
            continue
    if best is None:
        raise ValueError('Hand-eye rotation solver failed')
    inliers = np.asarray(train)[best[3] <= limit_deg]
    if len(inliers) < 12 or len(inliers) < .8*len(train):
        raise ValueError('Too many inconsistent poses; check fixed board, O/+X ordering and IMU frame convention')
    check_motion([Q[i] for i in inliers])
    X, _ = cv2.calibrateHandEye([Q[i] for i in inliers], [np.zeros(3) for _ in inliers],
                                [B[i] for i in inliers], [positions[i] for i in inliers],
                                method=cv2.CALIB_HAND_EYE_PARK)
    W = mean_rotation([Q[i] @ X @ B[i] for i in inliers])
    return X, W, inliers


def evaluate(Q, B, positions, mount, translation, fit_pivot, limit_deg=1, limit_position=.03):
    if len(Q) < 15:
        raise ValueError('At least 15 paired stationary poses required; 20-30 recommended')
    if (mount.shape != (3,3) or not np.isfinite(mount).all() or
            not np.allclose(mount.T @ mount,np.eye(3),atol=1e-5) or np.linalg.det(mount)<.999):
        raise ValueError('R_gimbal2imubody must be a known proper rotation; it is held fixed')
    test = np.arange(0,len(Q),5)
    train = np.asarray([i for i in range(len(Q)) if i not in test])
    X, W, inliers = fit_rotation(Q, B, positions, train, limit_deg)
    errors = np.asarray([angle(W.T @ Q[i] @ X @ B[i]) for i in range(len(Q))])
    result = {'poses':len(Q), 'training_inliers':inliers.tolist(), 'held_out_indices':test.tolist(),
              'rotation_errors_deg':errors.tolist(),
              'held_out_rotation_rms_deg':float(np.sqrt(np.mean(errors[test]**2))),
              'R_gimbal2imubody_fixed':mount.tolist(), 'R_camera2gimbal':(mount.T @ X).tolist(),
              'translation_method':'not estimated',
              'passed':bool(np.max(errors[inliers]) <= limit_deg and
                            np.sqrt(np.mean(errors[test]**2)) <= limit_deg)}
    if translation is not None or fit_pivot:
        if fit_pivot:
            # Q_i (X t_board_in_camera_i + t_camera_in_imu) = fixed board position.
            A = np.vstack([np.column_stack((Q[i], -np.eye(3))) for i in inliers])
            rhs = np.concatenate([-Q[i] @ X @ positions[i] for i in inliers])
            solution, _, rank, singular = np.linalg.lstsq(A, rhs, rcond=None)
            if rank != 6 or singular[0]/singular[-1] > 100:
                raise ValueError('Translation is unobservable or poorly conditioned under fixed-pivot model')
            t_imu, board_position = solution[:3], solution[3:]
            result['translation_method'] = 'fixed intersecting rotation axes; this mechanical assumption must hold'
            result['translation_condition'] = float(singular[0]/singular[-1])
        else:
            t_imu = mount @ np.asarray(translation, float)
            board_position = np.mean([Q[i] @ (X @ positions[i]+t_imu) for i in inliers],axis=0)
            result['translation_method'] = 'user measured camera optical center in gimbal FLU coordinates'
        positions_world = np.asarray([Q[i] @ (X @ positions[i]+t_imu) for i in range(len(Q))])
        errors_position = np.linalg.norm(positions_world-board_position,axis=1)
        result.update(t_camera2gimbal=(mount.T @ t_imu).tolist(),
                      position_errors_m=errors_position.tolist(),
                      held_out_position_rms_m=float(np.sqrt(np.mean(errors_position[test]**2))))
        result['passed'] = bool(result['passed'] and np.isfinite(t_imu).all() and
                                np.linalg.norm(t_imu) < 2 and
                                np.sqrt(np.mean(errors_position[test]**2)) <= limit_position)
    return result


def replace_camera_field(text, key, value):
    section = re.search(r'(?ms)^\[camera\]\s*\n(.*?)(?=^\[|\Z)',text)
    if section is None:
        raise ValueError('Missing camera section')
    body = section.group(1)
    pattern = r'(?m)^'+re.escape(key)+r'\s*=\s*(?:\[[^\]]*\]|[^\n]*)'
    replacement = key+' = '+value
    updated, count = re.subn(pattern,lambda _:replacement,body,flags=re.S if value.startswith('[') else 0)
    if count != 1:
        raise ValueError('Expected exactly one camera.'+key)
    return text[:section.start(1)]+updated+text[section.end(1):]


def main(args):
    folder = Path(args.dataset)
    intrinsics = json.loads((folder/'intrinsics.json').read_text())
    samples = json.loads((folder/'samples.json').read_text())
    source = (folder/'source.toml').read_text()
    section = re.search(r'(?ms)^\[camera\]\s*\n(.*?)(?=^\[|\Z)',source)
    match = None if section is None else re.search(
        r'(?ms)^R_gimbal2imubody\s*=\s*(\[.*?\])',section.group(1))
    if match is None:
        raise ValueError('Missing camera.R_gimbal2imubody')
    mount = np.asarray(ast.literal_eval(re.sub(r'#[^\n]*','',match.group(1))),float).reshape(3,3)
    K = np.asarray(intrinsics['camera_matrix'],float)
    D = np.asarray(intrinsics['distortion_coefficients'],float)
    Q, B, positions, reprojection = [], [], [], []
    for sample in samples:
        centers = np.asarray(sample['centers_xy'],np.float32).reshape(49,1,2)
        if not np.isfinite(centers).all():
            raise ValueError('Nonfinite circle centers')
        ok, rv, tv = cv2.solvePnP(object_points()/1000,centers,K,D)
        if not ok or not np.isfinite(tv).all() or tv[2,0] <= 0:
            raise ValueError('Invalid circle-board PnP pose')
        projected, _ = cv2.projectPoints(object_points()/1000,rv,tv,K,D)
        error = float(np.sqrt(np.mean(np.sum((projected-centers)**2,axis=2))))
        if error > 1:
            raise ValueError('PnP reprojection RMS exceeds 1 px: '+sample['image'])
        Q.append(rotation(sample['q_wxyz']))
        B.append(cv2.Rodrigues(rv)[0])
        positions.append(tv.ravel())
        reprojection.append(error)
    result = evaluate(Q,B,positions,mount,args.translation_m,args.fit_fixed_pivot,
                      args.max_rotation_deg,args.max_position_m)
    result['reprojection_rms_px'] = reprojection
    destination = folder/'extrinsics_result.json'
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not result['passed']:
        raise SystemExit('Held-out validation failed; report saved, no candidate config written')
    if 't_camera2gimbal' in result:
        fields = {'R_camera2gimbal':np.asarray(result['R_camera2gimbal']).ravel().tolist(),
                  't_camera2gimbal':result['t_camera2gimbal'],
                  'camera_matrix':K.ravel().tolist(),'distort_coeffs':D.ravel().tolist(),
                  'width':intrinsics['image_width'],'height':intrinsics['image_height']}
        for key,value in fields.items():
            source = replace_camera_field(source,key,json.dumps(value))
        candidate = folder/'ax650_rm27_calibrated.candidate.toml'
        candidate.write_text(source)
        print('CANDIDATE='+str(candidate))
    else:
        print('Rotation solved; translation was not estimated. No full extrinsic config was generated.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    translation = parser.add_mutually_exclusive_group()
    translation.add_argument('--translation-m',type=float,nargs=3,metavar=('X','Y','Z'))
    translation.add_argument('--fit-fixed-pivot',action='store_true',
                             help='Only when yaw/pitch axes intersect at a fixed center and base never moves')
    parser.add_argument('--max-rotation-deg',type=float,default=1.0)
    parser.add_argument('--max-position-m',type=float,default=.03)
    main(parser.parse_args())
