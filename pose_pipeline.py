"""
Конвейер распознавания поз (PPF+ICP) — ВЫНЕСЕН из test.py на уровень модуля,
чтобы его можно было вызывать как из основного процесса (последовательно), так и
из воркеров ProcessPool (параллельно по кластерам). Логика идентична версии,
жившей в ppf_debug; замыкания заменены на явные контексты Static/Frame.

Разделение:
  • Static — строится ОДИН раз (модель, обученный PPF-детектор, гейты, ICP-оценщики,
    производные пороги). В параллельном режиме каждый воркер строит свой Static в
    initializer (амортизируется по кадрам).
  • Frame  — по-кадровые данные (глубина z, маска, плоскость опоры, интринсики).
  • run_cluster(S, F, ci, cl) — полная обработка ОДНОГО кластера (независима от
    других → можно в отдельный процесс). Возвращает (logs, found-инстансы).
    cl_full / footprint_p90 / финальная полировка делаются в ОСНОВНОМ процессе
    (им нужны scene_raw / rgb), чтобы не гонять эти данные в воркеры.
"""
import os
import copy
import time
import numpy as np
import cv2
import open3d as o3d
from scipy.spatial import cKDTree
from numba import njit


def limit_thread_oversubscription():
    """В воркере: гасим внутреннюю многопоточность OpenCV (open3d/OpenMP душится
    через OMP_NUM_THREADS=1, выставленную в РОДИТЕЛЕ до spawn — дети наследуют)."""
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


@njit(cache=True)
def _eval_pose_nb(spts, snrms, P, tpts, tnrms, max_dist,
                  has_plane, plane_n, plane_p0, tol,
                  use_vis, z_obs, valid, fx, fy, cx, cy, W, H, margin):
    """Нативная (Numba) версия eval по РАЗРЕЖЁННОЙ модели (spts/snrms): за ОДИН
    вызов считает три гейта — mf (доля точек с близким нормал-согласованным соседом
    в кластере, NN брутфорсом), vf (free-space violation), bf (под плоскостью).
    P — поза 4×4. Возвращает (mf, vf, bf)."""
    M = spts.shape[0]
    N = tpts.shape[0]
    md2 = max_dist * max_dist
    ok = 0
    below = 0
    nvis = 0
    viol = 0
    for i in range(M):
        x = spts[i, 0]; y = spts[i, 1]; zc = spts[i, 2]
        px = P[0, 0]*x + P[0, 1]*y + P[0, 2]*zc + P[0, 3]
        py = P[1, 0]*x + P[1, 1]*y + P[1, 2]*zc + P[1, 3]
        pz = P[2, 0]*x + P[2, 1]*y + P[2, 2]*zc + P[2, 3]
        if has_plane:
            s = ((px - plane_p0[0])*plane_n[0] + (py - plane_p0[1])*plane_n[1]
                 + (pz - plane_p0[2])*plane_n[2])
            if s < -tol:
                below += 1
        best = 1e30
        bj = -1
        for j in range(N):
            dx = px - tpts[j, 0]; dy = py - tpts[j, 1]; dz = pz - tpts[j, 2]
            d2 = dx*dx + dy*dy + dz*dz
            if d2 < best:
                best = d2
                bj = j
        if best <= md2 and bj >= 0:
            nx = snrms[i, 0]; ny = snrms[i, 1]; nz = snrms[i, 2]
            mnx = P[0, 0]*nx + P[0, 1]*ny + P[0, 2]*nz
            mny = P[1, 0]*nx + P[1, 1]*ny + P[1, 2]*nz
            mnz = P[2, 0]*nx + P[2, 1]*ny + P[2, 2]*nz
            dot = mnx*tnrms[bj, 0] + mny*tnrms[bj, 1] + mnz*tnrms[bj, 2]
            if dot < 0.0:
                dot = -dot
            if dot > 0.5:
                ok += 1
        if use_vis and pz > 1e-4:
            u = int(round(px*fx/pz + cx))
            v = int(round(py*fy/pz + cy))
            if u >= 0 and u < W and v >= 0 and v < H:
                nvis += 1
                if valid[v, u]:
                    if pz - z_obs[v, u] < -margin:
                        viol += 1
    mf = ok / M
    bf = below / M if has_plane else 0.0
    if use_vis:
        vf = 1.0 if nvis == 0 else viol / nvis
    else:
        vf = 0.0
    return mf, vf, bf


def obb_extent(pc):
    """Габариты детали через ориентированный bbox (инвариантны к её ориентации
    в кадре), отсортированы по возрастанию."""
    try:
        ext = np.asarray(pc.get_oriented_bounding_box().extent)
    except Exception:
        ext = np.asarray(pc.get_axis_aligned_bounding_box().get_extent())
    return np.sort(ext)


def surface_match_score(model_ds, pose, z_obs, valid_obs,
                        fx, fy, cx, cy, W, H, margin, vox):
    """Доля ВИДИМОЙ стороны модели, совпавшей с наблюдаемой глубиной (z-буфер)."""
    p = np.asarray(model_ds.points) @ pose[:3, :3].T + pose[:3, 3]
    Z = p[:, 2]
    front = Z > 1e-4
    if front.sum() == 0:
        return 0.0
    u = np.rint(p[:, 0] * fx / Z + cx).astype(np.int64)
    v = np.rint(p[:, 1] * fy / Z + cy).astype(np.int64)
    inb = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if inb.sum() == 0:
        return 0.0
    uu, vv, zz = u[inb], v[inb], Z[inb]
    lin = vv.astype(np.int64) * W + uu
    order = np.argsort(zz)
    uniq, first = np.unique(lin[order], return_index=True)
    minz_arr = zz[order][first]
    pos = np.searchsorted(uniq, lin)
    vis = zz <= minz_arr[pos] + vox
    if vis.sum() == 0:
        return 0.0
    zv, uv, vv2 = zz[vis], uu[vis], vv[vis]
    zo = z_obs[vv2, uv]
    vo = valid_obs[vv2, uv]
    matched = vo & (np.abs(zv - zo) <= margin)
    return float(matched.sum()) / int(vis.sum())


def normal_sign_score(model_ds, pose, target_pts, target_nrms, max_dist):
    """Среднее ЗНАКОВОЕ согласие нормалей модели и сцены на совпавших точках
    (различает флип ~180°: у перевёрнутой позы знак противоположный)."""
    R = pose[:3, :3]
    mp = np.asarray(model_ds.points) @ R.T + pose[:3, 3]
    mn = np.asarray(model_ds.normals) @ R.T
    diff = mp[:, None, :] - target_pts[None, :, :]
    d2 = np.einsum('mnk,mnk->mn', diff, diff)
    nn = d2.argmin(axis=1)
    sel = d2[np.arange(len(mp)), nn] <= max_dist * max_dist
    if not sel.any():
        return 0.0
    dots = np.einsum('mk,mk->m', mn[sel], target_nrms[nn[sel]])
    return float(dots.mean())


class Static:
    """Статический контекст (модель + PPF + гейты + ICP-оснастка). Строится 1 раз."""
    pass


class Frame:
    """По-кадровый контекст (глубина/маска/плоскость/интринсики)."""
    pass


def build_static(cfg, verbose=True):
    """Загрузка модели, обучение PPF, разреженная модель, ICP-оснастка, пороги.
    cfg — словарь конфигурации (пути/масштаб/воксель + гейты + PPF-параметры).
    Возвращает Static. В воркере вызывается из initializer (verbose=False)."""
    def log(*a):
        if verbose:
            print(*a)

    o3d.utility.random.seed(0)
    S = Static()

    model_path = cfg['model_path']
    model_scale = cfg['model_scale']
    voxel_size = cfg['voxel_size']

    model = o3d.io.read_point_cloud(model_path)
    has_cad_normals = model.has_normals()
    log(f"Model has CAD normals: {has_cad_normals}")
    if model_scale != 1.0:
        model.scale(model_scale, center=model.get_center())
    raw_diam = np.max(model.get_axis_aligned_bounding_box().get_extent())
    log(f"Model diameter (raw): {raw_diam:.4f} units")
    if raw_diam > 100.0:
        model.scale(0.001, center=model.get_center())
    elif raw_diam > 5.0:
        model.scale(0.01, center=model.get_center())

    model_diameter = np.max(model.get_axis_aligned_bounding_box().get_extent())
    model_extents_sorted = obb_extent(model)
    log(f"Model diameter: {model_diameter:.4f}m  "
        f"obb_extents={[f'{e:.3f}' for e in model_extents_sorted]}")

    # Центрируем модель (стабильность PPF)
    model.translate(-model.get_center())

    model_voxel = max(0.007, model_diameter * 0.03)
    scene_voxel = model_voxel

    model_ds = copy.deepcopy(model).voxel_down_sample(model_voxel)
    model_ds, _ = model_ds.remove_statistical_outlier(20, 2.0)

    if has_cad_normals:
        model_ds.normalize_normals()
    else:
        model_ds.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=model_voxel * 4, max_nn=30))
        model_ds.orient_normals_consistent_tangent_plane(30)

    SPARSE_ICP_N = cfg['SPARSE_ICP_N']
    if len(model_ds.points) > SPARSE_ICP_N:
        model_sparse = model_ds.farthest_point_down_sample(SPARSE_ICP_N)
    else:
        model_sparse = model_ds

    # PPF-детектор
    model_ppf = np.ascontiguousarray(
        np.hstack([np.asarray(model_ds.points, np.float32),
                   np.asarray(model_ds.normals, np.float32)]))
    detector = cv2.ppf_match_3d.PPF3DDetector(*cfg['PPF_TRAIN'])
    detector.trainModel(model_ppf)

    # Плотная модель для финального ICP / визуализации
    model_fine = model.voxel_down_sample(model_voxel * 0.5)

    # Ось переворота «вверх ногами»: 180° вокруг ДЛИННОЙ оси
    _mp_pca = np.asarray(model_ds.points)
    _, _Vlong = np.linalg.eigh(np.cov(_mp_pca.T))
    _ud_ax = _Vlong[:, 2] / (np.linalg.norm(_Vlong[:, 2]) + 1e-12)
    T_updown = np.eye(4)
    T_updown[:3, :3] = 2.0 * np.outer(_ud_ax, _ud_ax) - np.eye(3)

    # Производные пороги/оснастка
    S.model = model
    S.model_ds = model_ds
    S.model_fine = model_fine
    S.model_sparse = model_sparse
    S.model_pts = np.asarray(model_ds.points)
    S.sparse_pts = np.ascontiguousarray(model_sparse.points)
    S.sparse_nrms = np.ascontiguousarray(model_sparse.normals)
    S.detector = detector
    S.model_voxel = model_voxel
    S.scene_voxel = scene_voxel
    S.voxel_size = voxel_size
    S.model_diameter = float(model_diameter)
    S.model_extents = model_extents_sorted          # полные габариты OBB (возр.)
    S.model_top2 = model_extents_sorted[-2:]
    S.T_updown = T_updown

    S.PPF_MATCH = cfg['PPF_MATCH']
    S.PRUNE_TOPK = cfg['PRUNE_TOPK']
    S.COARSE_GATE = cfg['COARSE_GATE']
    S.MIN_MATCH = cfg['MIN_MATCH']
    S.MIN_SURF = cfg['MIN_SURF']
    S.MIN_COV = cfg['MIN_COV']
    S.MAX_VIOL = cfg['MAX_VIOL']
    S.MAX_BELOW = cfg['MAX_BELOW']
    S.NSIGN_MAX = cfg['NSIGN_MAX']
    S.SHAPE_LO = cfg['SHAPE_LO']
    S.SHAPE_HI = cfg['SHAPE_HI']

    S.icp_coarse = model_voxel * 5
    S.icp_fine = model_voxel * 2
    S.plane_tol = max(0.005, model_voxel * 0.5)
    S.vis_margin = max(0.012, model_voxel * 2.0)
    S.eye = np.eye(4)
    S.crit_coarse = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
    S.crit_fine = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200)
    S.est_p2p = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    S.est_p2l = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    S.est_gicp = o3d.pipelines.registration.TransformationEstimationForGeneralizedICP()
    S.placed_pc = o3d.geometry.PointCloud()
    S.src_pc = o3d.geometry.PointCloud()

    log(f"Model voxel: {model_voxel:.4f}m  |  Scene voxel: {scene_voxel:.4f}m")
    log(f"Model DS points: {len(model_ds.points)}")
    log(f"Sparse ICP model: {len(model_sparse.points)} pts (of {len(model_ds.points)})")
    return S


def build_frame(z, valid_mask, plane_n, plane_p0, fx, fy, cx, cy,
                width, height, use_vis):
    """Готовит по-кадровый контекст (числа для njit-eval)."""
    F = Frame()
    F.z = z                       # float32, как в исходнике (для surface_match)
    F.valid = np.ascontiguousarray(valid_mask)
    F.has_plane = plane_n is not None
    F.plane_n = (np.ascontiguousarray(plane_n, np.float64)
                 if F.has_plane else np.zeros(3))
    F.plane_p0 = (np.ascontiguousarray(plane_p0, np.float64)
                  if F.has_plane else np.zeros(3))
    F.fx = float(fx) if fx is not None else 0.0
    F.fy = float(fy) if fy is not None else 0.0
    F.cx = float(cx) if cx is not None else 0.0
    F.cy = float(cy) if cy is not None else 0.0
    F.width = int(width)
    F.height = int(height)
    F.use_vis = bool(use_vis)
    return F


def eval_pose(S, F, total_pose, tgt_pts, tnrms):
    """mf/vf/bf — пред-фильтр гейтов (Numba, по разреженной модели)."""
    return _eval_pose_nb(
        S.sparse_pts, S.sparse_nrms,
        np.ascontiguousarray(total_pose), tgt_pts, tnrms, S.model_voxel * 2,
        F.has_plane, F.plane_n, F.plane_p0, S.plane_tol,
        F.use_vis, F.z, F.valid, F.fx, F.fy, F.cx, F.cy,
        F.width, F.height, S.vis_margin)


def detect_best_in(S, F, target_ds, prof=None):
    """PPF-гипотезы → sparse coarse ICP → eval-гейт по coarse-позе → fine ICP →
    surf·cov² по полной модели. Возвращает (accepted[:5], best_surf, best_cov)."""
    if prof is None:
        prof = {}

    def _add(k, v):           # дебаг-аккумулятор времён/счётчиков (опционально)
        prof[k] = prof.get(k, 0.0) + v

    mv = S.model_voxel
    if len(target_ds.points) < 50:
        return [], -1.0, -1.0
    if not target_ds.has_normals():
        target_ds.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=S.scene_voxel * 3, max_nn=30))
        target_ds.orient_normals_towards_camera_location([0.0, 0.0, 0.0])
    tgt_pts = np.asarray(target_ds.points)
    tgt_nrms = np.asarray(target_ds.normals)
    tgt_tree = cKDTree(tgt_pts)
    tgt_ppf = np.ascontiguousarray(np.hstack([
        np.asarray(target_ds.points, np.float32),
        np.asarray(target_ds.normals, np.float32)]))
    _tm = time.perf_counter()
    cand_poses = [np.array(r.pose, dtype=np.float64)
                  for r in S.detector.match(tgt_ppf, *S.PPF_MATCH)]
    _add('match', time.perf_counter() - _tm)

    # Кластеризация гипотез перед ICP (убираем почти-дубли)
    DUP_T = mv * 2.0
    DUP_ANG = 12.0
    reps = []
    for pose in cand_poses:
        t, R = pose[:3, 3], pose[:3, :3]
        dup = False
        for rp in reps:
            if np.linalg.norm(t - rp[:3, 3]) < DUP_T:
                cosang = (np.trace(R.T @ rp[:3, :3]) - 1.0) * 0.5
                if np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))) < DUP_ANG:
                    dup = True
                    break
        if not dup:
            reps.append(pose)
    cand_poses = reps

    # HALCON score-and-prune (по умолчанию выкл: PRUNE_TOPK=0)
    if S.PRUNE_TOPK and len(cand_poses) > S.PRUNE_TOPK:
        ov = np.empty(len(cand_poses))
        thr2 = (mv * 2) ** 2
        for i, pose in enumerate(cand_poses):
            mp = S.sparse_pts @ pose[:3, :3].T + pose[:3, 3]
            dd, _ = tgt_tree.query(mp, workers=-1)
            ov[i] = np.count_nonzero(dd * dd <= thr2)
        keep = np.argsort(ov)[::-1][:S.PRUNE_TOPK]
        cand_poses = [cand_poses[i] for i in keep]

    cands = []
    _add('ncand', len(cand_poses))
    for pose in cand_poses:
        _ti = time.perf_counter()
        S.src_pc.points = o3d.utility.Vector3dVector(
            S.sparse_pts @ pose[:3, :3].T + pose[:3, 3])
        rc = o3d.pipelines.registration.registration_icp(
            S.src_pc, target_ds, S.icp_coarse, S.eye, S.est_p2p, S.crit_coarse)
        _add('icpc', time.perf_counter() - _ti)
        if rc.fitness < S.COARSE_GATE:
            continue
        tp_c = rc.transformation @ pose
        _te = time.perf_counter()
        mf, vf, bf = eval_pose(S, F, tp_c, tgt_pts, tgt_nrms)
        _add('eval', time.perf_counter() - _te)
        if bf > S.MAX_BELOW or vf > S.MAX_VIOL or mf < S.MIN_MATCH:
            continue
        _add('nscore', 1)
        _tf = time.perf_counter()
        S.src_pc.transform(rc.transformation)
        rf = o3d.pipelines.registration.registration_icp(
            S.src_pc, target_ds, S.icp_fine, S.eye, S.est_p2l, S.crit_fine)
        tp = rf.transformation @ rc.transformation @ pose
        _add('icpf', time.perf_counter() - _tf)
        _tc = time.perf_counter()
        S.placed_pc.points = o3d.utility.Vector3dVector(
            S.model_pts @ tp[:3, :3].T + tp[:3, 3])
        d = np.asarray(target_ds.compute_point_cloud_distance(S.placed_pc))
        sf = float(np.mean(d < mv * 2))
        _add('cov', time.perf_counter() - _tc)
        _tsf = time.perf_counter()
        if F.use_vis:
            vm = surface_match_score(S.model_ds, tp, F.z, F.valid,
                                     F.fx, F.fy, F.cx, F.cy, F.width, F.height,
                                     S.vis_margin, mv)
        else:
            vm = mf
        _add('surf', time.perf_counter() - _tsf)
        score = vm * sf * sf
        cands.append((score, tp, vm, sf, rf.inlier_rmse))
    if not cands:
        return [], -1.0, -1.0
    cands.sort(key=lambda c: -c[0])
    best_vm, best_sf = cands[0][2], cands[0][3]
    accepted = [(tp, vm, sf, rmse)
                for (_, tp, vm, sf, rmse) in cands
                if vm >= S.MIN_SURF and sf >= S.MIN_COV]
    return accepted[:5], best_vm, best_sf


def refine_final(S, pose, target):
    """Финальная доводка GICP (фолбэк p2l) по точкам своего кластера."""
    cur = pose
    rg = None
    mv = S.model_voxel
    for thr, it in ((mv * 2.0, 100), (mv * 1.0, 150), (mv * 0.6, 200)):
        m = copy.deepcopy(S.model_fine)
        m.transform(cur)
        try:
            rg = o3d.pipelines.registration.registration_generalized_icp(
                m, target, thr, S.eye, S.est_gicp,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=it))
        except Exception:
            rg = o3d.pipelines.registration.registration_icp(
                m, target, thr, S.eye, S.est_p2l,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=it))
        cur = rg.transformation @ cur
    return cur, rg.inlier_rmse


def run_cluster(S, F, ci, cl, prof=None):
    """Полная обработка ОДНОГО кластера (независима → можно в отдельный процесс).
    Возвращает (logs, found). found — список dict(pose, surf, cov, cov_after, nsign,
    rmse, center, sub). cl_full / footprint_p90 / полировка — в ОСНОВНОМ процессе.
    prof — опциональный дебаг-аккумулятор времён (используется в последовательном
    пути; в воркерах не агрегируется)."""
    mv = S.model_voxel
    logs = []
    cl_top2 = obb_extent(cl)[-2:]
    ratios = [c / m for c, m in zip(cl_top2, S.model_top2)]
    if not all(S.SHAPE_LO <= r <= S.SHAPE_HI for r in ratios):
        logs.append(f"Cluster {ci}: shape mismatch "
                    f"top2={[f'{e:.3f}' for e in cl_top2]} "
                    f"vs model {[f'{e:.3f}' for e in S.model_top2]} — skip")
        return logs, []

    cl_fine = cl.voxel_down_sample(mv * 0.5)
    cl_fine.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=mv * 4, max_nn=30))
    cl_fine.orient_normals_towards_camera_location([0.0, 0.0, 0.0])
    cl_fine_pts = np.asarray(cl_fine.points)
    cl_fine_nrms = np.asarray(cl_fine.normals)

    found = []
    local_centers = []
    remaining = cl.voxel_down_sample(S.scene_voxel)
    for sub in range(6):
        if len(remaining.points) < 60:
            break
        cand_list, surf0, cov0 = detect_best_in(S, F, remaining, prof)
        if not cand_list:
            if sub == 0:
                if surf0 < 0:
                    logs.append(f"Cluster {ci}: no PPF/ICP candidate")
                else:
                    logs.append(f"Cluster {ci}: REJECTED surf={surf0:.3f} cov={cov0:.3f} "
                                f"(need surf>={S.MIN_SURF}, cov>={S.MIN_COV})")
            break

        pose0, surf, cov, rmse = cand_list[0]
        pose, rmse = refine_final(S, pose0, cl_fine)
        placed_r = copy.deepcopy(S.model_ds)
        placed_r.transform(pose)
        cov_after = float(np.mean(
            np.asarray(cl_fine.compute_point_cloud_distance(placed_r)) < mv * 2))

        center = np.asarray(copy.deepcopy(S.model_ds).transform(pose).get_center())
        if any(np.linalg.norm(center - c) < S.model_diameter * 0.3 for c in local_centers):
            logs.append(f"Cluster {ci}: pose (surf={surf:.3f} cov_after={cov_after:.3f}) "
                        f"duplicate of existing instance — skipping")
            break

        nsign = normal_sign_score(S.model_ds, pose, cl_fine_pts,
                                  cl_fine_nrms, mv * 2)
        if nsign > S.NSIGN_MAX:
            logs.append(f"Cluster {ci}: REJECTED flipped pose nsign={nsign:+.3f} "
                        f"(surf={surf:.3f} cov_after={cov_after:.3f}, "
                        f"need nsign<={S.NSIGN_MAX})")
            break
        found.append(dict(pose=pose, surf=surf, cov=cov, cov_after=cov_after,
                          nsign=nsign, rmse=rmse, center=center, sub=sub))
        local_centers.append(center)

        placed = copy.deepcopy(S.model_ds)
        placed.transform(pose)
        n_before = len(remaining.points)
        dists = np.asarray(remaining.compute_point_cloud_distance(placed))
        remaining = remaining.select_by_index(np.where(dists > mv * 5)[0])
        if n_before - len(remaining.points) < 60:
            break
    return logs, found


# ════════════════════════════════════════════════════════════════════════════
# Воркеры ProcessPool (top-level → пиклимы по имени; модуль импортируется в
# дочернем процессе без сайд-эффектов sim, в отличие от test.py/__main__).
# ════════════════════════════════════════════════════════════════════════════
_WORKER_S = None   # Static, строится ОДИН раз на процесс в initializer


def init_worker(cfg):
    """initializer пула: гасим oversubscription и строим Static (модель+PPF) раз."""
    limit_thread_oversubscription()
    global _WORKER_S
    _WORKER_S = build_static(cfg, verbose=False)


def _frame_from_dict(fd):
    return build_frame(fd['z'], fd['valid'], fd['plane_n'], fd['plane_p0'],
                       fd['fx'], fd['fy'], fd['cx'], fd['cy'],
                       fd['width'], fd['height'], fd['use_vis'])


def worker_run(frame_dict, ci, cluster_pts):
    """Задача воркера: пересобрать кадр + облако кластера из numpy и обработать.
    cluster_pts — Nx3 numpy (open3d PointCloud не пиклится → шлём точки)."""
    F = _frame_from_dict(frame_dict)
    cl = o3d.geometry.PointCloud()
    cl.points = o3d.utility.Vector3dVector(cluster_pts)
    return run_cluster(_WORKER_S, F, ci, cl)


def worker_run_timed(frame_dict, ci, cluster_pts):
    """Как worker_run, но возвращает (ci, dur_s, logs, found) — для диагностики
    реального per-cluster времени на 1 ядре и перекрытия задач в пуле."""
    t = time.perf_counter()
    logs, found = worker_run(frame_dict, ci, cluster_pts)
    return ci, time.perf_counter() - t, logs, found


def warmup_ping(_=0):
    """Лёгкая задача, чтобы дождаться готовности воркера (Static построен)."""
    return _WORKER_S is not None
